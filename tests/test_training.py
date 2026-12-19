from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from training import (  # type: ignore[attr-defined]
    Trainer,
    TrainingConfig,
    WarmupCosineScheduler,
    build_optimizer,
    load_training_config,
    load_checkpoint,
    masked_cross_entropy,
    evaluate_loss,
    optimizer_summary,
    perplexity_from_loss,
)
from ultron import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer
from data.dataloader import TokenStreamSource


def _tiny_model_and_tok():
    tok = CharTokenizer(list("abcdefghij"))
    cfg = UltronConfig(
        vocab_size=tok.vocab_size,
        context_length=16,
        embedding_dimension=8,
        attention_heads=2,
        head_dimension=4,
        transformer_blocks=1,
        primary_ffn_hidden=12,
        secondary_ffn_hidden=8,
        refinement_hidden=6,
        correction_hidden=4,
        dropout=0.0,
        target_parameters=1000,
        parameter_tolerance=0.5,
    )
    return ULTRONCDFN(cfg), tok


def _tiny_source(tok, length=300, context=16):
    rng = np.random.default_rng(3)
    tokens = rng.integers(0, tok.vocab_size, size=length)
    return TokenStreamSource(tokens, context_length=context, name="unit")


def _trainer_config(run_id: str, tmp_path: Path, max_steps: int = 4, **overrides) -> TrainingConfig:
    base = dict(
        run_id=run_id,
        dataset="unit",
        model_name="ultron",
        seed=7,
        profile="unit",
        max_steps=max_steps,
        batch_size=2,
        context_length=16,
        lr=1e-3,
        minimum_lr=1e-4,
        weight_decay=0.01,
        warmup_steps=2,
        gradient_clipping=1.0,
        evaluation_interval=2,
        logging_interval=1,
        checkpointing_interval=2,
        max_eval_batches=1,
        max_test_batches=1,
        eval_batch_size=2,
        device="cpu",
        threads=1,
        tensorboard=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        results_dir=str(tmp_path / "results"),
        save_checkpoints=True,
    )
    base.update(overrides)
    return TrainingConfig(**base)


def test_masked_cross_entropy_matches_manual_formula():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    mask = torch.tensor([[1, 1, 0, 1, 1], [0, 1, 1, 0, 0]])
    loss, stats = masked_cross_entropy(logits, targets, mask)
    manual = []
    for b in range(2):
        for t in range(5):
            if mask[b, t]:
                manual.append(torch.logsumexp(logits[b, t], dim=-1) - logits[b, t, targets[b, t]])
    expected = torch.stack(manual).mean()
    assert torch.allclose(loss, expected, atol=1e-6)
    assert int(stats["n_tokens"]) == int(mask.sum())
    loss_sum, stats_sum = masked_cross_entropy(logits, targets, mask, reduction="sum")
    assert torch.allclose(loss_sum, expected * int(mask.sum()), atol=1e-5)
    # ignore_index targets are excluded even when mask=1; reduction none keeps shape.
    targets2 = targets.clone()
    targets2[0, 0] = -100
    loss_none, stats_none = masked_cross_entropy(logits, targets2, mask, reduction="none")
    assert loss_none.shape == (2, 5)
    assert int(stats_none["n_tokens"]) == int(mask.sum()) - 1
    assert loss_none[0, 0].item() == 0.0
    assert loss_none[0, 1].item() > 0.0
    # All-masked uses safe denominator and reports zero tokens.
    empty, st = masked_cross_entropy(logits, targets, torch.zeros_like(mask))
    assert float(empty) == 0.0 and int(st["n_tokens"]) == 0
    with pytest.raises(ValueError):
        masked_cross_entropy(logits, targets, mask[:, :4])


def test_perplexity_from_loss():
    assert perplexity_from_loss(0.0) == pytest.approx(1.0)
    assert perplexity_from_loss(math.log(10.0)) == pytest.approx(10.0)
    assert perplexity_from_loss(float("nan")) == float("inf")
    assert percept_loss_clamp() == pytest.approx(math.exp(80.0))


def percept_loss_clamp():
    return perplexity_from_loss(1000.0)


def test_single_adamw_optimizer_and_weight_decay_grouping():
    model, tok = _tiny_model_and_tok()
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2
    decayed = opt.param_groups[0]
    no_decay = opt.param_groups[1]
    assert decayed["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decayed["params"])
    assert all(p.ndim < 2 for p in no_decay["params"])
    assert sum(p.numel() for p in decayed["params"] + no_decay["params"]) == model.num_trainable_parameters()
    summary = optimizer_summary(opt, model)
    assert summary["num_optimizers"] == 1
    assert summary["all_trainable_parameters_in_optimizer"] is True
    assert summary["trainable_parameters"] == model.num_trainable_parameters()
    assert summary["name"] == "AdamW"
    # 1-D parameters are genuinely the biases/norms in this model.
    assert sum(p.numel() for p in no_decay["params"]) > 0


def test_warmup_cosine_scheduler():
    sched = WarmupCosineScheduler(base_lr=1e-3, minimum_lr=1e-4, warmup_steps=4, max_steps=14)
    assert sched.lr_at(0) == pytest.approx(2.5e-4)
    assert sched.lr_at(3) == pytest.approx(1e-3)
    assert sched.lr_at(4) == pytest.approx(1e-3)
    lrs = [sched.lr_at(s) for s in range(4, 14)]
    assert all(lrs[i] >= lrs[i + 1] - 1e-12 for i in range(len(lrs) - 1))
    # The cosine schedule reaches the minimum at max_steps (the last executed
    # optimizer step indices are 0..max_steps-1).
    assert sched.lr_at(13) == pytest.approx(1e-4, abs=3e-5)
    assert sched.lr_at(14) == pytest.approx(1e-4, abs=1e-12)
    assert sched.lr_at(100) >= 1e-4 - 1e-12
    model, _ = _tiny_model_and_tok()
    opt = build_optimizer(model, lr=1e-3)
    lr = sched.configure_optimizer(opt, 0)
    assert lr == pytest.approx(2.5e-4)
    assert all(g["lr"] == pytest.approx(2.5e-4) for g in opt.param_groups)
    with pytest.raises(ValueError):
        WarmupCosineScheduler(base_lr=1e-4, minimum_lr=1e-3)


def test_profile_defaults_and_overrides():
    cfg = load_training_config("quick")
    assert (cfg.max_steps, cfg.batch_size, cfg.warmup_steps) == (500, 32, 50)
    assert cfg.evaluation_interval == 100 and cfg.logging_interval == 25
    assert cfg.checkpointing_interval == 250
    std = load_training_config("standard")
    assert (std.max_steps, std.warmup_steps, std.checkpointing_interval) == (5000, 100, 500)
    smoke = load_training_config("smoke")
    assert (smoke.max_steps, smoke.batch_size) == (20, 8)
    custom = load_training_config("quick", {"max_steps": 3, "run_id": "x"})
    assert custom.max_steps == 3 and custom.run_id == "x" and custom.batch_size == 32
    with pytest.raises(KeyError):
        load_training_config("does_not_exist")
    default = load_training_config()
    assert default.lr == 1e-3 and default.minimum_lr == 1e-4
    assert default.weight_decay == 0.01 and default.beta2 == 0.95 and default.eps == 1e-8


def test_evaluate_loss_is_token_weighted_and_deterministic():
    model, tok = _tiny_model_and_tok()
    src = _tiny_source(tok)
    rng = np.random.default_rng(5)
    batches = [src.sample_batch(2, rng) for _ in range(3)]
    ev1 = evaluate_loss(model, batches, torch.device("cpu"))
    ev2 = evaluate_loss(model, batches, torch.device("cpu"))
    assert ev1["loss"] == ev2["loss"]
    assert ev1["tokens"] == 3 * 2 * 16
    assert ev1["batches"] == 3
    assert ev1["perplexity"] == pytest.approx(math.exp(ev1["loss"]))
    assert 0.0 <= ev1["accuracy"] <= 1.0
    assert model.training  # evaluate_loss restores the original training mode
    # Respects attention masks: padded tokens are excluded from denominator.
    b = {k: v.clone() for k, v in batches[0].items()}
    b["attention_mask"][0, -4:] = 0
    b["loss_mask"][0, -4:] = 0
    ev = evaluate_loss(model, [b], torch.device("cpu"))
    assert ev["tokens"] == 2 * 16 - 4
    assert ev["batches"] == 1


def test_trainer_smoke_checkpoint_logging_and_summary(tmp_path):
    model, tok = _tiny_model_and_tok()
    src = _tiny_source(tok)
    cfg = _trainer_config("unit_smoke", tmp_path, max_steps=4)
    summary = Trainer(model, src, cfg, tokenizer=tok, model_config=model.config, verbose=False).train()
    assert summary["status"] == "completed"
    assert summary["steps_completed"] == 4
    assert summary["trained_steps_this_run"] == 4
    assert summary["trainable_parameters"] == model.num_trainable_parameters()
    assert summary["tokens_seen"] == 4 * 2 * 16
    assert summary["supervised_tokens"] == 4 * 2 * 16
    assert math.isfinite(summary["best_val_loss"])
    assert summary["best_val_perplexity"] == pytest.approx(math.exp(summary["best_val_loss"]))
    assert summary["optimizer"]["num_optimizers"] == 1
    assert summary["optimizer"]["all_trainable_parameters_in_optimizer"] is True
    ckpts = summary["checkpoints"]
    assert ckpts["latest"] and Path(ckpts["latest"]).exists()
    assert ckpts["best"] and Path(ckpts["best"]).exists()
    assert (tmp_path / "checkpoints" / "unit_smoke_step2.pt").exists()
    assert (tmp_path / "checkpoints" / "unit_smoke_step4.pt").exists()
    assert Path(summary["log_jsonl"]).exists()
    assert Path(summary["history_csv"]).exists()
    assert (tmp_path / "results" / "unit_smoke_summary.json").exists()
    # JSONL contains start, train, eval, checkpoint and end events.
    events = [json.loads(line) for line in Path(summary["log_jsonl"]).read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "end"
    assert "train" in kinds and "eval" in kinds and "checkpoint" in kinds
    # Checkpoint payload includes everything needed for reconstruction.
    ck = load_checkpoint(ckpts["latest"])
    assert ck["step"] == 4
    assert ck["model_name"] == "ultron"
    assert "tokenizer" in ck and ck["tokenizer"]["chars"] == tok.chars
    assert "optimizer_state_dict" in ck and "rng_state" in ck and "model_config" in ck
    assert "training_config" in ck and ck["training_config"]["max_steps"] == 4
    assert Path(ckpts["latest"] + ".json").exists()


def test_trainer_resume_is_bit_exact(tmp_path):
    model, tok = _tiny_model_and_tok()
    src = _tiny_source(tok)
    cfg = _trainer_config("unit_resume", tmp_path, max_steps=6, checkpointing_interval=3, evaluation_interval=3)
    full_model = model
    full_summary = Trainer(full_model, src, cfg, tokenizer=tok, model_config=full_model.config, verbose=False).train()
    step3 = tmp_path / "checkpoints" / "unit_resume_step3.pt"
    assert step3.exists()
    full_state = {k: v.clone() for k, v in full_model.state_dict().items()}
    assert full_summary["steps_completed"] == 6

    fresh_model, tok2 = _tiny_model_and_tok()
    resume_cfg = _trainer_config(
        "unit_resume", tmp_path, max_steps=6, checkpointing_interval=3, evaluation_interval=3,
        resume_from=str(step3),
    )
    resumed = Trainer(fresh_model, src, resume_cfg, tokenizer=tok2, model_config=fresh_model.config, verbose=False)

    summary2 = resumed.train()
    assert summary2["steps_completed"] == 6
    assert summary2["resumed"] is True and summary2["trained_steps_this_run"] == 3
    assert summary2["best_val_loss"] == pytest.approx(full_summary["best_val_loss"], abs=1e-12)
    for k in full_state:
        assert torch.equal(full_state[k], fresh_model.state_dict()[k]), k

    # Mismatched model name is rejected before training.
    other_model, _ = _tiny_model_and_tok()
    bad_cfg = _trainer_config("unit_resume", tmp_path, max_steps=6, resume_from=str(step3))
    bad_cfg.model_name = "different-model"
    with pytest.raises(ValueError):
        Trainer(other_model, src, bad_cfg, tokenizer=tok2, model_config=other_model.config, verbose=False)
