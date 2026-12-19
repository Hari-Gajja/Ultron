from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from evaluation.accuracy import evaluate_synthetic_accuracy
from evaluation.evaluate import evaluate_checkpoint, generate_examples_from_prompt_ids
from evaluation.gate_analysis import analyze_gate
from evaluation.gradient_analysis import analyze_gradients
from evaluation.perplexity import evaluate_split_perplexity
from data.dataloader import SyntheticSource
from data.preprocess import get_tokenizer
from training import save_checkpoint, TrainingConfig
from ultron import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer


class _DummySyntheticModel(nn.Module):
    """Predicts the expected target from the prompt, then emits EOS."""

    forward_accepts_attention_mask = False

    def __init__(self, tok: CharTokenizer, mapping: dict[str, str]):
        super().__init__()
        self.tok = tok
        self.mapping = mapping
        self.vocab_size = tok.vocab_size
        self.config = type("C", (), {"context_length": 16})()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab_size)
        for row in range(b):
            if t == 1:
                key = self.tok.decode([int(input_ids[row, 0])])
                target = self.mapping.get(key, "")
                tid = self.tok.encode(target)[0] if target else self.tok.eos_id
                logits[row, -1, tid] = 10.0
            else:
                logits[row, -1, self.tok.eos_id] = 10.0
        return logits


def test_synthetic_exact_match_accuracy_with_perfect_dummy_model():
    tok = CharTokenizer(list("abc012 "))
    records = [
        {"input": "a", "target": "b", "task": "task_one"},
        {"input": "c", "target": "0", "task": "task_two"},
        {"input": "a", "target": "b", "task": "task_one"},
    ]
    src = SyntheticSource(records, tok, context_length=16, name="toy_test")
    model = _DummySyntheticModel(tok, {"a": "b", "c": "0"})
    acc = evaluate_synthetic_accuracy(model, src, tokenizer=tok, device="cpu", return_examples=10)
    assert acc["samples_evaluated"] == 3
    assert acc["exact_match_accuracy"] == pytest.approx(1.0)
    assert acc["macro_task_accuracy"] == pytest.approx(1.0)
    assert acc["eos_hit_rate"] == pytest.approx(1.0)
    assert acc["empty_prediction_rate"] == 0.0
    assert set(acc["per_task"]) == {"task_one", "task_two"}
    assert acc["per_task"]["task_one"]["samples"] == 2 and acc["per_task"]["task_one"]["correct"] == 2
    assert len(acc["examples"]) == 3
    assert acc["examples"][0]["correct"] is True and acc["examples"][0]["prediction"] == "b"
    assert acc["examples"][0]["hit_eos"] is True


def test_synthetic_accuracy_reports_unsolved_task_honestly():
    tok = CharTokenizer(list("abc012 "))
    records = [{"input": "a", "target": "b", "task": "t"}]
    src = SyntheticSource(records, tok, context_length=16, name="toy")
    model = _DummySyntheticModel(tok, {})  # always predicts EOS
    acc = evaluate_synthetic_accuracy(model, src, tokenizer=tok, device="cpu", return_examples=0)
    assert acc["exact_match_accuracy"] == 0.0
    assert acc["eos_hit_rate"] == 1.0
    assert acc["empty_prediction_rate"] == 1.0
    assert acc["examples"] == []


def test_gate_analysis_adaptive_fixed_and_disabled():
    tok = CharTokenizer(list("abcdefghijklmnop"))
    cfg = UltronConfig(vocab_size=tok.vocab_size, context_length=16, embedding_dimension=8, attention_heads=2, head_dimension=4,
                       primary_ffn_hidden=12, secondary_ffn_hidden=8, refinement_hidden=6, correction_hidden=4)
    torch.manual_seed(0)
    model = ULTRONCDFN(cfg).eval()
    torch.manual_seed(1)
    x = torch.randint(0, tok.vocab_size, (2, 12))
    y = torch.randint(0, tok.vocab_size, (2, 12))
    mask = torch.ones_like(x)
    mask[1, -2:] = 0
    attn = mask.clone()
    batch = {"input_ids": x, "targets": y, "loss_mask": mask, "attention_mask": attn}
    res = analyze_gate(model, batch, tokenizer=tok, device="cpu", n_bins=10)
    assert res["status"] == "ok"
    assert res["valid_tokens"] == int(attn.sum()) == 22
    assert 0.0 < res["mean"] < 1.0 and res["std"] > 0.0
    assert res["gate_parameters_present"] is True
    assert sum(res["histogram"]["counts"]) == res["valid_tokens"]
    assert len(res["histogram"]["edges"]) == 11
    assert set(["5", "50", "95"]).issubset(res["quantiles"].keys())
    assert res["saturation_total"] == pytest.approx(res["saturation_lt_0.05"] + res["saturation_gt_0.95"])
    assert len(res["per_position_mean"]) == 12
    assert res["forward_diagnostics"]["secondary_path_active"] is True

    torch.manual_seed(0)
    fixed = ULTRONCDFN(UltronConfig(**{**cfg.to_dict(), "gate_mode": "fixed", "gate_fixed": 0.5})).eval()
    res_fixed = analyze_gate(fixed, batch, tokenizer=tok, device="cpu")
    assert res_fixed["status"] == "inactive"
    assert res_fixed["gate_parameters_present"] is False
    assert res_fixed["gate_mode"] == "fixed"

    off = ULTRONCDFN(UltronConfig(**{**cfg.to_dict(), "use_secondary": False, "use_refinement": False, "use_correction": False, "gate_mode": "off"})).eval()
    res_off = analyze_gate(off, batch, tokenizer=tok, device="cpu")
    assert res_off["status"] == "inactive" and res_off["gate_mode"] == "off"


def test_gate_and_gradient_analysis_not_applicable_to_baselines():
    tok = CharTokenizer(list("abcdefghijklmnop"))
    from benchmarks.parameter_match import NanoGPTAdapter, NanoGPTConfig

    model = NanoGPTAdapter(NanoGPTConfig(vocab_size=tok.vocab_size, block_size=12, n_layer=1, n_head=2, n_embd=8))
    res = analyze_gate(model, {}, tokenizer=tok, device="cpu")
    assert res["status"] == "not_applicable"
    torch.manual_seed(0)
    x = torch.randint(0, tok.vocab_size, (2, 12))
    y = torch.randint(0, tok.vocab_size, (2, 12))
    batch = {"input_ids": x, "targets": y, "loss_mask": torch.ones_like(x), "attention_mask": torch.ones_like(x)}
    grad = analyze_gradients(model, batch, device="cpu")
    assert grad["total_grad_norm_l2"] > 0
    assert grad["parameter_tensors"] == sum(1 for p in model.parameters() if p.requires_grad)
    assert grad["trainable_parameters"] == model.num_trainable_parameters()
    assert "Token embeddings" in grad["groups"]
    assert all(p.grad is None for p in model.parameters())


def test_gradient_analysis_ultron_groups_sum_to_parameter_count():
    tok = CharTokenizer(list("abcdefghijklmnop"))
    cfg = UltronConfig(vocab_size=tok.vocab_size, context_length=16, embedding_dimension=8, attention_heads=2, head_dimension=4,
                       primary_ffn_hidden=12, secondary_ffn_hidden=8, refinement_hidden=6, correction_hidden=4)
    torch.manual_seed(2)
    model = ULTRONCDFN(cfg)
    torch.manual_seed(3)
    x = torch.randint(0, tok.vocab_size, (2, 12))
    y = torch.randint(0, tok.vocab_size, (2, 12))
    mask = torch.ones_like(x)
    mask[0, :2] = 0
    batch = {"input_ids": x, "targets": y, "loss_mask": mask, "attention_mask": torch.ones_like(x)}
    grad = analyze_gradients(model, batch, device="cpu")
    assert grad["loss"] > 0 and math.isfinite(grad["loss"])
    assert grad["supervised_tokens"] == int(mask.sum()) == 22
    assert grad["total_grad_norm_l2"] > 0
    assert grad["trainable_parameters"] == model.num_trainable_parameters() == sum(g["parameters"] for g in grad["groups"].values())
    assert set(grad["groups"]).issuperset({"Token embeddings (tied output projection)", "Attention projections (Q, K, V, O)", "LayerNorm modules", "Primary FFN", "Independent feature network (Q)", "Refinement network (R)", "Correction network (C)", "Adaptive gate (G)"})
    # Each group's L2 norm is <= the total L2 norm; these ratios are not additive.
    assert all(0.0 < g["relative_grad_share"] <= 1.0 for g in grad["groups"].values())
    assert all(g["grad_norm"] > 0 for g in grad["groups"].values())
    assert sum(g["relative_grad_share"] for g in grad["groups"].values()) >= 1.0
    assert grad["zero_grad_parameter_tensors"] == 0


def test_perplexity_evaluation_matches_manual_formula():
    tok = get_tokenizer("shakespeare")
    torch.manual_seed(0)
    model = ULTRONCDFN(UltronConfig(vocab_size=tok.vocab_size))
    r1 = evaluate_split_perplexity(model, "shakespeare", "validation", tokenizer=tok, context_length=64, batch_size=2, max_batches=1, device="cpu")
    r2 = evaluate_split_perplexity(model, "shakespeare", "validation", tokenizer=tok, context_length=64, batch_size=2, max_batches=1, device="cpu")
    assert r1["tokens_evaluated"] == 2 * 64 == 128
    assert r1["batches_evaluated"] == 1
    assert r1["loss"] == pytest.approx(r2["loss"], abs=1e-6)
    assert r1["perplexity"] == pytest.approx(math.exp(r1["loss"]))
    assert r1["bits_per_token"] == pytest.approx(r1["loss"] / math.log(2.0))
    assert 0.0 <= r1["next_token_accuracy"] <= 1.0
    assert r1["split"] == "validation" and r1["dataset"] == "shakespeare"
    # Synthetic split evaluation uses answer-only masks and fixed batches.
    syn = evaluate_split_perplexity(model, "arithmetic", "test", tokenizer=get_tokenizer("arithmetic"), context_length=64, batch_size=4, max_batches=1, device="cpu")
    assert syn["tokens_evaluated"] > 0 and syn["batches_evaluated"] == 1
    assert math.isfinite(syn["loss"])


def test_evaluate_checkpoint_end_to_end(tmp_path):
    tok = get_tokenizer("shakespeare")
    torch.manual_seed(0)
    model = ULTRONCDFN(UltronConfig(vocab_size=tok.vocab_size))
    from training import build_optimizer, WarmupCosineScheduler

    opt = build_optimizer(model, lr=1e-3)
    sched = WarmupCosineScheduler(1e-3, 1e-4, 1, 2)
    tcfg = TrainingConfig(run_id="unit_eval_run", dataset="shakespeare", model_name="ultron", eval_batch_size=2, max_eval_batches=1, max_test_batches=1, context_length=64)
    ckpt_path = tmp_path / "unit_eval_best.pt"
    save_checkpoint(
        ckpt_path, model=model, optimizer=opt, scheduler=sched, step=5, model_name="ultron",
        model_config=model.config, training_config=tcfg, tokenizer_dict=tok.to_dict(),
        rng=None, best_val_loss=3.2, extra={"run_id": "unit_eval_run", "dataset": "shakespeare", "seed": 42},
    )
    res = evaluate_checkpoint(str(ckpt_path), dataset="shakespeare", generate_examples=False, run_gate=True, run_gradient=True, device="cpu", write=False)
    assert res["run_id"] == "unit_eval_run"
    assert res["model_name"] == "ultron"
    assert res["dataset"] == "shakespeare"
    assert res["checkpoint_step"] == 5
    assert res["trainable_parameters"] == model.num_trainable_parameters()
    assert set(res["splits"]) == {"validation", "test"}
    for split in ("validation", "test"):
        ppl = res["splits"][split]["perplexity"]
        assert math.isfinite(ppl["loss"]) and ppl["tokens_evaluated"] == 2 * 64
        assert ppl["perplexity"] == pytest.approx(math.exp(ppl["loss"]))
    assert res["generalization"]["status"] == "not_applicable"
    assert res["gate_analysis"]["status"] == "ok"
    assert res["gradient_analysis"]["total_grad_norm_l2"] > 0
    assert "generated_examples" not in res
    # Prompt-id generation utility returns decoded text and EOS flag.
    gen = generate_examples_from_prompt_ids(model, tok, tok.encode("ROMEO:"), max_new_tokens=3, device="cpu", context_length=64)
    assert isinstance(gen["text"], str) and isinstance(gen["hit_eos"], bool)
    assert len(gen["ids"]) <= 3


def test_generated_examples_from_checkpoint_function(tmp_path):
    # Tiny vocabulary model to keep 9 qualitative generations cheap.
    tok = get_tokenizer("names")
    torch.manual_seed(0)
    cfg = UltronConfig(vocab_size=tok.vocab_size, context_length=64)
    model = ULTRONCDFN(cfg)
    from training import build_optimizer, WarmupCosineScheduler
    from evaluation.evaluate import generate_examples_for_checkpoint

    out = generate_examples_for_checkpoint(model, tok, "names", context_length=64, examples_per_setting=1, device="cpu")
    assert out["dataset"] == "names"
    assert len(out["examples"]) == 3
    prompts = [e["prompt"] for e in out["examples"]]
    assert prompts == ["", "", ""]
    assert any(e["greedy"] for e in out["examples"])
    for e in out["examples"]:
        assert isinstance(e["generated_text"], str)
        assert e["stop_reason"] in ("eos", "max_new_tokens")
        assert "temperature" in e and "seed" in e
        if e["greedy"]:
            assert e["temperature"] == 0.0
