from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.models import build_model_for_dataset
from benchmarks.parameter_match import (
    NanoGPTAdapter,
    NanoGPTConfig,
    _load_official_nanogpt_module,
    _recurrent_parameter_count,
    nanogpt_parameter_count,
    nanogpt_search,
    recurrent_search,
)
from benchmarks.recurrent_baselines import RecurrentConfig, RecurrentLanguageModel
from data.dataloader import TokenStreamSource
from data.preprocess import get_tokenizer
from training import Trainer, TrainingConfig
from ultron.model import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer


def test_official_nanogpt_source_exists_and_is_wrapped_unmodified():
    path = Path("external/nanoGPT/model.py")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "class GPT(nn.Module)" in text and "class GPTConfig" in text
    assert "karpathy" in Path("external/nanoGPT/README.md").read_text(encoding="utf-8").lower() or "nanoGPT" in path.read_text(encoding="utf-8")
    mod = _load_official_nanogpt_module()
    assert hasattr(mod, "GPT")
    cfg = NanoGPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=8, dropout=0.0, bias=False)
    model = NanoGPTAdapter(cfg)
    assert model.forward_accepts_attention_mask is False
    x = torch.randint(0, 32, (2, 16))
    out = model(x)
    assert out.shape == (2, 16, 32)
    out_dict = model(x, return_dict=True)
    assert out_dict["logits"].shape == (2, 16, 32)
    assert model.num_trainable_parameters() == nanogpt_parameter_count(32, 16, 1, 8, False)
    with pytest.raises((AssertionError, RuntimeError)):
        model(torch.randint(0, 32, (1, 17)))  # block_size exceeded


def test_recurrent_models_forward_and_parameter_formula():
    for cell in ("lstm", "gru", "rnn"):
        cfg = RecurrentConfig(cell=cell, vocab_size=21, embedding_dim=8, hidden_dim=16, num_layers=1, output_bias=True, context_length=16)
        model = RecurrentLanguageModel(cfg)
        x = torch.randint(0, 21, (3, 16))
        out = model(x)
        assert out.shape == (3, 16, 21)
        expected = _recurrent_parameter_count(21, 8, 16, cell, layers=1, out_bias=True)
        assert model.num_trainable_parameters() == expected == _recurrent_parameter_count(21, 8, 16, cell, 1, True)
        assert model.forward_accepts_attention_mask is False
        # Changing output bias changes the count by exactly vocabulary size.
        cfg2 = RecurrentConfig(cell=cell, vocab_size=21, embedding_dim=8, hidden_dim=16, num_layers=1, output_bias=False, context_length=16)
        m2 = RecurrentLanguageModel(cfg2)
        assert m2.num_trainable_parameters() == expected - 21


def test_nanogpt_nearest_search_results_and_honest_deviation():
    s64 = nanogpt_search(64, 64)
    assert s64["exact_parameters"] == s64["verified_actual_parameters"] == 10056
    assert s64["verified"] is True and s64["within_1pct_target"] is True
    assert (s64["n_layer"], s64["n_embd"], s64["bias"]) == (1, 24, False)
    assert abs(s64["deviation_from_target"]) == pytest.approx(0.0056, abs=1e-4)
    s30 = nanogpt_search(30, 64)
    assert s30["exact_parameters"] == 9972 and s30["within_1pct_target"] is True
    s69 = nanogpt_search(69, 64)
    assert s69["exact_parameters"] == 9958 and s69["within_1pct_target"] is True
    # For vocab 42 the declared integer search space cannot reach ±1%; the
    # exact nearest configuration is reported rather than hidden.
    s42 = nanogpt_search(42, 64)
    assert s42["exact_parameters"] == 9816
    assert s42["verified"] is True
    assert s42["within_1pct_target"] is False
    assert abs(s42["deviation_from_target"]) > 0.01
    # Formula verified directly against official GPT.
    with torch.random.fork_rng(devices=[]):
        m = NanoGPTAdapter(NanoGPTConfig(vocab_size=42, block_size=64, n_layer=1, n_head=4, n_embd=24, bias=True))
        assert m.num_trainable_parameters() == nanogpt_parameter_count(42, 64, 1, 24, True) == 9816


def test_recurrent_nearest_search_results():
    expected = {"lstm": 10016, "gru": 10000, "rnn": 10016}
    for cell, count in expected.items():
        s = recurrent_search(64, cell, 64)
        assert s["verified"] is True
        assert s["exact_parameters"] == s["verified_actual_parameters"] == count
        assert abs(s["deviation_from_target"]) <= 0.01
        model = RecurrentLanguageModel(
            RecurrentConfig(cell=cell, vocab_size=64, embedding_dim=s["embedding_dim"], hidden_dim=s["hidden_dim"], num_layers=1, output_bias=True, context_length=64)
        )
        assert model.num_trainable_parameters() == count


def test_build_model_for_dataset_returns_correct_shape_and_verified_counts():
    vocab, ctx = 30, 64
    for name in ("ultron", "nanogpt", "lstm", "gru", "rnn"):
        model, cfg, rec = build_model_for_dataset(name, vocab, ctx)
        with torch.no_grad():
            logits = model(torch.randint(0, vocab, (2, 12)))
        assert logits.shape == (2, 12, vocab), name
        actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if hasattr(model, "num_trainable_parameters"):
            assert model.num_trainable_parameters() == actual
        if name == "ultron":
            assert actual == rec["verified_actual_parameters"]
            assert abs(actual - 10000) / 10000 <= 0.005
            assert cfg.vocab_size == vocab
        else:
            assert rec["verified"] is True
            assert rec["verified_actual_parameters"] == actual == rec["exact_parameters"]
            assert abs(actual - 10000) / 10000 <= 0.01, (name, actual)
    with pytest.raises(KeyError):
        build_model_for_dataset("not-a-model", 30, 64)


def test_all_architectures_train_with_shared_trainer(tmp_path):
    tok = CharTokenizer(list("abcdefghijklmnopqrstuvwxyz"))
    vocab = tok.vocab_size  # 30
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, vocab, size=240)
    source = TokenStreamSource(tokens, context_length=16, name="unit")
    for idx, name in enumerate(("ultron", "nanogpt", "lstm", "gru", "rnn")):
        model, cfg, rec = build_model_for_dataset(name, vocab, 64)
        run_id = f"unit_train_{name}"
        overrides = dict(
            run_id=run_id, dataset="unit", model_name=name, seed=42, profile="unit",
            max_steps=2, batch_size=2, context_length=16, lr=1e-3, warmup_steps=1,
            evaluation_interval=2, logging_interval=1, checkpoint_interval=2,
            max_eval_batches=1, max_test_batches=1, eval_batch_size=2,
            device="cpu", threads=1, tensorboard=False,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            log_dir=str(tmp_path / "logs"),
            results_dir=str(tmp_path / "results"),
        )
        # TrainingConfig field is checkpointing_interval; load_training_config accepts checkpoint_interval.
        from training import load_training_config

        overrides["checkpoint_interval"] = 2
        overrides.pop("checkpointing_interval", None)
        tcfg = load_training_config(None, overrides)
        summary = Trainer(model, source, tcfg, tokenizer=tok, model_config=cfg, verbose=False).train()
        assert summary["status"] == "completed", name
        assert summary["steps_completed"] == 2 and summary["tokens_seen"] == 2 * 2 * 16
        assert math.isfinite(summary["best_val_loss"])
        assert summary["optimizer"]["num_optimizers"] == 1
        assert summary["optimizer"]["all_trainable_parameters_in_optimizer"] is True
        assert Path(summary["checkpoints"]["latest"]).exists()
