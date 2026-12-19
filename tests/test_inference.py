from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from inference.generate import generate_from_checkpoint, generate_text
from inference.sampling import batched_greedy_by_length, filter_logits, generate_ids
from training import TrainingConfig, WarmupCosineScheduler, build_optimizer, save_checkpoint
from ultron import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer


class _ConstantModel(nn.Module):
    forward_accepts_attention_mask = False

    def __init__(self, vocab_size: int, token: int, context_length: int = 8):
        super().__init__()
        self.vocab_size = vocab_size
        self.token = token
        self.dummy = nn.Parameter(torch.zeros(1))
        self.config = type("C", (), {"context_length": context_length})()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab_size)
        logits[:, -1, self.token] = 5.0
        return logits


def _tiny_model_and_tokenizer():
    tok = CharTokenizer(list("abcdefghij"))
    cfg = UltronConfig(
        vocab_size=tok.vocab_size, context_length=16, embedding_dimension=8, attention_heads=2, head_dimension=4,
        transformer_blocks=1, primary_ffn_hidden=12, secondary_ffn_hidden=8, refinement_hidden=6, correction_hidden=4,
        dropout=0.0, target_parameters=1000, parameter_tolerance=0.5,
    )
    torch.manual_seed(0)
    return ULTRONCDFN(cfg), tok


def test_filter_logits_top_k_and_top_p():
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.5, 4.0, 3.5, 1.0]])
    topk = filter_logits(logits, top_k=2)
    finite = torch.isfinite(topk)
    assert finite.sum(dim=-1).tolist() == [2, 2]
    assert topk.argmax(dim=-1).tolist() == logits.argmax(dim=-1).tolist()
    assert topk[0, 2].item() == float("-inf") and topk[0, 3].item() == float("-inf")
    topp = filter_logits(logits, top_p=0.8)
    probs = torch.softmax(topp, dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)
    # Top token is always retained; distribution mass reaches >= top_p.
    assert topp.argmax(dim=-1).tolist() == logits.argmax(dim=-1).tolist()
    kept_probs = torch.softmax(logits, dim=-1)
    sorted_p = torch.sort(kept_probs, descending=True).values
    cum = torch.cumsum(sorted_p, dim=-1)
    assert (cum[..., -1] >= 0.8).all()
    # Unfiltered when parameters are None or out of (0,1) range.
    assert torch.equal(filter_logits(logits), logits)
    assert torch.equal(filter_logits(logits, top_k=None, top_p=1.0), logits)


def test_generate_ids_greedy_is_deterministic_and_shapes():
    tok = CharTokenizer(list("abcdefghij"))
    cfg = UltronConfig(
        vocab_size=tok.vocab_size, context_length=16, embedding_dimension=8, attention_heads=2, head_dimension=4,
        primary_ffn_hidden=12, secondary_ffn_hidden=8, refinement_hidden=6, correction_hidden=4,
    )
    model = ULTRONCDFN(cfg).eval()
    prompt = torch.tensor([[tok.bos_id, 4, 5]], dtype=torch.long)
    s1, r1 = generate_ids(model, prompt, max_new_tokens=6, greedy=True, eos_id=tok.eos_id)
    s2, r2 = generate_ids(model, prompt, max_new_tokens=6, greedy=True, eos_id=tok.eos_id)
    assert torch.equal(s1, s2) and r1 == r2
    assert s1.shape[0] == 1 and s1.shape[1] >= prompt.shape[1] + 1
    assert s1.shape[1] <= prompt.shape[1] + 6
    assert torch.equal(s1[:, : prompt.shape[1]], prompt)
    assert r1[0] in ("eos", "max_new_tokens")
    # Sampling with a controlled generator is reproducible for equal seeds.
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    a, _ = generate_ids(model, prompt, max_new_tokens=5, temperature=0.8, top_k=4, top_p=0.9, generator=g1)
    b, _ = generate_ids(model, prompt, max_new_tokens=5, temperature=0.8, top_k=4, top_p=0.9, generator=g2)
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        generate_ids(model, torch.tensor([1, 2, 3]))


def test_generate_ids_stops_at_eos_and_respects_greedy_override():
    eos_id = 4
    model = _ConstantModel(vocab_size=12, token=eos_id)
    prompt = torch.tensor([[1, 2, 3]])
    seq, reasons = generate_ids(model, prompt, max_new_tokens=8, greedy=True, eos_id=eos_id)
    assert seq.shape == (1, 4) and seq[0, -1].item() == eos_id
    assert reasons == ["eos"]
    # Even with temperature > 0, greedy=True forces argmax (here EOS on first step).
    seq_g, reasons_g = generate_ids(model, prompt, max_new_tokens=8, temperature=0.7, greedy=True, eos_id=eos_id)
    assert seq_g.shape == (1, 4) and reasons_g == ["eos"]
    # Without stop_on_eos, all tokens are generated.
    seq_all, reasons_all = generate_ids(model, prompt, max_new_tokens=5, greedy=True, eos_id=eos_id, stop_on_eos=False)
    assert seq_all.shape == (1, 8)
    assert reasons_all == ["max_new_tokens"]
    # Non-EOS constant token runs to the max length.
    model2 = _ConstantModel(vocab_size=12, token=7)
    seq2, reasons2 = generate_ids(model2, prompt, max_new_tokens=5, greedy=True, eos_id=eos_id)
    assert seq2.shape == (1, 8) and reasons2 == ["max_new_tokens"]
    assert (seq2[0, 3:] == 7).all()


def test_generate_text_greedy_sampling_and_empty_prompt_bos():
    model, tok = _tiny_model_and_tokenizer()
    out1 = generate_text(model, tok, prompt="abc", max_new_tokens=8, greedy=True, device="cpu", context_length=16)
    out2 = generate_text(model, tok, prompt="abc", max_new_tokens=8, greedy=True, device="cpu", context_length=16)
    assert out1["generated_text"] == out2["generated_text"]
    assert out1["prompt"] == "abc" and out1["prompt_ids"] == tok.encode("abc")
    assert out1["full_text"] == "abc" + out1["generated_text"]
    assert out1["stop_reason"] in ("eos", "max_new_tokens")
    assert len(out1["generated_ids"]) <= 8
    assert all(0 <= i < tok.vocab_size for i in out1["generated_ids"])
    empty = generate_text(model, tok, prompt="", max_new_tokens=3, greedy=True, device="cpu", context_length=16)
    assert empty["prompt_ids"] == [tok.bos_id]
    # Fixed seed yields identical sampled output; top-k/top-p settings recorded.
    s1 = generate_text(model, tok, prompt="ab", max_new_tokens=6, temperature=0.9, top_k=5, top_p=0.95, seed=77, device="cpu", context_length=16)
    s2 = generate_text(model, tok, prompt="ab", max_new_tokens=6, temperature=0.9, top_k=5, top_p=0.95, seed=77, device="cpu", context_length=16)
    assert s1["generated_ids"] == s2["generated_ids"]
    assert s1["top_k"] == 5 and s1["top_p"] == 0.95 and s1["temperature"] == 0.9
    assert s1["greedy"] is False and s1["seed"] == 77


def test_batched_greedy_by_length_groups_varying_prompt_lengths():
    eos_id = 3
    model = _ConstantModel(vocab_size=10, token=5)
    prompts = [[1, 2, 3], [4], [1, 2, 3, 4], [5]]
    res = batched_greedy_by_length(model, prompts, max_new_tokens=4, eos_id=eos_id, context_length=8, batch_size=2, device=torch.device("cpu"))
    assert len(res) == len(prompts)
    assert all(r == [5, 5, 5, 5] for r in res)
    assert batched_greedy_by_length(model, [], max_new_tokens=4, eos_id=eos_id) == []
    eos_model = _ConstantModel(vocab_size=10, token=eos_id)
    res_e = batched_greedy_by_length(eos_model, prompts, max_new_tokens=4, eos_id=eos_id, context_length=8, device=torch.device("cpu"))
    assert all(r == [eos_id] for r in res_e)


def test_generate_from_checkpoint_roundtrip(tmp_path):
    model, tok = _tiny_model_and_tokenizer()
    tok2 = CharTokenizer(list("abcdefghij"))
    opt = build_optimizer(model, lr=1e-3)
    sched = WarmupCosineScheduler(1e-3, 1e-4, 1, 2)
    tcfg = TrainingConfig(run_id="unit_gen", dataset="unit", model_name="ultron", context_length=16)
    ckpt = tmp_path / "unit_gen_best.pt"
    save_checkpoint(
        ckpt, model=model, optimizer=opt, scheduler=sched, step=9, model_name="ultron",
        model_config=model.config, training_config=tcfg, tokenizer_dict=tok2.to_dict(),
        rng=None, best_val_loss=2.5, extra={"run_id": "unit_gen", "dataset": "unit", "seed": 1},
    )
    out = generate_from_checkpoint(str(ckpt), "abc", max_new_tokens=5, greedy=True, device="cpu")
    assert out["checkpoint"] == str(ckpt)
    assert out["model_name"] == "ultron"
    assert out["checkpoint_step"] == 9
    assert out["trainable_parameters"] == model.num_trainable_parameters()
    assert out["full_text"].startswith("abc")
    assert out["prompt"] == "abc"
    # The newly instantiated model loaded weights exactly: greedy logits match.
    restored, _, _ = __import__("benchmarks.models", fromlist=["model_from_checkpoint"]).model_from_checkpoint(str(ckpt))
    x = torch.tensor([[tok.bos_id, 4]])
    with torch.no_grad():
        assert torch.allclose(model(x), restored(x), atol=1e-6)
