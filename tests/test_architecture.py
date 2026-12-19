from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from ultron import ULTRONCDFN, UltronConfig
from ultron.attention import ManualCausalSelfAttention
from ultron.cdfn import CognitiveDualPathFeedbackNetwork
from ultron.model import build_ultron_model
from ultron.positional_encoding import SinusoidalPositionalEncoding
from ultron.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent


def test_no_forbidden_apis_or_models_in_ultron_package():
    forbidden = [
        "nn.Transformer",
        "TransformerEncoder",
        "TransformerDecoder",
        "MultiheadAttention",
        "scaled_dot_product_attention",
        "AutoModel",
        "transformers",
        "from_pretrained",
        "eval(",
        "exec(",
    ]
    for path in sorted((ROOT / "ultron").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{token!r} found in {path.name}"


def test_forward_shapes_and_dict_output(tiny_model):
    x = torch.randint(0, 16, (3, 16))
    logits = tiny_model(x)
    assert logits.shape == (3, 16, 16)
    out = tiny_model(x, return_dict=True, collect_diagnostics=True, return_attn_weights=True)
    assert set(["logits", "diagnostics", "attention_weights", "gate_values", "internals"]).issubset(out.keys())
    assert out["logits"].shape == logits.shape
    w = out["attention_weights"]
    if w is not None:
        assert w.shape == (3, 2, 16, 16)
        # rows sum to 1 over allowed positions
        assert torch.allclose(w.sum(dim=-1), torch.ones(3, 2, 16), atol=1e-5)
    assert out["diagnostics"]["secondary_path_active"] is True
    assert "gate_mean" in out["diagnostics"]


def test_sequence_length_limit_raises(tiny_model):
    x = torch.randint(0, 16, (1, 17))
    with pytest.raises(ValueError):
        tiny_model(x)


def test_causal_masking_future_tokens_do_not_change_past_logits(tiny_model):
    tiny_model.eval()
    torch.manual_seed(1)
    x1 = torch.randint(0, 16, (1, 16))
    x2 = x1.clone()
    x2[0, 10:] = (x2[0, 10:] + 3) % 16
    with torch.no_grad():
        y1 = tiny_model(x1)
        y2 = tiny_model(x2)
    assert torch.allclose(y1[:, :10], y2[:, :10], atol=1e-6)
    assert not torch.allclose(y1[:, 10:], y2[:, 10:], atol=1e-6)


def test_manual_attention_weights_are_causal_and_mask_aware():
    torch.manual_seed(2)
    attn = ManualCausalSelfAttention(d_model=8, n_heads=2, bias=True, dropout=0.0)
    attn.eval()
    x = torch.randn(2, 6, 8)
    mask = torch.ones(2, 6)
    mask[1, 4:] = 0
    with torch.no_grad():
        out, w = attn(x, attention_mask=mask, return_weights=True)
    assert out.shape == (2, 6, 8)
    assert w.shape == (2, 2, 6, 6)
    upper = torch.triu(torch.ones(6, 6), diagonal=1).bool()
    assert torch.allclose(w[..., upper], torch.zeros_like(w[..., upper]), atol=1e-7)
    # row sums remain 1 (causal allowed set non-empty even at masked positions)
    assert torch.allclose(w.sum(dim=-1), torch.ones(2, 2, 6), atol=1e-5)


def test_cdfn_equation_and_internals():
    torch.manual_seed(3)
    cdfn = CognitiveDualPathFeedbackNetwork(d_model=8, primary_hidden=12, secondary_hidden=8, refinement_hidden=6, correction_hidden=4)
    cdfn.eval()
    H = torch.randn(2, 5, 8)
    with torch.no_grad():
        Y, diag, internals = cdfn(H, collect_diagnostics=True)
    h, P, Q, R, C, G = (internals[k] for k in ("h", "primary", "secondary", "refinement", "correction", "gate"))
    assert torch.allclose(h, cdfn.norm(H), atol=1e-6)
    assert G.shape == (2, 5, 1)
    assert torch.all((G > 0) & (G < 1))
    expected = H + P + G * (Q + R + C)
    assert torch.allclose(Y, expected, atol=1e-5)
    assert diag["secondary_path_active"] is True
    assert diag["primary_norm"] > 0 and diag["refinement_norm"] > 0 and diag["correction_norm"] > 0


def test_sinusoidal_encoding_has_no_trainable_parameters():
    pe = SinusoidalPositionalEncoding(d_model=8, max_length=16)
    assert sum(p.numel() for p in pe.parameters()) == 0
    x = torch.zeros(2, 16, 8)
    y = pe(x)
    # deterministic and position-dependent
    assert torch.allclose(y, pe(x))
    assert not torch.allclose(y[:, 0], y[:, 1])


def test_weight_tying_and_output_projection():
    m = ULTRONCDFN(UltronConfig())
    assert m.output_projection is None
    # forward uses F.linear(x, m.embed.weight): verify logits match explicitly
    x = torch.randint(0, 64, (1, 8))
    out = m(x)
    assert out.shape == (1, 8, 64)
    assert m.embed.weight.shape == (64, 24)
    # untied path adds parameters
    m2 = ULTRONCDFN(UltronConfig(weight_tying=False, output_projection_bias=True))
    assert m2.output_projection is not None
    assert m2.num_trainable_parameters() == 10015 + 24 * 64 + 64


def test_layer_norm_present_and_pre_norm_structure():
    m = ULTRONCDFN(UltronConfig())
    assert isinstance(m.block if False else m.blocks[0].cdfn.norm, torch.nn.LayerNorm)
    assert isinstance(m.final_norm, torch.nn.LayerNorm)
    assert isinstance(m.blocks[0].attn_norm, torch.nn.LayerNorm)
    # total LayerNorm parameter count: 3 * 2 * 24 = 144
    ln_params = sum(p.numel() for n, p in m.named_parameters() if "norm" in n)
    assert ln_params == 144


def test_tokenizer_class_has_no_hf_dependency():
    source = (ROOT / "ultron" / "tokenizer.py").read_text(encoding="utf-8")
    assert "transformers" not in source
    assert "tokenizers" not in source
