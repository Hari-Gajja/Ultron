from __future__ import annotations

import math

import pytest
import torch

from ultron import ULTRONCDFN, UltronConfig
from ultron.initialization import initialize_weights, residual_scaled_std


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_initialization_is_deterministic_and_from_scratch():
    torch.manual_seed(123)
    m1 = ULTRONCDFN(UltronConfig())
    torch.manual_seed(123)
    m2 = ULTRONCDFN(UltronConfig())
    s1, s2 = _state(m1), _state(m2)
    assert s1.keys() == s2.keys()
    for k in s1:
        assert torch.equal(s1[k], s2[k]), k
    assert m1.num_trainable_parameters() == 10015
    # Non-trainable sinusoidal buffer has zero parameters and finite values.
    pe = m1.pos_encoding.pe
    assert torch.isfinite(pe).all()
    assert sum(p.numel() for p in m1.pos_encoding.parameters()) == 0


def test_initialization_scales_embeddings_xavier_and_residual_projections():
    torch.manual_seed(0)
    m = ULTRONCDFN(UltronConfig())
    emb = m.embed.weight.detach()
    # 64 * 24 = 1536 samples; expected empirical std 0.2, allow sampling error.
    assert emb.std().item() == pytest.approx(0.2, abs=0.02)
    # LayerNorm and biases start at identity / zero.
    for name, p in m.named_parameters():
        if "norm" in name and name.endswith("weight"):
            assert torch.allclose(p, torch.ones_like(p)), name
        elif "norm" in name and name.endswith("bias"):
            assert torch.allclose(p, torch.zeros_like(p)), name
        elif name.endswith(".bias"):
            assert torch.allclose(p, torch.zeros_like(p)), name
    # Residual output projections are scaled by 1/sqrt(2) relative to Xavier.
    o = m.blocks[0].attention.o_proj.weight.detach()
    expected_o = math.sqrt(2.0 / (24 + 24)) / math.sqrt(2.0)
    assert o.std().item() == pytest.approx(expected_o, rel=0.08)
    fc1 = m.blocks[0].cdfn.primary.fc1.weight.detach()
    expected_fc1 = math.sqrt(2.0 / (24 + 58))
    assert fc1.std().item() == pytest.approx(expected_fc1, rel=0.06)
    fc2 = m.blocks[0].cdfn.primary.fc2.weight.detach()
    expected_fc2 = math.sqrt(2.0 / (58 + 24)) / math.sqrt(2.0)
    assert fc2.std().item() == pytest.approx(expected_fc2, rel=0.08)
    assert residual_scaled_std(1, 0.2) == pytest.approx(0.2 / math.sqrt(2.0))


def test_initialize_weights_options_and_validation():
    torch.manual_seed(1)
    m = ULTRONCDFN(UltronConfig(embedding_init_std=0.05, linear_init="xavier_uniform", residual_projection_scale=1.0))
    assert m.embed.weight.detach().std().item() == pytest.approx(0.05, abs=0.008)
    # Residual scaling 1.0 leaves fan-in/fan-out Xavier scale intact.
    fc2 = m.blocks[0].cdfn.primary.fc2.weight.detach()
    assert fc2.std().item() == pytest.approx(math.sqrt(2.0 / (58 + 24)), rel=0.08)
    with pytest.raises(ValueError):
        initialize_weights(m, linear_init="bogus")
    with pytest.raises(ValueError):
        initialize_weights(m, embedding_std=0.0)
    with pytest.raises(ValueError):
        initialize_weights(m, residual_scale=-1.0)


def test_loss_starts_near_uniform_and_forward_is_finite():
    torch.manual_seed(0)
    m = ULTRONCDFN(UltronConfig()).eval()
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        logits = m(x)
    assert logits.shape == (2, 16, 64)
    assert torch.isfinite(logits).all()
    # Initial logits are modestly scaled (no exploding tied output).
    assert logits.abs().max().item() < 10.0
    diag = m(x, return_dict=True, collect_diagnostics=True)["diagnostics"]
    assert diag["attention_entropy"] > 0.0
    assert 0.0 < diag["gate_mean"] < 1.0
    assert 0.0 < diag["primary_norm"] < 100.0
