from __future__ import annotations

import pytest
import torch

from benchmarks.parameter_match import build_ultron_model, ultron_param_count_formula
from ultron import ULTRONCDFN, UltronConfig


def _has_module_prefix(model, prefix):
    return any(name.startswith(prefix) for name, _ in model.named_modules())


def test_a1_disable_secondary_removes_module_and_gate_input_dim():
    m = ULTRONCDFN(UltronConfig(use_secondary=False))
    cdfn = m.blocks[0].cdfn
    assert cdfn.secondary is None and cdfn.gate is not None
    assert cdfn.gate.in_dim == 2 * 24  # [h, P]
    assert m.num_trainable_parameters() == ultron_param_count_formula(m.config.to_dict())
    # no parameters attributable to secondary
    rows = {r["component"]: r for r in m.parameter_breakdown()}
    assert "Independent feature network (Q)" not in rows
    # natural count: secondary removed (1200), refinement input shrinks 72->48
    # (saves 24 * refinement_hidden = 288), gate input shrinks 72->48 (73->49 = 24).
    assert m.num_trainable_parameters() == 10015 - 1200 - 288 - 24 == 8503


def test_a2_disable_refinement_shrinks_correction_input():
    m = ULTRONCDFN(UltronConfig(use_refinement=False))
    cdfn = m.blocks[0].cdfn
    assert cdfn.refinement is None and cdfn.correction is not None
    assert cdfn._correction_in_dim == 24  # only P
    assert m.num_trainable_parameters() == 8635
    assert m.num_trainable_parameters() == ultron_param_count_formula(m.config.to_dict())


def test_a3_disable_correction():
    m = ULTRONCDFN(UltronConfig(use_correction=False))
    cdfn = m.blocks[0].cdfn
    assert cdfn.correction is None and cdfn.gate is not None
    assert m.num_trainable_parameters() == 10015 - 608 == 9407
    assert m.num_trainable_parameters() == ultron_param_count_formula(m.config.to_dict())


def test_a4_fixed_gate_has_no_gate_params_and_constant_half():
    m = ULTRONCDFN(UltronConfig(gate_mode="fixed", gate_fixed=0.5))
    cdfn = m.blocks[0].cdfn
    assert cdfn.gate is None
    assert m.num_trainable_parameters() == 10015 - 73 == 9942
    x = torch.randint(0, 64, (1, 8))
    out = m(x, return_dict=True)
    g = out["gate_values"]
    assert g is not None
    assert torch.allclose(g, torch.full_like(g, 0.5))
    diag = m(x, return_dict=True, collect_diagnostics=True)["diagnostics"]
    assert diag["gate_mean"] == pytest.approx(0.5, abs=1e-6)
    assert diag["gate_var"] == pytest.approx(0.0, abs=1e-8)
    # breakdown has no adaptive gate row
    comps = {r["component"] for r in m.parameter_breakdown()}
    assert "Adaptive gate (G)" not in comps


def test_a5_disable_entire_secondary_subsystem_is_attention_plus_primary():
    m = ULTRONCDFN(UltronConfig(use_secondary=False, use_refinement=False, use_correction=False, gate_mode="off"))
    cdfn = m.blocks[0].cdfn
    assert cdfn.secondary is None and cdfn.refinement is None and cdfn.correction is None and cdfn.gate is None
    assert cdfn.gate_mode == "off"
    assert m.num_trainable_parameters() == 1536 + 2400 + 144 + 2866 == 6946
    assert m.num_trainable_parameters() == ultron_param_count_formula(m.config.to_dict())
    # Forward works and internals contain only primary/secondary None
    x = torch.randint(0, 64, (1, 6))
    out = m(x, return_dict=True, collect_diagnostics=True)
    assert out["logits"].shape == (1, 6, 64)
    assert out["gate_values"] is None
    assert out["internals"]["secondary"] is None
    assert out["internals"]["refinement"] is None
    assert out["internals"]["correction"] is None
    assert out["diagnostics"]["secondary_path_active"] is False


def test_a6_fixed_width_primary_ffn_24():
    m = ULTRONCDFN(UltronConfig(primary_ffn_hidden=24))
    assert m.blocks[0].cdfn.primary.fc1.out_features == 24
    assert m.num_trainable_parameters() == 10015 - (2866 - (49 * 24 + 24)) == 8349
    assert m.num_trainable_parameters() == ultron_param_count_formula(m.config.to_dict())


def test_parameter_matched_ablations_near_10k_and_a6_keeps_primary_24():
    from benchmarks.parameter_match import make_base_ultron_config_dict, tune_ultron_config

    variants = {
        "A1": {"use_secondary": False},
        "A2": {"use_refinement": False},
        "A3": {"use_correction": False},
        "A4": {"gate_mode": "fixed", "gate_fixed": 0.5},
        "A5": {"use_secondary": False, "use_refinement": False, "use_correction": False, "gate_mode": "off"},
        "A6": {"primary_ffn_hidden": 24},
    }
    for vid, flags in variants.items():
        base = make_base_ultron_config_dict(64, 64, flags)
        fixed = ["primary_ffn_hidden"] if vid == "A6" else None
        tuned = tune_ultron_config(base, parameter_matched=True, target_parameters=10000, tolerance=0.005, fixed_hidden=fixed)
        cfg = tuned["config"]
        m = ULTRONCDFN(UltronConfig.from_dict(cfg))
        assert m.num_trainable_parameters() == tuned["final_parameters"]
        assert abs(m.num_trainable_parameters() - 10000) / 10000 <= 0.005, (vid, m.num_trainable_parameters())
        if vid == "A6":
            assert m.config.primary_ffn_hidden == 24
        if vid in ("A1",):
            assert m.blocks[0].cdfn.secondary is None
        if vid in ("A2",):
            assert m.blocks[0].cdfn.refinement is None
        if vid in ("A3",):
            assert m.blocks[0].cdfn.correction is None
        if vid == "A4":
            assert m.blocks[0].cdfn.gate is None
        if vid == "A5":
            assert m.blocks[0].cdfn.gate is None and m.blocks[0].cdfn.secondary is None
