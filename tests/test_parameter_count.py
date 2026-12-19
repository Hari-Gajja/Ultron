from __future__ import annotations

import torch

from benchmarks.parameter_match import (
    build_ultron_config_dict,
    build_ultron_model,
    nanogpt_parameter_count,
    nanogpt_search,
    tune_ultron_config,
    ultron_param_count_formula,
    make_base_ultron_config_dict,
)
from ultron import ULTRONCDFN, UltronConfig


def test_default_ultron_exact_parameter_count_10015():
    model = ULTRONCDFN(UltronConfig())
    assert model.num_trainable_parameters() == 10015
    assert ultron_param_count_formula(UltronConfig().to_dict()) == 10015


def test_parameter_breakdown_sums_and_expected_components():
    model = ULTRONCDFN(UltronConfig())
    rows = model.parameter_breakdown()
    total = sum(r["parameters"] for r in rows)
    assert total == model.num_trainable_parameters() == 10015
    by_name = {r["component"]: r["parameters"] for r in rows}
    assert by_name["Token embeddings (tied output projection)"] == 64 * 24 == 1536
    assert by_name["Attention projections (Q, K, V, O)"] == 2400
    assert by_name["LayerNorm modules"] == 144
    assert by_name["Primary FFN"] == 2866
    assert by_name["Independent feature network (Q)"] == 1200
    assert by_name["Refinement network (R)"] == 1188
    assert by_name["Correction network (C)"] == 608
    assert by_name["Adaptive gate (G)"] == 73
    assert all(0 < r["percentage"] <= 100 for r in rows)
    shapes = model.shape_summary()
    assert sum(r["parameters"] for r in shapes) == 10015
    assert all(r["parameters"] == 1 or True for r in shapes)
    import math
    for r in shapes:
        prod = math.prod(r["shape"])
        assert prod == r["parameters"]


def test_formula_matches_actual_for_varied_configs():
    for kwargs in [
        dict(vocab_size=30, context_length=32),
        dict(vocab_size=69, primary_ffn_hidden=57),
        dict(use_secondary=False),
        dict(use_refinement=False),
        dict(use_correction=False),
        dict(gate_mode="fixed", gate_fixed=0.5),
        dict(use_secondary=False, use_refinement=False, use_correction=False, gate_mode="off"),
        dict(primary_ffn_hidden=24),
        dict(weight_tying=False, output_projection_bias=True),
        dict(linear_bias=False),
    ]:
        cfg = UltronConfig(**kwargs)
        model = ULTRONCDFN(cfg)
        assert model.num_trainable_parameters() == ultron_param_count_formula(cfg.to_dict()), kwargs


def test_auto_tuning_keeps_expanded_vocab_within_half_percent():
    for vocab in (64, 69, 94, 30, 42, 19, 17):
        cfg, rec = build_ultron_config_dict(vocab, 64, None, parameter_matched=True, target_parameters=10000, tolerance=0.005)
        model = ULTRONCDFN(UltronConfig.from_dict(cfg))
        assert model.num_trainable_parameters() == rec["final_parameters"]
        assert abs(model.num_trainable_parameters() - 10000) / 10000 <= 0.005
        assert rec["within_tolerance"]
        if vocab == 64:
            # default config already within tolerance: left untouched
            assert rec["final_parameters"] == 10015
            assert rect_unchanged(rec)
        assert cfg["vocab_size"] == vocab
        assert all(cfg[k] >= 1 for k in ("primary_ffn_hidden", "secondary_ffn_hidden", "refinement_hidden", "correction_hidden"))


def rect_unchanged(rec):
    return rec["tuned"] is False and rec["l1_hidden_change"] == 0


def test_auto_tuning_can_fix_primary_width_for_a6():
    model, rec = build_ultron_model(64, 64, {"primary_ffn_hidden": 24}, parameter_matched=True, tolerance=0.005, fixed_hidden=["primary_ffn_hidden"])
    cfg = model.config
    assert cfg.primary_ffn_hidden == 24
    assert abs(model.num_trainable_parameters() - 10000) / 10000 <= 0.005
    assert rec["within_tolerance"]


def test_nanogpt_formula_and_search_verification():
    # Verify the formula against an actual instantiation for several configs.
    from benchmarks.parameter_match import NanoGPTAdapter, NanoGPTConfig

    for n_layer, n_embd, bias in [(1, 24, False), (1, 24, True), (4, 13, False), (2, 18, True)]:
        formula = nanogpt_parameter_count(64, 64, n_layer, n_embd, bias)
        m = NanoGPTAdapter(NanoGPTConfig(vocab_size=64, block_size=64, n_layer=n_layer, n_embd=n_embd, n_head=4 if n_embd % 4 == 0 else 1, bias=bias))
        assert m.num_trainable_parameters() == formula
    s = nanogpt_search(64, 64)
    assert s["verified"] and s["verified_actual_parameters"] == s["exact_parameters"]
    assert s["meets_configured_tolerance"] and abs(s["deviation_from_target"]) <= 0.01
    s69 = nanogpt_search(69, 64)
    assert s69["verified_actual_parameters"] == s69["exact_parameters"]
    assert s69["within_1pct_target"]
