"""Tests for ablation configuration consistency and benchmark math helpers."""
from __future__ import annotations

import math

import pytest

from benchmarks.ablation import FIXED_HIDDEN_BY_VARIANT, _active_summary
from benchmarks.compare import estimated_training_flops, _extract_metrics
from benchmarks.parameter_match import build_ultron_config_dict, ultron_param_count_formula
from benchmarks.statistical_analysis import _paired_stats
from ultron import ULTRONCDFN, UltronConfig
from ultron.utils import load_yaml


def test_ablation_variants_defined_in_config():
    cfg = load_yaml("configs/experiments.yaml")
    variants = cfg["ablations"]["variants"]
    assert list(variants) == ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
    assert variants["A0"]["flags"] == {}
    assert variants["A1"]["flags"] == {"use_secondary": False}
    assert variants["A2"]["flags"] == {"use_refinement": False}
    assert variants["A3"]["flags"] == {"use_correction": False}
    assert variants["A4"]["flags"] == {"gate_mode": "fixed", "gate_fixed": 0.5}
    assert variants["A5"]["flags"]["gate_mode"] == "off"
    assert variants["A6"]["flags"] == {"primary_ffn_hidden": 24}
    assert FIXED_HIDDEN_BY_VARIANT == {"A6": ["primary_ffn_hidden"]}
    assert cfg["ablations"]["dataset"] == "shakespeare"
    assert cfg["ablations"]["natural"] is True and cfg["ablations"]["parameter_matched"] is True


def test_a0_models_are_canonical_complete_ultron():
    cfg_dict, rec = build_ultron_config_dict(64, 64, {}, parameter_matched=False)
    model = ULTRONCDFN(UltronConfig.from_dict(cfg_dict))
    assert model.num_trainable_parameters() == 10015
    matched_cfg, matched_rec = build_ultron_config_dict(64, 64, {}, parameter_matched=True)
    matched = ULTRONCDFN(UltronConfig.from_dict(matched_cfg))
    assert matched.num_trainable_parameters() == 10015
    assert matched_cfg == cfg_dict
    summary = _active_summary(matched_cfg)
    assert summary["use_secondary"] is True and summary["use_refinement"] is True and summary["use_correction"] is True
    assert summary["gate_mode"] == "adaptive"
    assert summary["primary_ffn_hidden"] == 58 and summary["secondary_ffn_hidden"] == 24
    assert summary["refinement_hidden"] == 12 and summary["correction_hidden"] == 8


def test_each_ablation_variant_is_internally_consistent():
    cfg = load_yaml("configs/experiments.yaml")["ablations"]["variants"]
    natural_expected = {"A0": 10015, "A1": 8503, "A2": 8635, "A3": 9407, "A4": 9942, "A5": 6946, "A6": 8349}
    for vid, spec in cfg.items():
        flags = spec["flags"]
        fixed = FIXED_HIDDEN_BY_VARIANT.get(vid)
        nat_cfg, _ = build_ultron_config_dict(64, 64, flags, parameter_matched=False, fixed_hidden=fixed)
        nat = ULTRONCDFN(UltronConfig.from_dict(nat_cfg))
        assert nat.num_trainable_parameters() == natural_expected[vid], vid
        assert nat.num_trainable_parameters() == ultron_param_count_formula(UltronConfig.from_dict(nat_cfg).to_dict())
        mat_cfg, mat_rec = build_ultron_config_dict(64, 64, flags, parameter_matched=True, fixed_hidden=fixed)
        mat = ULTRONCDFN(UltronConfig.from_dict(mat_cfg))
        assert mat_rec["within_tolerance"] is True
        assert abs(mat.num_trainable_parameters() - 10000) / 10000 <= 0.005, (vid, mat.num_trainable_parameters())
        if vid == "A6":
            assert mat_cfg["primary_ffn_hidden"] == 24 and nat_cfg["primary_ffn_hidden"] == 24
        if vid == "A4":
            assert mat.blocks[0].cdfn.gate is None and nat.blocks[0].cdfn.gate is None
        if vid == "A5":
            cdfn = mat.blocks[0].cdfn
            assert cdfn.secondary is None and cdfn.refinement is None and cdfn.correction is None and cdfn.gate is None


def test_protocol_b_flop_estimate_is_explicit():
    assert estimated_training_flops(10015, 500 * 32 * 64) == pytest.approx(6.0 * 10015 * 1024000)
    assert estimated_training_flops(0, 100) == 0.0
    # Equal tokens and ~equal params produce nearly equal budgets; scaling steps
    # by parameter count matches the ULTRON Protocol A FLOP budget.
    ultron_budget = estimated_training_flops(10015, 500 * 2048)
    baseline_params = 10056
    steps = round(ultron_budget / (6 * baseline_params * 2048))
    assert steps == 498
    ratio = estimated_training_flops(baseline_params, steps * 2048) / ultron_budget
    assert ratio == pytest.approx(498 * 10056 / (500 * 10015), rel=1e-9)
    assert abs(ratio - 1.0) < 0.005


def test_extract_metrics_schema_from_realistic_record():
    rec = {
        "run_id": "r1", "model_name": "ultron", "dataset": "shakespeare", "seed": 42, "profile": "quick",
        "trainable_parameters": 10038,
        "train_summary": {"steps_completed": 500, "requested_steps": 500, "batch_size": 32, "context_length": 64, "tokens_seen": 1024000, "supervised_tokens": 1024000, "wall_time_seconds": 5.0, "ms_per_step": 10.0, "tokens_per_second": 200000.0, "best_val_loss": 3.3, "best_val_perplexity": 27.1},
        "evaluation": {"splits": {
            "validation": {"perplexity": {"loss": 3.3, "perplexity": 27.1}},
            "test": {"perplexity": {"loss": 3.4, "perplexity": 29.9, "next_token_accuracy": 0.15}},
        }},
    }
    row = _extract_metrics(rec, "A_token_matched", {"extra_key": 1})
    assert row["protocol"] == "A_token_matched"
    assert row["trainable_parameters"] == 10038
    assert row["steps_completed"] == 500
    assert row["tokens_seen"] == 1024000
    assert row["validation_perplexity"] == 27.1
    assert row["test_perplexity"] == 29.9 and row["test_loss"] == 3.4
    assert row["test_next_token_accuracy"] == 0.15
    assert row["estimated_training_flops"] == pytest.approx(6 * 10038 * 1024000)
    assert row["test_exact_match_accuracy"] is None and row["ood_perplexity"] is None
    assert row["extra_key"] == 1
    assert row["status"] is None


def test_paired_stats_guards_small_n_and_computes_effect():
    # n=1: no significance tests or CI are fabricated.
    one = _paired_stats([1.0], [2.0], higher_is_better=False)
    assert one["n_seeds"] == 1
    assert one["mean_difference"] == -1.0
    assert one["ultron_better_seed_count"] == 1
    assert "paired_t_p_value" not in one
    assert "mean_diff_ci95_normal" not in one and "mean_diff_ci95_bootstrap" not in one
    assert "wilcoxon_p_value" not in one
    # n=2: paired t-test and CI appear, Wilcoxon does not (needs n>=5).
    two = _paired_stats([1.0, 1.5], [2.0, 2.5], higher_is_better=False)
    assert two["n_seeds"] == 2
    assert two["mean_difference"] == pytest.approx(-1.0)
    assert two["ultron_better_seed_count"] == 2
    assert math.isfinite(two["paired_t_p_value"])
    lo, hi = two["mean_diff_ci95_normal"]
    assert lo <= -1.0 <= hi
    assert "wilcoxon_p_value" not in two
    # Higher-is-better direction: ULTRON higher wins.
    acc = _paired_stats([0.6, 0.7, 0.8], [0.5, 0.6, 0.7], higher_is_better=True)
    assert acc["direction"] == "higher_is_better"
    assert acc["ultron_better_seed_count"] == 3
    assert acc["mean_difference"] == pytest.approx(0.1)
