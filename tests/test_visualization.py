from __future__ import annotations

import math

from visualization import plots, report


def test_sixteen_charts_registered_with_expected_names():
    funcs = plots.CHART_FUNCTIONS
    assert len(funcs) == 16
    names = [name for name, _ in funcs]
    assert len(set(names)) == 16
    for required in (
        "01_dataset_splits",
        "02_tokenizer_vocab",
        "03_training_curves",
        "04_validation_ppl_by_seed",
        "05_test_perplexity_primary",
        "06_protocol_token_vs_compute_matched",
        "07_natural_datasets_comparison",
        "08_synthetic_task_accuracy",
        "09_ood_generalization_gap",
        "10_ablation_perplexity",
        "11_gate_histogram",
        "12_gate_by_position",
        "13_gradient_norms_by_component",
        "14_parameter_allocation",
        "15_efficiency_training_throughput",
        "16_efficiency_inference_latency",
    ):
        assert required in names


def test_report_markdown_helpers_handle_missing_and_infinite_values():
    assert report._fmt(None) == "n/a"
    assert report._fmt(float("nan")) == "n/a"
    assert report._fmt(float("inf")) == "inf"
    assert report._fmt(2.345, 2) == "2.35"
    assert report._fmt(-0.5, 2, signed=True) == "-0.50"
    assert report._fmt(0.5, 2, signed=True) == "+0.50"
    assert report._pct(None) == "n/a"
    assert report._pct(0.0125) == "+1.25%"
    table = report._table(["A", "B"], [["x", "y"], ["z", None]])
    assert table[0] == "| A | B |"
    assert table[1] == "|---|---|"
    assert table[2] == "| x | y |"
    assert table[3] == "| z | None |"
    assert report._ms([]) == (float("nan"), float("nan")) or (
        math.isnan(report._ms([])[0]) and math.isnan(report._ms([])[1])
    )
    m, s = report._ms([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-12
    assert s > 0.0
    m1, s1 = report._ms([5.0])
    assert m1 == 5.0 and s1 == 0.0


def test_generated_charts_and_report_if_present():
    import json
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "results" / "charts_manifest.json"
    if not manifest_path.exists():
        pytest.skip("charts have not been generated in this checkout yet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["count"] == 16
    assert manifest["formats"] == ["png", "svg"]
    assert len(manifest["charts"]) == 16
    names = [c["name"] for c in manifest["charts"]]
    assert len(set(names)) == 16
    for chart in manifest["charts"]:
        for key in ("png", "svg"):
            p = root / chart[key]
            assert p.exists(), p
            assert p.stat().st_size > 1000, (p, p.stat().st_size)
        assert chart["sources"], chart["name"]
    report_path = root / "reports" / "ULTRON_CDFN_RESEARCH_REPORT.md"
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
        assert len(text) > 5000
        for heading in ("## 0. Executive Summary", "## 2. Architecture and Parameter Accounting", "## 5. Controlled Benchmark Results", "## 7. Ablation Study (A0–A6)"):
            assert heading in text
