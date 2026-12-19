"""Statistical analysis of paired multi-seed benchmark results."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ultron.utils import atomic_write_json, atomic_write_text, load_json

METRICS_LOWER_BETTER = ("test_loss", "test_perplexity", "validation_loss", "validation_perplexity", "ood_loss", "ood_perplexity")
METRICS_HIGHER_BETTER = ("test_next_token_accuracy", "test_exact_match_accuracy", "ood_exact_match_accuracy")


def _paired_stats(a: List[float], b: List[float], higher_is_better: bool, seed: int = 12345, n_boot: int = 5000) -> Dict[str, Any]:
    """Paired comparison for ULTRON (a) vs baseline (b)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    n = int(min(len(x), len(y)))
    x, y = x[:n], y[:n]
    diff = x - y
    out: Dict[str, Any] = {
        "n_seeds": n,
        "ultron_values": x.tolist(),
        "baseline_values": y.tolist(),
        "paired_difference_ultron_minus_baseline": diff.tolist(),
        "ultron_mean": float(np.mean(x)) if n else None,
        "ultron_std": float(np.std(x, ddof=1)) if n > 1 else 0.0,
        "ultron_median": float(np.median(x)) if n else None,
        "baseline_mean": float(np.mean(y)) if n else None,
        "baseline_std": float(np.std(y, ddof=1)) if n > 1 else 0.0,
        "baseline_median": float(np.median(y)) if n else None,
        "mean_difference": float(np.mean(diff)) if n else None,
        "std_difference": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "relative_mean_difference_pct": (float(100.0 * np.mean(diff) / np.mean(y)) if n and np.mean(y) != 0 else None),
        "direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "ultron_better_seed_count": int(sum((xi > yi) if higher_is_better else (xi < yi) for xi, yi in zip(x, y))),
        "baseline_better_seed_count": int(sum((yi > xi) if higher_is_better else (yi < xi) for xi, yi in zip(x, y))),
    }
    if n >= 2:
        # Paired t-test and Cohen's d_z (finite sample correction noted)
        sd = float(np.std(diff, ddof=1))
        se = sd / math.sqrt(n)
        try:
            from scipy import stats as sps

            t_stat, p_val = sps.ttest_rel(x, y)
            out["paired_t_statistic"] = float(t_stat)
            out["paired_t_p_value"] = float(p_val)
            if n >= 5:
                try:
                    w_stat, w_p = sps.wilcoxon(diff)
                    out["wilcoxon_statistic"] = float(w_stat)
                    out["wilcoxon_p_value"] = float(w_p)
                except Exception:
                    pass
            tcrit = float(sps.t.ppf(0.975, df=n - 1))
            out["mean_diff_ci95_normal"] = [float(np.mean(diff) - tcrit * se), float(np.mean(diff) + tcrit * se)]
        except Exception:
            out["paired_t_statistic"] = (float(np.mean(diff) / se) if se > 0 else None)
            out["paired_t_p_value"] = None
        out["cohens_dz"] = float(np.mean(diff) / sd) if sd > 0 else None
        if n >= 4:
            # Bootstrap CI of the mean paired difference (deterministic seed).
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n, size=(int(n_boot), n))
            boot_means = diff[idx].mean(axis=1)
            out["mean_diff_ci95_bootstrap"] = [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))]
    else:
        out["note"] = "n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only"
    out["significant_at_0.05"] = bool(out.get("paired_t_p_value") is not None and out["paired_t_p_value"] < 0.05)
    return out


def run_statistical_analysis(
    comparison_path: str = "results/comparison.json",
    baseline_model: str = "nanogpt",
    reference_model: str = "ultron",
    write: bool = True,
) -> Dict[str, Any]:
    comp = load_json(comparison_path, default=None)
    if not comp:
        out = {"schema": "ultron-statistical-analysis-v1", "status": "unavailable", "reason": f"missing {comparison_path}"}
        if write:
            atomic_write_json("results/statistical_analysis.json", out)
        return out
    rows = comp.get("rows", [])
    datasets = sorted({r["dataset"] for r in rows if r.get("status") == "ok"})
    protocols = sorted({r["protocol"] for r in rows if r.get("status") == "ok"})
    analyses: List[Dict[str, Any]] = []
    for dataset in datasets:
        for protocol in protocols:
            ref_rows = {int(r["seed"]): r for r in rows if r.get("status") == "ok" and r["dataset"] == dataset and r["protocol"] == protocol and r["model_name"] == reference_model}
            base_rows = {int(r["seed"]): r for r in rows if r.get("status") == "ok" and r["dataset"] == dataset and r["protocol"] == protocol and r["model_name"] == baseline_model}
            common = sorted(set(ref_rows) & set(base_rows))
            if not common:
                continue
            for metric in METRICS_LOWER_BETTER + METRICS_HIGHER_BETTER:
                a = [ref_rows[s].get(metric) for s in common]
                b = [base_rows[s].get(metric) for s in common]
                pairs = [(s, av, bv) for s, av, bv in zip(common, a, b) if av is not None and bv is not None and math.isfinite(float(av)) and math.isfinite(float(bv))]
                if not pairs:
                    continue
                seeds, av, bv = zip(*pairs)
                higher = metric in METRICS_HIGHER_BETTER
                st = _paired_stats([float(v) for v in av], [float(v) for v in bv], higher_is_better=higher)
                st.update(
                    {
                        "dataset": dataset,
                        "protocol": protocol,
                        "reference_model": reference_model,
                        "baseline_model": baseline_model,
                        "metric": metric,
                        "seeds_used": list(seeds),
                    }
                )
                analyses.append(st)
    # primary summary convenience block
    primary = [
        a for a in analyses
        if a["metric"] in ("test_perplexity", "test_loss", "test_exact_match_accuracy") and a["protocol"] == "A_token_matched"
    ]
    out = {
        "schema": "ultron-statistical-analysis-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(comparison_path),
        "reference_model": reference_model,
        "baseline_model": baseline_model,
        "n_seeds_max": max((a["n_seeds"] for a in analyses), default=0),
        "metric_direction": {"lower_is_better": list(METRICS_LOWER_BETTER), "higher_is_better": list(METRICS_HIGHER_BETTER)},
        "analyses": analyses,
        "primary_headline": primary,
    }
    if write:
        atomic_write_json("results/statistical_analysis.json", out)
        atomic_write_text("reports/statistical_analysis.md", _markdown(out))
    return out


def _markdown(out: Dict[str, Any]) -> str:
    lines = ["# Statistical Analysis of Paired Seed Comparisons\n"]
    lines.append(f"Source: `{out['source']}`  |  Reference: `{out['reference_model']}` vs baseline: `{out['baseline_model']}`  |  Max paired seeds: {out['n_seeds_max']}\n")
    lines.append("\nDifferences are `ultron - baseline`; negative is better for loss/perplexity, positive is better for accuracy. "
                 "Confidence intervals and tests require n≥2 (bootstrap n≥4). With fewer seeds they are intentionally omitted rather than invented.\n")
    if out["analyses"]:
        lines.append("\n| Dataset | Protocol | Metric | n | ULTRON mean ± std | Baseline mean ± std | Mean diff | Rel. diff | ULTRON wins | p (paired t) | p (Wilcoxon) |")
        lines.append("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|")
        for a in out["analyses"]:
            if a["metric"] not in ("test_loss", "test_perplexity", "test_next_token_accuracy", "test_exact_match_accuracy", "ood_loss", "ood_perplexity", "ood_exact_match_accuracy"):
                continue
            p = a.get("paired_t_p_value")
            wp = a.get("wilcoxon_p_value")
            fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            rel = a.get("relative_mean_difference_pct")
            rel_txt = f"{rel:+.2f}%" if isinstance(rel, (int, float)) else "n/a"
            lines.append(
                f"| {a['dataset']} | {a['protocol']} | {a['metric']} | {a['n_seeds']} | "
                f"{a['ultron_mean']:.4f} ± {a['ultron_std']:.4f} | {a['baseline_mean']:.4f} ± {a['baseline_std']:.4f} | "
                f"{a['mean_difference']:+.4f} | {rel_txt} | "
                f"{a['ultron_better_seed_count']}/{a['n_seeds']} | {fmt(p)} | {fmt(wp)} |"
            )
    else:
        lines.append("\nNo paired rows available yet.\n")
    lines.append("\n## Per-seed test values (primary protocol, test perplexity / exact match)\n")
    for a in out["analyses"]:
        if a["protocol"] != "A_token_matched" or a["metric"] not in ("test_perplexity", "test_exact_match_accuracy"):
            continue
        lines.append(f"\n### {a['dataset']} — {a['metric']}\n")
        lines.append("| Seed | ULTRON | Baseline | Difference |")
        lines.append("|---:|---:|---:|---:|")
        for s, x, y in zip(a["seeds_used"], a["ultron_values"], a["baseline_values"]):
            lines.append(f"| {s} | {x:.4f} | {y:.4f} | {x - y:+.4f} |")
    return "\n".join(lines) + "\n"
