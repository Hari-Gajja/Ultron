"""Reproducible experiment-suite driver for ULTRON-CDFN Nano v0.1.

Runs the benchmark matrix, the multi-seed research comparison on Shakespeare,
the A0-A6 ablation study, statistical analysis, efficiency benchmark, charts
and the research report.  Every stage can be selected independently.

Examples
--------
    python experiments/run_suite.py --stages matrix,research,ablations,stats
    python experiments/run_suite.py --stages efficiency
    python experiments/run_suite.py --stages charts,report
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultron.utils import atomic_write_json, atomic_write_text, load_json, project_path  # noqa: E402
from benchmarks.compare import _write_comparison_csv, run_benchmark_matrix, run_primary_comparison  # noqa: E402
from benchmarks.ablation import run_ablations  # noqa: E402
from benchmarks.efficiency import run_efficiency_benchmark  # noqa: E402
from benchmarks.statistical_analysis import run_statistical_analysis  # noqa: E402
from visualization import generate_all_charts, generate_research_report  # noqa: E402

ALL_DATASETS = ["shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"]
RESEARCH_SEEDS = [42, 123, 456, 789, 2026]
SECONDARY_MODELS = ["lstm", "gru", "rnn"]


def stage_matrix(profile: str = "quick") -> Dict[str, Any]:
    print(f"[suite] matrix stage profile={profile}", flush=True)
    seed42 = run_benchmark_matrix(
        profile=profile,
        datasets=ALL_DATASETS,
        seeds=[42],
        primary_dataset="shakespeare",
        primary_seeds=[42],
        secondary_models=SECONDARY_MODELS,
        secondary_seeds=[42],
        include_compute_protocol=True,
        verbose=True,
        write=False,
    )
    atomic_write_json("results/matrix_quick.json", seed42)
    return seed42


def stage_research(base_profile: str = "quick") -> Dict[str, Any]:
    print(f"[suite] research stage base_profile={base_profile}", flush=True)
    res = run_primary_comparison(
        profile="research",
        base_profile=base_profile,
        dataset="shakespeare",
        models=["ultron", "nanogpt"],
        seeds=RESEARCH_SEEDS,
        include_compute_protocol=True,
        verbose=True,
        write=False,
    )
    # Merge the 5-seed research rows into the cross-dataset comparison: they
    # replace the single-seed quick Shakespeare ULTRON/nanoGPT rows so that the
    # primary dataset has exactly five unique seeds (no duplicate seed 42).
    matrix_path = project_path("results", "matrix_quick.json")
    matrix = load_json(matrix_path, default=None)
    if matrix and isinstance(matrix, dict) and matrix.get("rows"):
        kept = [
            r for r in matrix["rows"]
            if not (r.get("dataset") == "shakespeare" and r.get("model_name") in ("ultron", "nanogpt"))
        ]
        combined_rows = kept + list(res.get("rows", []))
        combined_runs = dict(matrix.get("runs", {}))
        combined_runs.update(res.get("runs", {}))
        out = dict(matrix)
        out["rows"] = combined_rows
        out["runs"] = combined_runs
        out["research_profile"] = res.get("profile")
        out["research_base_profile"] = base_profile
        out["research_seeds"] = list(RESEARCH_SEEDS)
        out["research_models"] = res.get("models")
        out["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    else:
        out = res
        out["schema"] = "ultron-benchmark-matrix-v1"
    atomic_write_json("results/comparison.json", out)
    _write_comparison_csv(out.get("rows", []))
    atomic_write_json("results/research_comparison.json", res)
    return out


def stage_ablations(profile: str = "quick", seed: int = 42) -> Dict[str, Any]:
    print(f"[suite] ablations stage profile={profile} seed={seed}", flush=True)
    return run_ablations(profile=profile, dataset="shakespeare", seed=seed, include_natural=True, verbose=True)


def stage_efficiency() -> Dict[str, Any]:
    print("[suite] efficiency stage", flush=True)
    return run_efficiency_benchmark(
        dataset="shakespeare", models=("ultron", "nanogpt", "lstm", "gru", "rnn"), write=True
    )


def stage_stats() -> Dict[str, Any]:
    print("[suite] statistical analysis stage", flush=True)
    return run_statistical_analysis(write=True)


def stage_charts() -> Dict[str, Any]:
    print("[suite] charts stage", flush=True)
    return generate_all_charts(write=True)


def stage_report() -> str:
    print("[suite] report stage", flush=True)
    return generate_research_report(write=True)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        default="matrix,research,ablations,efficiency,stats,charts,report",
        help="comma-separated stages: matrix,research,ablations,efficiency,stats,charts,report",
    )
    parser.add_argument("--profile", default="quick")
    parser.add_argument("--base-profile", default="quick")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    requested = [s.strip() for s in args.stages.split(",") if s.strip()]
    summary: Dict[str, Any] = {}
    for stage in requested:
        t0 = time.time()
        if stage == "matrix":
            res = stage_matrix(profile=args.profile)
            summary[stage] = {"rows": len(res.get("rows", [])), "seconds": round(time.time() - t0, 2)}
        elif stage == "research":
            res = stage_research(base_profile=args.base_profile)
            summary[stage] = {"rows": len(res.get("rows", [])), "seconds": round(time.time() - t0, 2)}
        elif stage == "ablations":
            res = stage_ablations(profile=args.profile, seed=args.seed)
            summary[stage] = {"rows": len(res.get("rows", [])), "seconds": round(time.time() - t0, 2)}
        elif stage == "efficiency":
            res = stage_efficiency()
            summary[stage] = {"models": len(res.get("rows", [])), "seconds": round(time.time() - t0, 2)}
        elif stage == "stats":
            res = stage_stats()
            summary[stage] = {"analyses": len(res.get("analyses", [])), "seconds": round(time.time() - t0, 2)}
        elif stage == "charts":
            res = stage_charts()
            summary[stage] = {"charts": res.get("count"), "seconds": round(time.time() - t0, 2)}
        elif stage == "report":
            txt = stage_report()
            summary[stage] = {"characters": len(txt), "seconds": round(time.time() - t0, 2)}
        else:
            raise SystemExit(f"Unknown stage: {stage}")
        print(f"[suite] stage={stage} done in {time.time() - t0:.2f}s", flush=True)
    atomic_write_json("results/experiment_suite_run.json", {
        "stages": requested,
        "summary": summary,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    print(f"[suite] completed stages={requested}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
