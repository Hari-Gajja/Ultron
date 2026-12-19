#!/usr/bin/env python3
"""End-to-end reproducible pipeline orchestrator for ULTRON-CDFN Nano v0.1.

Profiles
--------
    smoke     20-step tiny smoke pipeline (full stage graph, minimal compute)
    quick     500-step benchmark/ablation/efficiency pipeline (CPU-friendly)
    standard  5,000-step research budget (heavy on CPU; not run by default)
    research  multi-seed primary comparison; uses --base-profile budget (default quick)

Examples
--------
    python run_all.py --profile smoke
    python run_all.py --profile quick
    python run_all.py --profile research --base-profile quick
    python run_all.py --profile standard --base-profile standard
    python run_all.py --profile quick --skip-setup --stages charts,report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ALL_DATASETS = ["shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"]
ALL_STAGES = ["matrix", "research", "ablations", "efficiency", "stats", "charts", "report"]


def _missing_natural_files() -> List[str]:
    missing = []
    for p in (
        "datasets/raw/tiny_shakespeare.txt",
        "datasets/raw/names.txt",
        "datasets/raw/tinystories_train.jsonl",
        "datasets/raw/tinystories_validation.jsonl",
        "datasets/raw/tinystories_test.jsonl",
    ):
        if not (PROJECT_ROOT / p).exists():
            missing.append(p)
    return missing


def _missing_synthetic_files() -> List[str]:
    missing = []
    for ds in ("arithmetic", "sequences", "logic", "patterns"):
        for split in ("train", "validation", "test", "ood"):
            p = PROJECT_ROOT / "datasets" / "synthetic" / f"{ds}_{split}.jsonl"
            if not p.exists():
                missing.append(str(p.relative_to(PROJECT_ROOT)))
    return missing


def ensure_data_ready(
    force: bool = False,
    skip_download: bool = False,
    skip_synthetic: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Download/prepare data as needed, validate splits and resolve parameter matching."""
    from benchmarks.parameter_match import run_parameter_matching
    from data.download import download_all
    from data.preprocess import prepare_all
    from data.synthetic import generate_all_synthetic
    from ultron.utils import atomic_write_json

    started = time.time()
    downloaded = False
    generated = False
    missing = _missing_natural_files()
    if not skip_download and (force or missing):
        if verbose:
            print(f"[setup] downloading natural datasets (force={force}, missing={len(missing)})", flush=True)
        download_all(force=force)
        downloaded = True
    elif verbose and missing:
        print(f"[setup] WARNING: missing natural files and --skip-download set: {missing}", flush=True)

    missing_syn = _missing_synthetic_files()
    if not skip_synthetic and (force or missing_syn):
        if verbose:
            print(f"[setup] generating synthetic datasets (force={force}, missing={len(missing_syn)})", flush=True)
        generate_all_synthetic(force=force)
        generated = True

    if verbose:
        print("[setup] preparing splits, tokenizers, dataset validation reports and manifest", flush=True)
    prep = prepare_all(force=force)
    matching = run_parameter_matching(write=True)
    tokenizer_sizes = {
        k: v.get("vocab_size")
        for k, v in (prep.get("tokenizers") or {}).items()
        if isinstance(v, dict) and "vocab_size" in v
    }
    summary = {
        "downloaded": downloaded,
        "generated_synthetic": generated,
        "tokenizer_vocab_sizes": tokenizer_sizes,
        "default_ultron_parameters": matching.get("default_ultron_param_count"),
        "parameter_matching_entries": list((matching.get("entries") or {}).keys()),
        "dataset_reports": "reports/dataset_statistics.json, reports/dataset_report.md",
        "parameter_report": "reports/parameter_accounting.md",
        "setup_seconds": round(time.time() - started, 2),
    }
    atomic_write_json("results/setup_summary.json", summary)
    if verbose:
        print(f"[setup] done in {summary['setup_seconds']}s; vocab sizes={tokenizer_sizes}", flush=True)
    return summary


def _profile_plan(profile: str, base_profile: Optional[str]) -> Dict[str, str]:
    if profile == "research":
        research_base = base_profile or "quick"
        run_profile = research_base
    else:
        run_profile = profile
        research_base = base_profile or profile
    if research_base not in ("smoke", "quick", "standard"):
        raise SystemExit(f"Unsupported research base profile: {research_base}")
    return {"profile": profile, "run_profile": run_profile, "research_base": research_base}


def run_pipeline(
    profile: str = "quick",
    base_profile: Optional[str] = None,
    seed: int = 42,
    stages: Optional[List[str]] = None,
    skip_setup: bool = False,
    force: bool = False,
    skip_download: bool = False,
    skip_synthetic: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    from experiments.run_suite import (
        stage_ablations,
        stage_charts,
        stage_efficiency,
        stage_matrix,
        stage_report,
        stage_research,
        stage_stats,
    )
    from ultron.utils import atomic_write_json

    plan = _profile_plan(profile, base_profile)
    requested = list(stages or ALL_STAGES)
    unknown = [s for s in requested if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"Unknown stages: {unknown}; choose from {ALL_STAGES}")

    t_start = time.time()
    out: Dict[str, Any] = {
        "schema": "ultron-run-all-summary-v1",
        "profile": profile,
        "run_profile": plan["run_profile"],
        "research_base_profile": plan["research_base"],
        "seed": int(seed),
        "stages": requested,
        "stage_results": {},
    }
    if not skip_setup:
        out["setup"] = ensure_data_ready(
            force=force,
            skip_download=skip_download,
            skip_synthetic=skip_synthetic,
            verbose=verbose,
        )
    else:
        out["setup"] = {"skipped": True}

    for stage in requested:
        t0 = time.time()
        if verbose:
            print(f"[run_all] stage={stage} profile={profile} run_profile={plan['run_profile']}", flush=True)
        if stage == "matrix":
            res = stage_matrix(profile=plan["run_profile"])
            out["stage_results"][stage] = {"rows": len(res.get("rows", []))}
        elif stage == "research":
            res = stage_research(base_profile=plan["research_base"])
            out["stage_results"][stage] = {"rows": len(res.get("rows", []))}
        elif stage == "ablations":
            res = stage_ablations(profile=plan["run_profile"], seed=int(seed))
            out["stage_results"][stage] = {"rows": len(res.get("rows", []))}
        elif stage == "efficiency":
            res = stage_efficiency()
            out["stage_results"][stage] = {"models": len(res.get("rows", []))}
        elif stage == "stats":
            res = stage_stats()
            out["stage_results"][stage] = {"analyses": len(res.get("analyses", []))}
        elif stage == "charts":
            res = stage_charts()
            out["stage_results"][stage] = {"charts": res.get("count")}
        elif stage == "report":
            txt = stage_report()
            out["stage_results"][stage] = {"characters": len(txt)}
        out["stage_results"][stage]["seconds"] = round(time.time() - t0, 2)
        if verbose:
            print(f"[run_all] stage={stage} finished in {time.time() - t0:.2f}s", flush=True)

    out["total_seconds"] = round(time.time() - t_start, 2)
    out["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write_json("results/run_all_summary.json", out)
    if verbose:
        print(f"[run_all] complete in {out['total_seconds']}s -> results/run_all_summary.json", flush=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_all.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--profile", default="quick", choices=("smoke", "quick", "standard", "research"))
    p.add_argument(
        "--base-profile",
        default=None,
        choices=("smoke", "quick", "standard"),
        help="Budget profile used by the multi-seed research stage (and by matrix/ablations when --profile research)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--stages",
        default=",".join(ALL_STAGES),
        help="Comma-separated stages: " + ",".join(ALL_STAGES),
    )
    p.add_argument("--skip-setup", action="store_true", help="Reuse existing datasets/tokenizers/parameter matching")
    p.add_argument("--force", action="store_true", help="Force redownload/regeneration during setup")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-synthetic", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    run_pipeline(
        profile=args.profile,
        base_profile=args.base_profile,
        seed=args.seed,
        stages=stages,
        skip_setup=args.skip_setup,
        force=args.force,
        skip_download=args.skip_download,
        skip_synthetic=args.skip_synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
