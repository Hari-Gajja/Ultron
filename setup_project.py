#!/usr/bin/env python3
"""One-shot project setup for ULTRON-CDFN Nano v0.1.

Creates all required directories, bootstraps `.venv` and installs
requirements.txt when the environment is missing, downloads the three
natural-language datasets (Tiny Shakespeare, Names, bounded TinyStories),
generates the four synthetic datasets, prepares splits/tokenizers/validation
reports, resolves parameter-matched configurations and verifies the default
10,015-parameter ULTRON-CDFN model.

Usage:
    python setup_project.py
    python setup_project.py --force
    python setup_project.py --skip-download --skip-synthetic
    python setup_project.py --verify-only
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

REQUIRED_DIRS = [
    "configs",
    "ultron",
    "data",
    "training",
    "benchmarks",
    "evaluation",
    "inference",
    "visualization",
    "tests",
    "experiments",
    "external",
    "datasets",
    "datasets/raw",
    "datasets/splits",
    "datasets/synthetic",
    "datasets/processed",
    "datasets/processed/tokenizers",
    "datasets/manifests",
    "checkpoints",
    "results",
    "results/training",
    "results/eval",
    "results/runs",
    "logs",
    "reports",
]


def create_directories() -> List[str]:
    created = []
    for rel in REQUIRED_DIRS:
        path = PROJECT_ROOT / rel
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(rel)
    return created


def verify_project() -> Dict[str, Any]:
    from ultron import ULTRONCDFN, UltronConfig

    model = ULTRONCDFN(UltronConfig())
    params = model.num_trainable_parameters()
    result = {
        "default_ultron_trainable_parameters": params,
        "default_ultron_target": 10000,
        "default_param_deviation_pct": round(100.0 * (params - 10000) / 10000, 4),
        "required_paths": {},
    }
    required = [
        "configs/ultron_10k.yaml",
        "configs/training.yaml",
        "configs/datasets.yaml",
        "configs/experiments.yaml",
        "configs/baseline_10k.yaml",
        "external/nanoGPT/model.py",
        "external/nanoGPT/LICENSE",
        "datasets/manifests/dataset_manifest.json",
        "datasets/manifests/tokenizer_manifest.json",
        "results/parameter_matching.json",
        "reports/parameter_accounting.md",
        "reports/dataset_statistics.json",
        "reports/dataset_report.md",
    ]
    for rel in required:
        result["required_paths"][rel] = (PROJECT_ROOT / rel).exists()
    result["all_required_paths_present"] = all(result["required_paths"].values())
    result["parameter_target_ok"] = params == 10015
    return result


def ensure_environment(create_venv: bool = True, install_deps: bool = False) -> Dict[str, Any]:
    """Create .venv and install requirements when missing or explicitly requested.

    Existing environments are reused as-is unless ``install_deps`` is set, so
    re-running setup offline remains safe and fast.
    """
    import subprocess

    venv_dir = PROJECT_ROOT / ".venv"
    venv_python = venv_dir / "bin" / "python"
    info: Dict[str, Any] = {
        "venv_path": str(venv_dir),
        "venv_present_before": venv_python.exists(),
        "created_venv": False,
        "installed_requirements": False,
    }
    if create_venv and not venv_python.exists():
        print("[setup] creating .venv ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        info["created_venv"] = True
        install_deps = True
    if install_deps and venv_python.exists():
        print("[setup] installing requirements.txt into .venv ...", flush=True)
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "-r", str(PROJECT_ROOT / "requirements.txt")],
            check=True,
        )
        info["installed_requirements"] = True
    info["venv_present_after"] = venv_python.exists()
    return info


def setup(
    force: bool = False,
    skip_download: bool = False,
    skip_synthetic: bool = False,
    verify_only: bool = False,
    create_venv: bool = True,
    install_deps: bool = False,
) -> Dict[str, Any]:
    started = time.time()
    created = create_directories()
    out: Dict[str, Any] = {
        "schema": "ultron-setup-summary-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "created_directories": created,
        "verify_only": bool(verify_only),
        "environment": None,
    }
    if not verify_only:
        out["environment"] = ensure_environment(create_venv=create_venv, install_deps=install_deps)
        from benchmarks.parameter_match import run_parameter_matching
        from data.download import download_all
        from data.preprocess import prepare_all
        from data.synthetic import generate_all_synthetic
        from ultron.utils import atomic_write_json

        out["download"] = None
        if not skip_download:
            print("[setup] downloading natural-language datasets...", flush=True)
            manifest = download_all(force=force)
            out["download"] = {k: v.get("status", "recorded") for k, v in (manifest.get("entries") or {}).items()}
        out["synthetic"] = None
        if not skip_synthetic:
            print("[setup] generating synthetic datasets...", flush=True)
            syn = generate_all_synthetic(force=force)
            out["synthetic"] = {k: v.get("counts") for k, v in (syn.get("entries") or {}).items()}
        print("[setup] preparing splits, tokenizers, validation reports and manifest...", flush=True)
        prep = prepare_all(force=force)
        out["tokenizers"] = {
            k: v.get("vocab_size")
            for k, v in (prep.get("tokenizers") or {}).items()
            if isinstance(v, dict)
        }
        print("[setup] resolving parameter-matched configurations...", flush=True)
        matching = run_parameter_matching(write=True)
        out["default_ultron_param_count"] = matching.get("default_ultron_param_count")
        out["parameter_matching_entries"] = list((matching.get("entries") or {}).keys())
        out["setup_seconds"] = round(time.time() - started, 2)
        atomic_write_json("results/setup_summary.json", out)
    out["verification"] = verify_project()
    print(json.dumps(out.get("verification"), indent=2))
    if not out["verification"]["all_required_paths_present"] or not out["verification"]["parameter_target_ok"]:
        missing = [k for k, v in out["verification"]["required_paths"].items() if not v]
        print(f"[setup] verification failed; missing={missing}", file=sys.stderr)
        return out
    print(f"[setup] complete in {out.get('setup_seconds', 0)}s; default ULTRON-CDFN = "
          f"{out['verification']['default_ultron_trainable_parameters']} trainable parameters")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="setup_project.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--force", action="store_true", help="Force redownload/regeneration and rebuild tokenizers")
    p.add_argument("--skip-download", action="store_true", help="Keep existing raw natural-language files")
    p.add_argument("--skip-synthetic", action="store_true", help="Keep existing synthetic files")
    p.add_argument("--verify-only", action="store_true", help="Only check required paths and default parameter count")
    p.add_argument("--no-venv", action="store_true", help="Do not create .venv if it is missing")
    p.add_argument("--install-deps", action="store_true", help="Run pip install -r requirements.txt into .venv even if it exists")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.verify_only and not args.no_venv:
        venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
        if not venv_python.exists():
            # Bootstrap .venv, install requirements, then re-exec this script inside it.
            import subprocess

            ensure_environment(create_venv=True, install_deps=bool(args.install_deps))
            forwarded = list(argv) if argv is not None else list(sys.argv[1:])
            return int(subprocess.run([str(venv_python), str(Path(__file__).resolve()), *forwarded]).returncode)
    out = setup(
        force=args.force,
        skip_download=args.skip_download,
        skip_synthetic=args.skip_synthetic,
        verify_only=args.verify_only,
        create_venv=not args.no_venv,
        install_deps=bool(args.install_deps),
    )
    ok = out["verification"]["all_required_paths_present"] and out["verification"]["parameter_target_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
