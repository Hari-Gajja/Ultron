"""Generate all four synthetic datasets and record their manifest."""
from __future__ import annotations

import time
from typing import Any, Dict

from ultron.utils import atomic_write_json, load_yaml

from .arithmetic import generate_arithmetic
from .logic import generate_logic
from .patterns import generate_patterns
from .sequences import generate_sequences


def generate_all_synthetic(force: bool = False) -> Dict[str, Any]:
    cfg = load_yaml("configs/datasets.yaml")
    out_dir = "datasets/synthetic"
    existing_path = "datasets/manifests/synthetic_manifest.json"
    from ultron.utils import load_json

    existing = load_json(existing_path, default={}) or {}
    entries: Dict[str, Any] = dict(existing.get("entries", {}))
    jobs = [
        ("arithmetic", generate_arithmetic),
        ("sequences", generate_sequences),
        ("logic", generate_logic),
        ("patterns", generate_patterns),
    ]
    for name, fn in jobs:
        dcfg = cfg["datasets"][name]
        expected_paths = [
            f"{out_dir}/{name}_{split}.jsonl" for split in ("train", "validation", "test", "ood")
        ]
        if not force and name in entries and all(__import__("os").path.exists(p) for p in expected_paths):
            # Reuse files and manifest if present.
            entries[name]["reused"] = True
            continue
        started = time.time()
        info = fn(
            out_dir,
            count=int(dcfg["count"]),
            ood_count=int(dcfg["ood_count"]),
            seed=int(cfg.get("seed", 42)),
            context_length=64,
        )
        info["generation_seconds"] = round(time.time() - started, 3)
        info["files"] = {k: f"{out_dir}/{name}_{k}.jsonl" for k in ("train", "validation", "test", "ood")}
        info["reused"] = False
        entries[name] = info
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema": "ultron-synthetic-manifest-v1",
        "entries": entries,
    }
    atomic_write_json(existing_path, manifest)
    return manifest


if __name__ == "__main__":  # pragma: no cover
    m = generate_all_synthetic()
    print({k: v["counts"] for k, v in m["entries"].items()})
