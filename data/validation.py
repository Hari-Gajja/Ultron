"""Dataset integrity validation, leakage checks and dataset reports."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ultron.tokenizer import CharTokenizer
from ultron.utils import atomic_write_json, atomic_write_text, load_json, load_yaml, project_path, sha256_file

from .arithmetic import verify_arithmetic_file, verify_arithmetic_sample
from .logic import verify_logic_file
from .patterns import verify_pattern_file
from .sequences import parse_sequence_length, verify_sequence_file

CONTEXT_LENGTH = 64
SPLITS = ("train", "validation", "test")
SYNTHETIC = ("arithmetic", "sequences", "logic", "patterns")
ALL_DATASETS = ("names", "shakespeare", "tinystories", "arithmetic", "sequences", "logic", "patterns")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _split_paths(dataset: str) -> Dict[str, Path]:
    if dataset == "shakespeare":
        return {s: project_path("datasets/splits", f"shakespeare_{s}.txt") for s in SPLITS}
    if dataset in ("names", "tinystories"):
        return {s: project_path("datasets/splits", f"{dataset}_{s}.jsonl") for s in SPLITS}
    return {s: project_path("datasets/synthetic", f"{dataset}_{s}.jsonl") for s in SPLITS}


def _canonical_group(dataset: str, rec: Dict[str, Any]) -> Optional[str]:
    if dataset != "arithmetic":
        return None
    m = re.fullmatch(r"(\d+)([+\-*/])(\d+)=", str(rec.get("input", "")))
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    task = {"+": "addition", "-": "subtraction", "*": "multiplication", "/": "division"}[op]
    if task in ("addition", "multiplication"):
        lo, hi = sorted((a, b))
        return f"{task}:{lo}:{hi}"
    return f"{task}:{a}:{b}"


def _tokenizer_unknown_rate(tok: CharTokenizer, texts: Iterable[str]) -> Dict[str, Any]:
    total = unknown = 0
    for text in texts:
        total += len(text)
        unknown += sum(1 for ch in text if ch not in tok.char_to_id)
    return {"characters": total, "unknown_characters": unknown, "unknown_rate": unknown / total if total else 0.0}


def validate_natural_dataset(dataset: str, tok: Optional[CharTokenizer] = None) -> Dict[str, Any]:
    paths = _split_paths(dataset)
    stats: Dict[str, Any] = {"dataset": dataset, "kind": "natural_language", "splits": {}, "checks": {}}
    hashes_by_split: Dict[str, Set[str]] = {}
    texts_by_split: Dict[str, List[str]] = {}
    ok = True
    for split in SPLITS:
        p = paths[split]
        if not p.exists():
            stats["splits"][split] = {"path": str(p), "exists": False}
            ok = False
            continue
        if dataset == "shakespeare":
            text = p.read_text(encoding="utf-8")
            texts = [text]
            hset = {hashlib.sha256(text.encode("utf-8")).hexdigest()} if text else set()
            n_samples = 1
            chars = len(text)
            empty = 0 if text else 1
        else:
            rows = _read_jsonl(p)
            texts = [str(r.get("text", "")) for r in rows]
            empty = sum(1 for t in texts if not t.strip())
            hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts if t.strip()]
            hset = set(hashes)
            n_samples = len(rows)
            chars = sum(len(t) for t in texts)
        hashes_by_split[split] = hset
        texts_by_split[split] = texts
        counter = Counter("".join(texts) if dataset == "shakespeare" else "".join(texts))
        unknown = _tokenizer_unknown_rate(tok, texts) if tok else None
        stats["splits"][split] = {
            "path": str(p),
            "exists": True,
            "samples": n_samples,
            "characters": chars,
            "unique_texts": len(hset) if dataset != "shakespeare" else 1,
            "duplicate_texts": (len([t for t in texts if t.strip()]) - len(hset)) if dataset != "shakespeare" else 0,
            "empty_samples": empty,
            "file_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "unique_characters": len(counter),
            "top_characters": [{"char": ch, "count": int(c)} for ch, c in counter.most_common(20)],
            "unknown_token_rate": unknown,
        }
    leakage = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = len(hashes_by_split.get(a, set()) & hashes_by_split.get(b, set()))
        leakage[f"{a}_{b}"] = overlap
    total_samples = sum(stats["splits"].get(s, {}).get("samples", 0) for s in SPLITS)
    split_counts = {s: stats["splits"].get(s, {}).get("samples", 0) for s in SPLITS}
    stats["checks"] = {
        "all_splits_exist": ok,
        "empty_samples": sum(stats["splits"].get(s, {}).get("empty_samples", 0) for s in SPLITS),
        "exact_duplicate_texts_in_splits": sum(stats["splits"].get(s, {}).get("duplicate_texts", 0) for s in SPLITS),
        "cross_split_text_overlap": leakage,
        "no_train_test_leakage": all(v == 0 for v in leakage.values()),
        "sequence_length_rule": "context windows are constructed within each split and never cross split boundaries",
        "total_samples": total_samples,
        "split_counts": split_counts,
        "split_ratios": {s: (split_counts[s] / total_samples if total_samples else 0.0) for s in SPLITS},
    }
    if dataset == "names":
        stats["checks"]["max_name_length"] = max((len(t) for t in texts_by_split.get("train", [])), default=0)
        stats["checks"]["names_fit_context"] = bool(stats["checks"]["max_name_length"] + 3 <= CONTEXT_LENGTH)
    if dataset == "tinystories":
        # Long stories are packed with EOS separators into a token stream, so
        # individual stories may exceed context_length without truncation.
        lens = [len(t) for t in texts_by_split.get("train", [])]
        stats["checks"]["story_length_stats"] = {
            "min": min(lens) if lens else 0,
            "max": max(lens) if lens else 0,
            "mean": (sum(lens) / len(lens)) if lens else 0.0,
            "packing": "stories separated by <EOS> and sampled as contiguous T+1 windows",
        }
    return stats


def validate_synthetic_dataset(dataset: str, tok: Optional[CharTokenizer] = None, context_length: int = CONTEXT_LENGTH) -> Dict[str, Any]:
    out_dir = project_path("datasets/synthetic")
    files = {s: out_dir / f"{dataset}_{s}.jsonl" for s in ("train", "validation", "test", "ood")}
    verifier_fn = {
        "arithmetic": verify_arithmetic_file,
        "sequences": verify_sequence_file,
        "logic": verify_logic_file,
        "patterns": verify_pattern_file,
    }[dataset]
    stats: Dict[str, Any] = {"dataset": dataset, "kind": "synthetic", "splits": {}, "checks": {}}
    inputs_by_split: Dict[str, Set[str]] = {}
    groups_by_split: Dict[str, Set[str]] = {}
    char_counter: Counter = Counter()
    ok = True
    for split in ("train", "validation", "test", "ood"):
        p = files[split]
        if not p.exists():
            stats["splits"][split] = {"path": str(p), "exists": False}
            ok = False
            continue
        verify = verifier_fn(p)
        rows = _read_jsonl(p)
        inputs = [str(r.get("input", "")) for r in rows]
        targets = [str(r.get("target", "")) for r in rows]
        input_set = set(inputs)
        inputs_by_split[split] = input_set
        groups = {_canonical_group(dataset, r) for r in rows if _canonical_group(dataset, r) is not None}
        groups_by_split[split] = groups
        too_long = sum(1 for r in rows if len(str(r.get("input", ""))) + len(str(r.get("target", ""))) + 1 > context_length)
        empty = sum(1 for r in rows if not str(r.get("input", "")).strip() or not str(r.get("target", "")).strip())
        duplicates = len(inputs) - len(input_set)
        counter = Counter("".join(inp + tgt for inp, tgt in zip(inputs, targets)))
        if split == "train":
            char_counter = counter
        task_dist = Counter(str(r.get("task", "unknown")) for r in rows)
        split_stat: Dict[str, Any] = {
            "path": str(p),
            "exists": True,
            "samples": len(rows),
            "file_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "verification": verify,
            "duplicate_inputs": duplicates,
            "empty_samples": empty,
            "over_context_length": too_long,
            "task_distribution": dict(task_dist),
            "unique_characters": len(counter),
            "top_characters": [{"char": ch, "count": int(c)} for ch, c in counter.most_common(20)],
            "unknown_token_rate": _tokenizer_unknown_rate(tok, (r["input"] + r["target"] for r in rows)) if tok else None,
        }
        if dataset == "sequences":
            lens = [parse_sequence_length(r) for r in rows]
            split_stat["sequence_length"] = {
                "min": min(lens) if lens else 0,
                "max": max(lens) if lens else 0,
                "mean": (sum(lens) / len(lens)) if lens else 0.0,
            }
        if dataset == "logic":
            ops = [int(r.get("operations", 0)) for r in rows]
            split_stat["operations"] = {
                "min": min(ops) if ops else 0,
                "max": max(ops) if ops else 0,
                "mean": (sum(ops) / len(ops)) if ops else 0.0,
            }
        if dataset == "arithmetic":
            split_stat["difficulty_distribution"] = dict(Counter(str(r.get("difficulty", "unknown")) for r in rows))
        stats["splits"][split] = split_stat
    overlap: Dict[str, int] = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"), ("train", "ood"), ("validation", "ood"), ("test", "ood")):
        overlap[f"{a}_{b}"] = len(inputs_by_split.get(a, set()) & inputs_by_split.get(b, set()))
    group_overlap: Dict[str, int] = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"), ("train", "ood"), ("test", "ood")):
        group_overlap[f"{a}_{b}"] = len(groups_by_split.get(a, set()) & groups_by_split.get(b, set()))
    total_samples = sum(stats["splits"].get(s, {}).get("samples", 0) for s in SPLITS)
    split_counts = {s: stats["splits"].get(s, {}).get("samples", 0) for s in SPLITS}
    checks = {
        "all_splits_exist": ok,
        "label_verification_all_valid": all(stats["splits"].get(s, {}).get("verification", {}).get("invalid", 1) == 0 for s in ("train", "validation", "test", "ood") if stats["splits"].get(s, {}).get("exists")),
        "empty_samples": sum(stats["splits"].get(s, {}).get("empty_samples", 0) for s in stats["splits"]),
        "duplicate_inputs": sum(stats["splits"].get(s, {}).get("duplicate_inputs", 0) for s in stats["splits"]),
        "over_context_length": sum(stats["splits"].get(s, {}).get("over_context_length", 0) for s in stats["splits"]),
        "cross_split_input_overlap": overlap,
        "cross_split_commutative_group_overlap": group_overlap,
        "no_train_test_leakage": overlap.get("train_test", 1) == 0 and overlap.get("train_validation", 1) == 0,
        "no_ood_leakage": all(v == 0 for k, v in overlap.items() if "ood" in k) and all(v == 0 for k, v in group_overlap.items() if "ood" in k),
        "context_length_limit": context_length,
        "ood": {
            "samples": stats["splits"].get("ood", {}).get("samples", 0),
            "purpose": "held-out out-of-distribution split never used for training, validation or hyperparameter selection",
        },
        "total_train_val_test_samples": total_samples,
        "split_counts": split_counts,
        "split_ratios": {s: (split_counts[s] / total_samples if total_samples else 0.0) for s in SPLITS},
        "task_distribution_train": stats["splits"].get("train", {}).get("task_distribution", {}),
    }
    stats["checks"] = checks
    stats["train_character_frequency"] = dict(char_counter)
    return stats


def validate_all_datasets() -> Dict[str, Any]:
    from .preprocess import get_tokenizer

    stats: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "datasets": {},
    }
    for ds in ALL_DATASETS:
        try:
            tok = get_tokenizer(ds)
        except Exception:
            tok = None
        try:
            if ds in ("names", "shakespeare", "tinystories"):
                s = validate_natural_dataset(ds, tok)
            else:
                s = validate_synthetic_dataset(ds, tok)
            # Tokenizer metadata is attached by the caller from manifest when available.
            stats["datasets"][ds] = s
        except Exception as exc:
            stats["datasets"][ds] = {"dataset": ds, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return stats


def _markdown_report(stats: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# ULTRON-CDFN Dataset Validation Report\n")
    lines.append(f"Generated: {stats['generated_at']}\n")
    lines.append("All counts and checks below are computed directly from the files on disk. No values are mocked.\n")
    for ds, s in stats["datasets"].items():
        lines.append(f"\n## {ds}\n")
        if s.get("status") == "error" or "splits" not in s:
            lines.append(f"- **Unavailable/error:** {s.get('error', 'unknown error')}\n")
            continue
        checks = s["checks"]
        lines.append(f"- Kind: {s['kind']}")
        lines.append(f"- Split counts: train={checks['split_counts'].get('train')} ({checks['split_ratios'].get('train', 0):.3f}), validation={checks['split_counts'].get('validation')} ({checks['split_ratios'].get('validation', 0):.3f}), test={checks['split_counts'].get('test')} ({checks['split_ratios'].get('test', 0):.3f})")
        if s["kind"] == "synthetic":
            lines.append(f"- OOD held-out samples: {checks['ood']['samples']}")
            lines.append(f"- Label verification all valid: {checks['label_verification_all_valid']}")
            lines.append(f"- Empty samples: {checks['empty_samples']}; duplicate inputs: {checks['duplicate_inputs']}; over context length: {checks['over_context_length']}")
            lines.append(f"- Train/validation/test input overlap: { {k: v for k, v in checks['cross_split_input_overlap'].items() if 'ood' not in k} }")
            lines.append(f"- Commutative/group overlap: {checks['cross_split_commutative_group_overlap']}")
            lines.append(f"- No OOD leakage: {checks['no_ood_leakage']}")
            lines.append(f"- Task distribution (train): {checks['task_distribution_train']}")
        else:
            lines.append(f"- Empty samples: {checks['empty_samples']}; duplicate texts within splits: {checks['exact_duplicate_texts_in_splits']}")
            lines.append(f"- Cross-split text overlap: {checks['cross_split_text_overlap']}")
            lines.append(f"- No train/test leakage: {checks['no_train_test_leakage']}")
            if "max_name_length" in checks:
                lines.append(f"- Max name length: {checks['max_name_length']} (fits context: {checks['names_fit_context']})")
        lines.append("\n| split | samples | characters/bytes | file bytes | unknown-token rate | file SHA-256 (first 16) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for split, sp in s["splits"].items():
            if not sp.get("exists"):
                lines.append(f"| {split} | missing | - | - | - | - |")
                continue
            ur = sp.get("unknown_token_rate")
            ur_s = f"{ur['unknown_rate']:.6f}" if isinstance(ur, dict) else "n/a"
            units = sp.get("characters", "-")
            lines.append(f"| {split} | {sp.get('samples')} | {units} | {sp.get('file_bytes')} | {ur_s} | `{str(sp.get('sha256',''))[:16]}` |")
        # Top characters
        train_sp = s["splits"].get("train", {})
        tops = train_sp.get("top_characters") or []
        if tops:
            lines.append("\nTop train characters: " + ", ".join(f"`{repr(x['char'])[1:-1]}`:{x['count']}" for x in tops[:12]))
        lines.append("")
    return "\n".join(lines)


def build_dataset_reports() -> Dict[str, Any]:
    from .preprocess import build_all_tokenizers, get_tokenizer

    stats = validate_all_datasets()
    # Attach tokenizer details.
    for ds, s in stats["datasets"].items():
        try:
            tok = get_tokenizer(ds)
            s["tokenizer"] = {
                "path": str(project_path("datasets/processed/tokenizers", f"{ds}.json")),
                "vocab_size": tok.vocab_size,
                "native_unique_chars": tok.metadata.get("native_unique_chars"),
                "retained_chars": tok.metadata.get("retained_chars"),
                "expanded_beyond_budget": tok.metadata.get("expanded_beyond_budget"),
                "max_vocab_size_requested": tok.metadata.get("max_vocab_size_requested"),
                "coverage_of_training_characters": tok.metadata.get("coverage_of_training_characters"),
                "split_unknown_rates": tok.metadata.get("split_unknown_rates"),
                "normalization": tok.metadata.get("normalization"),
                "characters": "".join(tok.chars),
            }
        except Exception as exc:
            s["tokenizer"] = {"error": str(exc)}
    atomic_write_json("reports/dataset_statistics.json", stats)
    atomic_write_text("reports/dataset_report.md", _markdown_report(stats))
    return stats


def merge_dataset_manifest() -> Dict[str, Any]:
    """Merge download, synthetic, split and tokenizer metadata into one manifest."""
    download = load_json("datasets/manifests/download_manifest.json", default={"entries": {}}) or {"entries": {}}
    synthetic = load_json("datasets/manifests/synthetic_manifest.json", default={"entries": {}}) or {"entries": {}}
    natural = load_json("datasets/manifests/natural_splits_metadata.json", default={}) or {}
    tokenizers = load_json("datasets/manifests/tokenizer_manifest.json", default={}) or {}
    entries: Dict[str, Any] = {}
    for key, val in (download.get("entries") or {}).items():
        e = dict(val)
        e["natural_split_metadata"] = natural.get(key)
        e["tokenizer"] = tokenizers.get(key)
        entries[key] = e
    for key, val in (synthetic.get("entries") or {}).items():
        e = dict(val)
        e["tokenizer"] = tokenizers.get(key)
        entries[key] = e
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema": "ultron-dataset-manifest-v1",
        "project": "ULTRON-CDFN Nano v0.1",
        "entries": entries,
    }
    canonical = json.dumps(manifest["entries"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest["manifest_content_sha256"] = hashlib.sha256(canonical).hexdigest()
    atomic_write_json("datasets/manifests/dataset_manifest.json", manifest)
    atomic_write_json("datasets/dataset_manifest.json", manifest)
    return manifest


def dataset_manifest_hash() -> str:
    manifest = load_json("datasets/manifests/dataset_manifest.json")
    if not manifest:
        return "missing"
    return str(manifest.get("manifest_content_sha256") or "unknown")


if __name__ == "__main__":  # pragma: no cover
    s = build_dataset_reports()
    print({k: v.get("checks", {}).get("split_counts") for k, v in s["datasets"].items()})
