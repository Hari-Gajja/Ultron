"""Preprocessing, deterministic splitting, tokenizer construction and reports."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ultron.tokenizer import CharTokenizer
from ultron.utils import atomic_write_json, atomic_write_text, load_json, load_yaml, project_path, sha256_file

SPLITS = ("train", "validation", "test")
ALL_DATASETS = ("names", "shakespeare", "tinystories", "arithmetic", "sequences", "logic", "patterns")
NATURAL_DATASETS = ("names", "shakespeare", "tinystories")


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    atomic_write_text(path, content)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prepare_shakespeare(seed: int = 42, ratios: Tuple[float, float, float] = (0.90, 0.05, 0.05)) -> Dict[str, Any]:
    raw_path = project_path("datasets/raw/tiny_shakespeare.txt")
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw Tiny Shakespeare: {raw_path}; run `python main.py download`")
    text = raw_path.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    n = len(text)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    splits = {
        "train": text[:n_train],
        "validation": text[n_train : n_train + n_val],
        "test": text[n_train + n_val :],
    }
    out_dir = project_path("datasets/splits")
    files = {}
    for name, part in splits.items():
        p = out_dir / f"shakespeare_{name}.txt"
        atomic_write_text(p, part)
        files[name] = str(p)
    meta = {
        "dataset": "shakespeare",
        "normalization": "CRLF/CR normalized to LF; original case, spaces, newlines and punctuation preserved",
        "split_strategy": "deterministic contiguous character slices (no window crosses split boundaries)",
        "ratios": {"train": ratios[0], "validation": ratios[1], "test": ratios[2]},
        "characters": {k: len(v) for k, v in splits.items()},
        "source_sha256": sha256_file(raw_path),
        "seed": seed,
        "files": files,
        "boundaries": {"train_end": n_train, "validation_end": n_train + n_val, "test_end": n},
    }
    atomic_write_json(out_dir / "shakespeare_split_metadata.json", meta)
    return meta


def prepare_names(seed: int = 42, ratios: Tuple[float, float, float] = (0.80, 0.10, 0.10)) -> Dict[str, Any]:
    raw_path = project_path("datasets/raw/names.txt")
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw Names: {raw_path}; run `python main.py download`")
    raw_lines = raw_path.read_text(encoding="utf-8").splitlines()
    cleaned: List[str] = []
    seen = set()
    duplicates = 0
    empty = 0
    for line in raw_lines:
        s = line.strip().lower()
        if not s:
            empty += 1
            continue
        if s in seen:
            duplicates += 1
            continue
        seen.add(s)
        cleaned.append(s)
    rng = random.Random(seed + 901)
    rng.shuffle(cleaned)
    n = len(cleaned)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    parts = {
        "train": cleaned[:n_train],
        "validation": cleaned[n_train : n_train + n_val],
        "test": cleaned[n_train + n_val :],
    }
    out_dir = project_path("datasets/splits")
    files = {}
    for name, names in parts.items():
        p = out_dir / f"names_{name}.jsonl"
        _write_jsonl(p, ({"text": nm} for nm in names))
        files[name] = str(p)
    meta = {
        "dataset": "names",
        "normalization": "lowercase, strip whitespace, drop empty and exact duplicates before splitting",
        "split_strategy": "deterministic seeded shuffle of unique names, then 80/10/10 split",
        "counts": {k: len(v) for k, v in parts.items()},
        "raw_lines": len(raw_lines),
        "duplicates_removed": duplicates,
        "empty_removed": empty,
        "source_sha256": sha256_file(raw_path),
        "seed": seed,
        "files": files,
    }
    atomic_write_json(out_dir / "names_split_metadata.json", meta)
    return meta


def prepare_tinystories(seed: int = 42) -> Dict[str, Any]:
    raw_dir = project_path("datasets/raw")
    out_dir = project_path("datasets/splits")
    files = {}
    counts = {}
    hashes: Dict[str, set] = {s: set() for s in SPLITS}
    char_counter: Counter = Counter()
    overlap = 0
    for split in SPLITS:
        src = raw_dir / f"tinystories_{split}.jsonl"
        if not src.exists():
            raise FileNotFoundError(f"Missing raw TinyStories split: {src}; run `python main.py download`")
        rows = _read_jsonl(src)
        cleaned: List[Dict[str, str]] = []
        local_seen = set()
        for row in rows:
            text = unicodedata.normalize("NFKC", str(row.get("text", ""))).strip()
            if not text:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in local_seen:
                continue
            if h in hashes["train"] and split != "train":
                overlap += 1
                continue
            local_seen.add(h)
            cleaned.append({"text": text})
            char_counter.update(text)
        hashes[split] = local_seen
        p = out_dir / f"tinystories_{split}.jsonl"
        _write_jsonl(p, cleaned)
        files[split] = str(p)
        counts[split] = len(cleaned)
    meta = {
        "dataset": "tinystories",
        "normalization": "Unicode NFKC, strip surrounding whitespace, drop empty/exact duplicate stories; sentence boundaries preserved",
        "split_strategy": "official streaming splits; train=first 10k unique, validation=next 1k unique, test=next 1k unique from official validation split; cross-split overlap removed",
        "counts": counts,
        "train_val_test_hash_overlap_removed": overlap,
        "unique_characters": len(char_counter),
        "seed": seed,
        "files": files,
    }
    atomic_write_json(out_dir / "tinystories_split_metadata.json", meta)
    return meta


def prepare_natural_language_splits(force: bool = False) -> Dict[str, Any]:
    out = {}
    for name, fn in [
        ("shakespeare", lambda: prepare_shakespeare(int(load_yaml("configs/datasets.yaml").get("seed", 42)))),
        ("names", lambda: prepare_names(int(load_yaml("configs/datasets.yaml").get("seed", 42)))),
        ("tinystories", lambda: prepare_tinystories(int(load_yaml("configs/datasets.yaml").get("seed", 42)))),
    ]:
        marker = project_path("datasets/splits", f"{name}_split_metadata.json")
        if marker.exists() and not force:
            out[name] = load_json(marker)
            out[name]["reused"] = True
            continue
        try:
            meta = fn()
            meta["reused"] = False
            out[name] = meta
        except Exception as exc:
            out[name] = {"dataset": name, "error": f"{type(exc).__name__}: {exc}", "status": "unavailable"}
    atomic_write_json("datasets/manifests/natural_splits_metadata.json", out)
    return out


# ---------------------------------------------------------------------------
# Training-text and tokenizer construction
# ---------------------------------------------------------------------------
def dataset_split_path(dataset: str, split: str) -> Path:
    if dataset == "shakespeare":
        return project_path("datasets/splits", f"shakespeare_{split}.txt")
    if dataset in ("names", "tinystories"):
        return project_path("datasets/splits", f"{dataset}_{split}.jsonl")
    if dataset in ("arithmetic", "sequences", "logic", "patterns"):
        return project_path("datasets/synthetic", f"{dataset}_{split}.jsonl")
    raise KeyError(f"Unknown dataset: {dataset}")


def load_split_texts(dataset: str, split: str) -> List[str]:
    """Return a list of text documents/records for a split.

    For shakespeare the contiguous split text is returned as one document.
    For names/tinystories/synthetic the JSONL rows are returned as strings
    combining input and target so tokenizer vocabulary covers every symbol.
    """
    p = dataset_split_path(dataset, split)
    if not p.exists():
        raise FileNotFoundError(f"Missing prepared split: {p}")
    if dataset == "shakespeare":
        return [p.read_text(encoding="utf-8")]
    texts: List[str] = []
    for row in _read_jsonl(p):
        if dataset in ("names", "tinystories"):
            texts.append(str(row["text"]))
        else:
            texts.append(str(row["input"]) + str(row["target"]))
    return texts


def _training_text_iter(dataset: str) -> Iterable[str]:
    p = dataset_split_path(dataset, "train")
    if dataset == "shakespeare":
        # Stream lines to avoid duplicate memory; vocabulary chars only.
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                yield line
    else:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if dataset in ("names", "tinystories"):
                    yield str(row["text"])
                else:
                    yield str(row["input"]) + str(row["target"])


def tokenizer_path(dataset: str) -> Path:
    return project_path("datasets/processed/tokenizers", f"{dataset}.json")


def build_tokenizer_for_dataset(dataset: str, force: bool = False) -> Tuple[CharTokenizer, Dict[str, Any]]:
    """Build (from training split only) and save a deterministic tokenizer."""
    cfg = load_yaml("configs/datasets.yaml")
    tok_cfg = cfg.get("tokenizer", {})
    target_vocab = int(tok_cfg.get("target_vocab_size", 64))
    path = tokenizer_path(dataset)
    if path.exists() and not force:
        tok = CharTokenizer.load(path)
        return tok, tok.metadata
    norm_notes = tok_cfg.get("normalization_notes", {})
    # For shakespeare, reading raw train text with newlines preserved; for JSONL,
    # iterating row texts loses newline separators between rows, but synthetic /
    # names / stories text characters are within rows; newline is added
    # explicitly for names/tinystories packed stream (EOS instead) and not used.
    tok = CharTokenizer.build_from_texts(
        _training_text_iter(dataset),
        max_vocab_size=target_vocab,
        expand_if_needed=bool(tok_cfg.get("expand_if_needed", True)),
        metadata={
            "dataset": dataset,
            "built_from": "training split only",
            "normalization": norm_notes.get(dataset, "task-specific canonical preprocessing in data/preprocess.py"),
            "special_tokens": tok_cfg.get("special_tokens", ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]),
        },
    )
    # Measure unknown-token rates on all prepared splits without leaking val/test chars into vocab.
    rates: Dict[str, Any] = {}
    for split in SPLITS:
        total = unknown = 0
        try:
            for text in load_split_texts(dataset, split):
                total += len(text)
                unknown += sum(1 for ch in text if ch not in tok.char_to_id)
        except Exception as exc:
            rates[split] = {"error": str(exc)}
            continue
        rates[split] = {
            "characters": total,
            "unknown_characters": unknown,
            "unknown_rate": (unknown / total) if total else 0.0,
        }
    tok.metadata["split_unknown_rates"] = rates
    tok.metadata["vocab_size"] = tok.vocab_size
    tok.metadata["expanded_beyond_target"] = bool(tok.vocab_size > target_vocab)
    tok.save(path)
    return tok, tok.metadata


def build_all_tokenizers(force: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ds in ALL_DATASETS:
        try:
            tok, meta = build_tokenizer_for_dataset(ds, force=force)
            out[ds] = {
                "vocab_size": tok.vocab_size,
                "native_unique_chars": meta.get("native_unique_chars"),
                "expanded_beyond_budget": meta.get("expanded_beyond_budget"),
                "coverage_of_training_characters": meta.get("coverage_of_training_characters"),
                "path": str(tokenizer_path(ds)),
                "unknown_rates": meta.get("split_unknown_rates", {}),
            }
        except Exception as exc:
            out[ds] = {"error": f"{type(exc).__name__}: {exc}", "status": "unavailable"}
    atomic_write_json("datasets/manifests/tokenizer_manifest.json", out)
    return out


def get_tokenizer(dataset: str) -> CharTokenizer:
    path = tokenizer_path(dataset)
    if not path.exists():
        build_tokenizer_for_dataset(dataset)
    return CharTokenizer.load(path)


def prepare_all(force: bool = False) -> Dict[str, Any]:
    """Prepare splits, tokenizers, dataset validation reports and merged manifest."""
    from .validation import build_dataset_reports, merge_dataset_manifest

    splits_meta = prepare_natural_language_splits(force=force)
    tokenizers = build_all_tokenizers(force=force)
    reports = build_dataset_reports()
    manifest = merge_dataset_manifest()
    return {
        "splits": {k: {kk: vv for kk, vv in v.items() if kk != "files"} if isinstance(v, dict) else v for k, v in splits_meta.items()},
        "tokenizers": tokenizers,
        "reports": reports,
        "manifest": manifest,
    }


if __name__ == "__main__":  # pragma: no cover
    r = prepare_all()
    print(json.dumps(r["tokenizers"], indent=2))
