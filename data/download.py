"""Automated public dataset acquisition with validation, retries and manifests.

Downloads are bounded, streamed when large, checksummed with SHA-256, and never
bypass authentication or access restrictions.  A failure in one source is
recorded and does not abort independent experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import requests

from ultron.utils import (
    atomic_write_json,
    atomic_write_text,
    hardware_info,
    load_json,
    load_yaml,
    project_path,
    sha256_file,
)

USER_AGENT = "ULTRON-CDFN-research/0.1 (dataset acquisition; contact: local experiment)"
ERROR_MARKERS = (b"<!doctype html", b"<html", b"404: not found", b"access denied", b"error 404")


class DatasetDownloadError(RuntimeError):
    pass


def _looks_like_error_page(data: bytes) -> bool:
    head = data[:2048].lstrip().lower()
    return any(head.startswith(marker) for marker in ERROR_MARKERS)


def validate_shakespeare_bytes(data: bytes) -> Tuple[bool, str]:
    if len(data) < 500_000:
        return False, f"file too small ({len(data)} bytes; expected ~1.1M characters)"
    if _looks_like_error_page(data):
        return False, "response looks like an HTML error page"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, f"not valid UTF-8: {exc}"
    if "Romeo" not in text and "ROMEO" not in text and "the" not in text:
        return False, "does not contain expected Shakespeare text markers"
    alpha = sum(ch.isalpha() for ch in text[:20000])
    if alpha / max(1, min(20000, len(text))) < 0.35:
        return False, "alphabetic character ratio too low for genuine play text"
    if text.count("\n") < 1000:
        return False, "too few line breaks for Tiny Shakespeare"
    return True, "valid"


def validate_names_bytes(data: bytes) -> Tuple[bool, str]:
    if len(data) < 50_000:
        return False, f"file too small ({len(data)} bytes)"
    if _looks_like_error_page(data):
        return False, "response looks like an HTML error page"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, f"not valid UTF-8: {exc}"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 10_000:
        return False, f"only {len(lines)} non-empty lines (expected ~32,000 names)"
    alpha_lines = sum(1 for ln in lines[:5000] if re.fullmatch(r"[A-Za-z' -]+", ln))
    if alpha_lines / max(1, min(5000, len(lines))) < 0.95:
        return False, "many lines are not name-like"
    return True, "valid"


def _get_github_revision(owner: str, repo: str, path: str) -> Optional[str]:
    url = f"https://api.github.com/repos/{owner}/{repo}/commits"
    try:
        r = requests.get(url, params={"path": path, "per_page": 1}, timeout=15, headers={"User-Agent": USER_AGENT})
        if r.status_code == 200:
            arr = r.json()
            if isinstance(arr, list) and arr:
                return str(arr[0].get("sha"))
    except Exception:
        pass
    return None


def download_file(
    url: str,
    dest: str | os.PathLike,
    validator: Optional[Callable[[bytes], Tuple[bool, str]]] = None,
    max_retries: int = 4,
    timeout: int = 60,
    force: bool = False,
) -> Dict[str, Any]:
    """Download with retries/backoff, streaming to a .part file, validate, reuse."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    base_info: Dict[str, Any] = {"url": url, "path": str(dest)}
    if dest.exists() and not force:
        existing = dest.read_bytes()
        ok, reason = validator(existing) if validator else (True, "valid")
        if ok:
            return {
                **base_info,
                "status": "reused",
                "bytes": len(existing),
                "sha256": hashlib.sha256(existing).hexdigest(),
                "validation": reason,
            }
    last_error = "unknown error"
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as resp:
                if resp.status_code != 200:
                    raise DatasetDownloadError(f"HTTP {resp.status_code} for {url}")
                ctype = resp.headers.get("content-type", "").lower()
                if "text/html" in ctype:
                    raise DatasetDownloadError(f"unexpected HTML content-type {ctype!r}")
                declared = resp.headers.get("content-length")
                tmp = dest.with_suffix(dest.suffix + ".part")
                total = 0
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        if total == 0 and _looks_like_error_page(chunk):
                            raise DatasetDownloadError("server returned an HTML/text error page")
                        fh.write(chunk)
                        total += len(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                encoding = resp.headers.get("content-encoding", "").lower()
                if declared is not None and not encoding and int(declared) != total:
                    raise DatasetDownloadError(f"incomplete download: got {total} of {declared} bytes")
                data = tmp.read_bytes()
                ok, reason = validator(data) if validator else (True, "valid")
                if not ok:
                    tmp.unlink(missing_ok=True)
                    raise DatasetDownloadError(f"validation failed: {reason}")
                os.replace(tmp, dest)
                return {
                    **base_info,
                    "status": "downloaded",
                    "bytes": total,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "validation": reason,
                    "attempts": attempt,
                }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(16, 2 ** (attempt - 1)) + 0.25 * attempt)
    raise DatasetDownloadError(f"failed after {max_retries} attempts: {last_error}")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    atomic_write_text(path, content)


def _tinystories_revision_and_license(dataset_id: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"revision": None, "license": None}
    try:
        r = requests.get(
            f"https://huggingface.co/api/datasets/{dataset_id}",
            timeout=20,
            headers={"User-Agent": USER_AGENT},
        )
        if r.status_code == 200:
            j = r.json()
            out["revision"] = j.get("sha")
            card = j.get("cardData") or {}
            out["license"] = card.get("license") or j.get("license")
            tags = j.get("tags") or []
            for tag in tags:
                if isinstance(tag, str) and tag.startswith("license:"):
                    out["license"] = out["license"] or tag.split(":", 1)[1]
    except Exception:
        pass
    return out


def download_tinystories(
    raw_dir: str | os.PathLike,
    targets: Dict[str, int],
    max_rows_train: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Stream a bounded TinyStories subset from the official Hugging Face source."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": raw / "tinystories_train.jsonl",
        "validation": raw / "tinystories_validation.jsonl",
        "test": raw / "tinystories_test.jsonl",
    }
    wanted = {k: int(targets[k]) for k in ("train", "validation", "test")}
    entry: Dict[str, Any] = {
        "name": "tinystories",
        "display_name": "TinyStories",
        "kind": "huggingface_stream",
        "dataset_id": "roneneldan/TinyStories",
        "source_url": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "split_targets": wanted,
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "license": "See Hugging Face dataset card for roneneldan/TinyStories",
    }
    meta = _tinystories_revision_and_license("roneneldan/TinyStories")
    if meta.get("revision"):
        entry["revision"] = meta["revision"]
    if meta.get("license"):
        entry["license"] = meta["license"]

    if not force and all(p.exists() for p in paths.values()):
        counts = {}
        valid = True
        try:
            for k, p in paths.items():
                n = sum(1 for line in open(p, "r", encoding="utf-8") if line.strip())
                counts[k] = n
                valid = valid and n >= wanted[k]
        except Exception:
            valid = False
        if valid:
            entry.update(
                {
                    "status": "reused",
                    "paths": {k: str(p) for k, p in paths.items()},
                    "counts": counts,
                    "bytes": {k: p.stat().st_size for k, p in paths.items()},
                    "sha256": {k: sha256_file(p) for k, p in paths.items()},
                }
            )
            return entry

    try:
        from datasets import load_dataset

        def normalize(text: Any) -> str:
            return unicodedata.normalize("NFKC", str(text or "")).strip()

        train_rows: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        train_limit = wanted["train"]
        row_limit = max_rows_train or wanted["train"] * 3
        ds_train = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        scanned = 0
        for ex in ds_train:
            scanned += 1
            text = normalize(ex.get("text", ""))
            if not text:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            train_rows.append({"text": text})
            if len(train_rows) >= train_limit or scanned >= row_limit:
                break
        if len(train_rows) < train_limit:
            raise DatasetDownloadError(
                f"TinyStories train stream yielded only {len(train_rows)}/{train_limit} unique stories in {scanned} rows"
            )

        val_pool: List[Dict[str, Any]] = []
        scanned_val = 0
        ds_val = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        for ex in ds_val:
            scanned_val += 1
            text = normalize(ex.get("text", ""))
            if not text:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            val_pool.append({"text": text})
            if len(val_pool) >= wanted["validation"] + wanted["test"] or scanned_val >= (wanted["validation"] + wanted["test"]) * 3:
                break
        needed = wanted["validation"] + wanted["test"]
        if len(val_pool) < needed:
            raise DatasetDownloadError(
                f"TinyStories validation stream yielded only {len(val_pool)}/{needed} unique stories"
            )
        val_rows = val_pool[: wanted["validation"]]
        test_rows = val_pool[wanted["validation"] : wanted["validation"] + wanted["test"]]
        _write_jsonl(paths["train"], train_rows)
        _write_jsonl(paths["validation"], val_rows)
        _write_jsonl(paths["test"], test_rows)
        entry.update(
            {
                "status": "downloaded",
                "paths": {k: str(p) for k, p in paths.items()},
                "counts": {k: len(v) for k, v in (("train", train_rows), ("validation", val_rows), ("test", test_rows))},
                "bytes": {k: p.stat().st_size for k, p in paths.items()},
                "sha256": {k: sha256_file(p) for k, p in paths.items()},
                "rows_scanned": {"train": scanned, "validation": scanned_val},
                "selection": "first unique NFKC-normalized non-empty stories from official streaming splits; validation split shared deterministically for validation and test",
            }
        )
        return entry
    except Exception as exc:
        entry.update({"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"})
        return entry


def _github_entry(name: str, display_name: str, url: str, rel_path: str, validator, license_text: str, revision: Optional[str], purpose: str, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "name": name,
        "display_name": display_name,
        "kind": "public_text",
        "source_url": url,
        "local_path": str(project_path(rel_path)),
        "license": license_text,
        "revision": revision,
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": purpose,
    }
    if result:
        entry.update(
            {
                "status": result["status"],
                "bytes": result["bytes"],
                "sha256": result["sha256"],
                "validation": result.get("validation"),
            }
        )
    else:
        entry.update({"status": "unavailable", "error": error})
    return entry


def download_all(force: bool = False) -> Dict[str, Any]:
    """Download Tiny Shakespeare, Names and bounded TinyStories; write manifest."""
    cfg = load_yaml("configs/datasets.yaml")
    manifest: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema": "ultron-download-manifest-v1",
        "entries": {},
    }
    for key, display, owner_repo, path_in_repo, rel_raw, validator, license_text, purpose in [
        (
            "shakespeare",
            "Tiny Shakespeare",
            ("karpathy", "char-rnn"),
            "data/tinyshakespeare/input.txt",
            "datasets/raw/tiny_shakespeare.txt",
            validate_shakespeare_bytes,
            "Public domain Shakespeare text; source repository karpathy/char-rnn",
            "Character-level language modeling, next-character prediction, perplexity and architecture validation.",
        ),
        (
            "names",
            "Names",
            ("karpathy", "makemore"),
            "names.txt",
            "datasets/raw/names.txt",
            validate_names_bytes,
            "Public repository karpathy/makemore (see repository for license)",
            "Basic character pattern learning, early validation, fast CPU experiments.",
        ),
    ]:
        url = cfg["datasets"][key]["url"]
        rev = _get_github_revision(owner_repo[0], owner_repo[1], path_in_repo)
        try:
            res = download_file(url, project_path(rel_raw), validator=validator, force=force)
            manifest["entries"][key] = _github_entry(
                key, display, url, rel_raw, validator, license_text, rev, purpose, result=res
            )
        except Exception as exc:
            manifest["entries"][key] = _github_entry(
                key, display, url, rel_raw, validator, license_text, rev, purpose, error=f"{type(exc).__name__}: {exc}"
            )
    ts_cfg = cfg["datasets"]["tinystories"]
    manifest["entries"]["tinystories"] = download_tinystories(
        ts_cfg["raw_dir"], ts_cfg["target_counts"], force=force
    )
    atomic_write_json("datasets/manifests/download_manifest.json", manifest)
    return manifest


if __name__ == "__main__":  # pragma: no cover
    m = download_all()
    print(json.dumps({k: v.get("status") for k, v in m["entries"].items()}, indent=2))
