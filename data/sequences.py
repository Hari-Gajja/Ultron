"""Synthetic sequence-memory tasks: copy, reverse, alternating extraction, position."""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ultron.utils import atomic_write_text

SEQ_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
SEQ_TASKS = ("copy", "reverse", "alternating", "position")


def apply_sequence_task(task: str, seq: str, position: int | None = None) -> str:
    """Explicit task semantics (no eval). Position is one-based."""
    if task == "copy":
        return seq
    if task == "reverse":
        return seq[::-1]
    if task == "alternating":
        # Extract characters at one-based odd positions: seq[0], seq[2], ...
        return seq[::2]
    if task == "position":
        if position is None or position < 1 or position > len(seq):
            raise ValueError("position must be a valid one-based index")
        return seq[position - 1]
    raise ValueError(f"Unknown sequence task: {task}")


def make_sequence_prompt(task: str, seq: str, position: int | None = None) -> str:
    if task == "position":
        return f"position:{seq}:{position}="
    return f"{task}:{seq}="


def verify_sequence_sample(sample: Dict[str, Any]) -> Tuple[bool, str]:
    inp = str(sample.get("input", ""))
    target = str(sample.get("target", ""))
    task = sample.get("task")
    if task == "position":
        m = re.fullmatch(r"position:([a-z0-9]+):(\d+)=", inp)
        if not m:
            return False, "malformed position prompt"
        seq = m.group(1)
        pos = int(m.group(2))
        if pos < 1 or pos > len(seq):
            return False, "position out of range"
        expected = apply_sequence_task("position", seq, pos)
    elif task in {"copy", "reverse", "alternating"}:
        m = re.fullmatch(rf"{task}:([a-z0-9]+)=", inp)
        if not m:
            return False, f"malformed {task} prompt"
        seq = m.group(1)
        expected = apply_sequence_task(task, seq)
    else:
        return False, f"unknown sequence task {task!r}"
    if target != expected:
        return False, f"target mismatch: expected {expected!r}, got {target!r}"
    seq_len = len(seq)
    if seq_len < 1:
        return False, "empty sequence"
    return True, "ok"


def parse_sequence_length(sample: Dict[str, Any]) -> int:
    inp = sample["input"]
    if sample.get("task") == "position":
        m = re.fullmatch(r"position:([a-z0-9]+):(\d+)=", inp)
        return len(m.group(1)) if m else 0
    m = re.fullmatch(r"(?:copy|reverse|alternating):([a-z0-9]+)=", inp)
    return len(m.group(1)) if m else 0


def _generate_pool(total: int, seed: int, ood: bool, context_length: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    if total % len(SEQ_TASKS) != 0:
        raise ValueError("total must be divisible by number of sequence tasks")
    per_task = total // len(SEQ_TASKS)
    lo_len, hi_len = (13, 24) if ood else (3, 12)
    records: List[Dict[str, Any]] = []
    seen = set()
    for task in SEQ_TASKS:
        made = 0
        attempts = 0
        while made < per_task and attempts < per_task * 200 + 10000:
            attempts += 1
            length = rng.randint(lo_len, hi_len)
            seq = "".join(rng.choice(SEQ_ALPHABET) for _ in range(length))
            pos = rng.randint(1, length) if task == "position" else None
            inp = make_sequence_prompt(task, seq, pos)
            target = apply_sequence_task(task, seq, pos)
            if inp in seen:
                continue
            if len(inp) + len(target) + 1 > context_length:  # +1 for <EOS>
                continue
            sample = {
                "input": inp,
                "target": target,
                "task": task,
                "sequence_length": length,
                "difficulty": "ood" if ood else ("easy" if length <= 6 else "medium"),
            }
            if task == "position":
                sample["position"] = pos
            ok, reason = verify_sequence_sample(sample)
            if not ok:
                raise RuntimeError(f"Generated invalid sequence sample: {reason}: {sample}")
            seen.add(inp)
            records.append(sample)
            made += 1
        if made < per_task:
            raise RuntimeError(f"Could only generate {made}/{per_task} samples for {task}")
    return records


def split_records(
    records: Sequence[Dict[str, Any]], seed: int, ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic unique-record split (records are already unique)."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    n_train = int(len(records) * ratios[0])
    n_val = int(len(records) * ratios[1])
    splits = {
        "train": [records[i] for i in order[:n_train]],
        "validation": [records[i] for i in order[n_train : n_train + n_val]],
        "test": [records[i] for i in order[n_train + n_val :]],
    }
    return splits


def write_jsonl(path: str | os.PathLike, records: Sequence[Dict[str, Any]]) -> int:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def generate_sequences(
    out_dir: str | os.PathLike,
    count: int = 20000,
    ood_count: int = 2000,
    seed: int = 42,
    context_length: int = 64,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = _generate_pool(count, seed + 303, ood=False, context_length=context_length)
    splits = split_records(records, seed + 17)
    counts = {name: write_jsonl(out / f"sequences_{name}.jsonl", recs) for name, recs in splits.items()}
    ood_records = _generate_pool(ood_count, seed + 404, ood=True, context_length=context_length)
    counts["ood"] = write_jsonl(out / "sequences_ood.jsonl", ood_records)
    return {
        "name": "sequences",
        "display_name": "Sequence Memory",
        "kind": "synthetic",
        "generator": "data/sequences.py",
        "seed": seed,
        "counts": counts,
        "requested": {"total": count, "ood": ood_count},
        "rule_distribution": dict(Counter(r["task"] for r in records)),
        "context_length_checked": context_length,
        "label_verification": "passed (all generated targets verified programmatically)",
        "split_strategy": "deterministic 80/10/10 over unique records",
    }


def verify_sequence_file(path: str | os.PathLike) -> Dict[str, Any]:
    total = valid = 0
    errors: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                sample = json.loads(line)
            except Exception as exc:
                errors.append(f"line {i+1}: invalid JSON ({exc})")
                continue
            ok, reason = verify_sequence_sample(sample)
            if ok:
                valid += 1
            elif len(errors) < 20:
                errors.append(f"line {i+1}: {reason}")
    return {"total": total, "valid": valid, "invalid": total - valid, "errors": errors}
