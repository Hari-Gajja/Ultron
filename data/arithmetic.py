"""Synthetic arithmetic dataset generator and programmatic verifier.

Tasks: addition, subtraction, multiplication and exact integer division.
Every label is computed arithmetically (never guessed or hard-coded), every
sample is unique, and commutative operand groups are kept in the same split.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from ultron.utils import atomic_write_text

TASKS = ("addition", "subtraction", "multiplication", "division")
_ARITH_RE = re.compile(r"^(\d+)([+\-*/])(\d+)=$")


def _choose_operand(rng: random.Random, min_digits: int = 1, max_digits: int = 3) -> int:
    digits = rng.randint(min_digits, max_digits)
    lo = 1 if digits == 1 else 10 ** (digits - 1)
    hi = 10**digits - 1
    return rng.randint(lo, hi)


def _make_target(task: str, a: int, b: int) -> Tuple[str, str]:
    """Return (input_prompt, target_string) with an exact answer."""
    if task == "addition":
        return f"{a}+{b}=", str(a + b)
    if task == "subtraction":
        return f"{a}-{b}=", str(a - b)
    if task == "multiplication":
        return f"{a}*{b}=", str(a * b)
    if task == "division":
        if b == 0 or a % b != 0:
            raise ValueError("Division sample must be exact and non-zero divisor")
        return f"{a}/{b}=", str(a // b)
    raise ValueError(f"Unknown arithmetic task: {task}")


def verify_arithmetic_sample(sample: Dict[str, Any]) -> Tuple[bool, str]:
    """Independently verify an arithmetic sample from its serialized input."""
    inp = str(sample.get("input", ""))
    target = str(sample.get("target", ""))
    m = _ARITH_RE.match(inp)
    if not m:
        return False, "input does not match <int><op><int>="
    a = int(m.group(1))
    op = m.group(2)
    b = int(m.group(3))
    task = sample.get("task")
    expected_task = {"+": "addition", "-": "subtraction", "*": "multiplication", "/": "division"}[op]
    if task is not None and task != expected_task:
        return False, f"task mismatch: {task} vs {expected_task}"
    if not target or not re.fullmatch(r"-?\d+", target):
        return False, "target is not an integer string"
    y = int(target)
    if op == "+":
        ok = a + b == y
    elif op == "-":
        ok = a - b == y
    elif op == "*":
        ok = a * b == y
    elif op == "/":
        if b == 0:
            return False, "division by zero"
        if a % b != 0:
            return False, "inexact division"
        ok = a // b == y
    else:
        ok = False
    if not ok:
        return False, f"incorrect arithmetic label for {inp}"
    return True, "ok"


def _sample_task(rng: random.Random, task: str, ood: bool = False) -> Tuple[int, int]:
    if not ood:
        if task == "addition":
            return _choose_operand(rng, 1, 3), _choose_operand(rng, 1, 3)
        if task == "subtraction":
            a = _choose_operand(rng, 1, 3)
            b = _choose_operand(rng, 1, 3)
            if b > a:
                a, b = b, a
            return a, b
        if task == "multiplication":
            return _choose_operand(rng, 1, 3), _choose_operand(rng, 1, 3)
        if task == "division":
            b = rng.randint(2, 99)
            max_q = 999 // b
            q = rng.randint(1, max(1, max_q))
            a = b * q
            return a, b
    else:
        if task == "addition":
            return _choose_operand(rng, 4, 5), _choose_operand(rng, 4, 5)
        if task == "subtraction":
            a = _choose_operand(rng, 4, 5)
            b = _choose_operand(rng, 3, 5)
            if b > a:
                a, b = b, a
            return a, b
        if task == "multiplication":
            return _choose_operand(rng, 2, 4), _choose_operand(rng, 2, 3)
        if task == "division":
            b = rng.randint(11, 99)
            q = rng.randint(100, 999)
            a = b * q
            while a > 99999 or a < 1000:
                b = rng.randint(11, 99)
                q = rng.randint(100, 999)
                a = b * q
            return a, b
    raise ValueError(task)


def _group_key(task: str, a: int, b: int) -> str:
    if task in {"addition", "multiplication"}:
        lo, hi = sorted((a, b))
        return f"{task}:{lo}:{hi}"
    return f"{task}:{a}:{b}"


def _difficulty(inp: str) -> str:
    nums = re.findall(r"\d+", inp)
    max_digits = max(len(x) for x in nums) if nums else 0
    if max_digits <= 2:
        return "easy"
    if max_digits == 3:
        return "medium"
    return "hard"


def _generate_pool(
    total: int, seed: int, ood: bool, max_chars: int = 64
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    if total < len(TASKS):
        raise ValueError("total must be at least the number of arithmetic tasks")
    if ood:
        per_task = total // len(TASKS)
        task_targets = {t: per_task for t in TASKS}
        task_targets["addition"] += total - sum(task_targets.values())
    else:
        # Exact divisions with a 1-3 digit dividend and non-zero integer divisor
        # have only ~4,170 unique (dividend, divisor) pairs.  Division therefore
        # receives all ~4,000 available examples while the remaining budget is
        # distributed over addition, subtraction and multiplication.
        div_target = min(total // len(TASKS), 4000)
        remaining = total - div_target
        base = remaining // 3
        task_targets = {"division": div_target, "addition": base, "subtraction": base, "multiplication": base}
        task_targets["addition"] += remaining - 3 * base
    records: List[Dict[str, Any]] = []
    seen_inputs = set()
    for task in TASKS:
        per_task = task_targets[task]
        made = 0
        attempts = 0
        max_attempts = per_task * 200 + 10000
        while made < per_task and attempts < max_attempts:
            attempts += 1
            a, b = _sample_task(rng, task, ood=ood)
            try:
                inp, target = _make_target(task, a, b)
            except ValueError:
                continue
            if len(inp) + len(target) + 1 > max_chars:
                continue
            if inp in seen_inputs:
                continue
            sample = {
                "input": inp,
                "target": target,
                "task": task,
                "difficulty": _difficulty(inp),
                "_group": _group_key(task, a, b),
                "_ood": bool(ood),
            }
            ok, _ = verify_arithmetic_sample(sample)
            if not ok:
                raise RuntimeError(f"Generated invalid arithmetic sample: {sample}")
            seen_inputs.add(inp)
            records.append(sample)
            made += 1
        if made < per_task:
            raise RuntimeError(f"Could only generate {made}/{per_task} samples for {task}")
    return records


def split_records_grouped(
    records: Sequence[Dict[str, Any]],
    group_key: str,
    seed: int,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically split records without splitting any group across splits."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec.get(group_key, rec["input"]))].append(rec)
    keys = sorted(groups.keys())
    random.Random(seed).shuffle(keys)
    n = len(records)
    capacities = {
        "train": int(n * ratios[0]),
        "validation": int(n * ratios[1]),
        "test": int(n * ratios[2]),
    }
    # Assign large groups first deterministically to smooth fill.
    keys.sort(key=lambda k: (-len(groups[k]), hashlib.sha256(k.encode()).hexdigest()))
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    remaining = {k: capacities[k] for k in splits}
    for idx, key in enumerate(keys):
        grp = groups[key]
        gsize = len(grp)
        # Prefer a split that can still fit this group; otherwise use the split
        # with the largest remaining capacity.
        candidates = [s for s in ("train", "validation", "test") if remaining[s] >= gsize]
        if candidates:
            target_split = max(candidates, key=lambda s: remaining[s] / max(1, capacities[s]))
        else:
            target_split = max(remaining, key=lambda s: remaining[s])
        splits[target_split].extend(grp)
        remaining[target_split] -= gsize
    return splits


def strip_private(record: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in record.items() if not k.startswith("_")}


def write_jsonl(path: str | os.PathLike, records: Iterable[Dict[str, Any]]) -> int:
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    content = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(path, content)
    return len(lines)


def generate_arithmetic(
    out_dir: str | os.PathLike,
    count: int = 50000,
    ood_count: int = 2000,
    seed: int = 42,
    context_length: int = 64,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = _generate_pool(count, seed + 101, ood=False, max_chars=context_length)
    splits = split_records_grouped(records, "_group", seed + 7, (0.8, 0.1, 0.1))
    counts = {}
    for split_name, split_records in splits.items():
        clean = [strip_private(r) for r in split_records]
        counts[split_name] = write_jsonl(out / f"arithmetic_{split_name}.jsonl", clean)
    # Held-out OOD split must be disjoint from train/validation/test both by
    # exact input and by canonical commutative group.  Random operand collisions
    # can occur across independent pools, so filter them out and top up with
    # additional deterministic OOD batches until the requested count is met.
    id_inputs = {r["input"] for r in records}
    id_groups = {r["_group"] for r in records}
    ood_records: List[Dict[str, Any]] = []
    seen_ood_inputs: set = set()
    seen_ood_groups: set = set()
    batch_seed = seed + 202
    attempts = 0
    while len(ood_records) < ood_count:
        attempts += 1
        if attempts > 60:
            raise RuntimeError(f"Could not generate {ood_count} disjoint OOD arithmetic samples")
        need = ood_count - len(ood_records)
        # _generate_pool distributes evenly across 4 tasks; request a multiple
        # of 4 (minimum 64) so a small top-up batch still has every task.
        request = max(64, ((need + 63) // 64) * 64)
        raw = _generate_pool(request, batch_seed + 1009 * attempts, ood=True, max_chars=context_length)
        for rec in raw:
            if len(ood_records) >= ood_count:
                break
            if rec["input"] in id_inputs or rec["input"] in seen_ood_inputs:
                continue
            if rec["_group"] in id_groups or rec["_group"] in seen_ood_groups:
                continue
            seen_ood_inputs.add(rec["input"])
            seen_ood_groups.add(rec["_group"])
            ood_records.append(rec)
    clean_ood = [strip_private(r) for r in ood_records]
    counts["ood"] = write_jsonl(out / "arithmetic_ood.jsonl", clean_ood)
    families = Counter(r["task"] for r in records)
    return {
        "name": "arithmetic",
        "display_name": "Synthetic Arithmetic",
        "kind": "synthetic",
        "generator": "data/arithmetic.py",
        "seed": seed,
        "counts": counts,
        "requested": {"total": count, "ood": ood_count},
        "rule_distribution": dict(families),
        "context_length_checked": context_length,
        "label_verification": "passed (all generated labels verified programmatically)",
        "split_strategy": "deterministic 80/10/10 grouped by canonical operand pair for commutative tasks",
    }


def verify_arithmetic_file(path: str | os.PathLike) -> Dict[str, Any]:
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
            ok, reason = verify_arithmetic_sample(sample)
            if ok:
                valid += 1
            elif len(errors) < 20:
                errors.append(f"line {i+1}: {reason}")
    return {"total": total, "valid": valid, "invalid": total - valid, "errors": errors}
