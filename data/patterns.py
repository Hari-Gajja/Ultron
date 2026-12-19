"""Synthetic pattern-recognition dataset with ambiguity rejection.

Families: arithmetic progression, geometric progression, alternating two-stream
interleaved arithmetic progressions, repeating sequences, Fibonacci-like
sequences, and alphabetical progressions.  A candidate is accepted only when
every supported family consistent with its visible terms predicts the same next
item; conflicting/ambiguous sequences are excluded.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ultron.utils import atomic_write_text

FAMILY_NAMES = (
    "arithmetic_progression",
    "geometric_progression",
    "alternating_two_streams",
    "repeating_sequence",
    "fibonacci_like",
    "alphabetical_progression",
)


# ---------------------------------------------------------------------------
# Rule reconstruction / prediction
# ---------------------------------------------------------------------------
def sequence_from_rule(rule: Dict[str, Any]) -> List[str]:
    t = rule["type"]
    L = int(rule["length"])
    if t == "arithmetic_progression":
        start, diff = int(rule["start"]), int(rule["difference"])
        return [str(start + i * diff) for i in range(L)]
    if t == "geometric_progression":
        start, ratio = int(rule["start"]), int(rule["ratio"])
        return [str(start * (ratio**i)) for i in range(L)]
    if t == "alternating_two_streams":
        a0, da = int(rule["stream_a_start"]), int(rule["stream_a_diff"])
        b0, db = int(rule["stream_b_start"]), int(rule["stream_b_diff"])
        out: List[str] = []
        for i in range(L):
            if i % 2 == 0:
                out.append(str(a0 + (i // 2) * da))
            else:
                out.append(str(b0 + (i // 2) * db))
        return out
    if t == "repeating_sequence":
        block = [str(x) for x in rule["block"]]
        return [block[i % len(block)] for i in range(L)]
    if t == "fibonacci_like":
        x0, x1 = int(rule["seeds"][0]), int(rule["seeds"][1])
        seq = [x0, x1]
        while len(seq) < L:
            seq.append(seq[-1] + seq[-2])
        return [str(x) for x in seq[:L]]
    if t == "alphabetical_progression":
        start = ord(rule["start_char"]) - ord("a")
        step = int(rule["step"])
        return [chr(ord("a") + start + i * step) for i in range(L)]
    raise ValueError(f"Unknown pattern rule type: {t}")


def predict_from_rule(rule: Dict[str, Any]) -> str:
    t = rule["type"]
    L = int(rule["length"])
    if t == "arithmetic_progression":
        return str(int(rule["start"]) + L * int(rule["difference"]))
    if t == "geometric_progression":
        return str(int(rule["start"]) * (int(rule["ratio"]) ** L))
    if t == "alternating_two_streams":
        a0, da = int(rule["stream_a_start"]), int(rule["stream_a_diff"])
        b0, db = int(rule["stream_b_start"]), int(rule["stream_b_diff"])
        if L % 2 == 0:
            return str(a0 + (L // 2) * da)
        return str(b0 + (L // 2) * db)
    if t == "repeating_sequence":
        block = [str(x) for x in rule["block"]]
        return block[L % len(block)]
    if t == "fibonacci_like":
        x0, x1 = int(rule["seeds"][0]), int(rule["seeds"][1])
        seq = [x0, x1]
        while len(seq) < L + 1:
            seq.append(seq[-1] + seq[-2])
        return str(seq[L])
    if t == "alphabetical_progression":
        start = ord(rule["start_char"]) - ord("a")
        step = int(rule["step"])
        idx = start + L * step
        if not 0 <= idx < 26:
            raise ValueError("alphabetical next item out of range")
        return chr(ord("a") + idx)
    raise ValueError(f"Unknown pattern rule type: {t}")


# ---------------------------------------------------------------------------
# Ambiguity checker across all supported families
# ---------------------------------------------------------------------------
def _is_int_token(tok: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", tok))


def consistent_predictions(tokens: Sequence[str]) -> Dict[str, str]:
    """Return {family: predicted_next_token} for every consistent family.

    Each family is a parametric hypothesis class.  If two families fit the same
    visible terms but predict different next tokens, the sequence is ambiguous.
    """
    L = len(tokens)
    preds: Dict[str, str] = {}

    # Repeating sequences (works for any symbol alphabet).
    for p in range(1, L // 2 + 1):
        if all(tokens[i] == tokens[i % p] for i in range(L)):
            preds["repeating_sequence"] = tokens[L % p]
            break

    # Numeric families.
    if L >= 2 and all(_is_int_token(t) for t in tokens):
        nums = [int(t) for t in tokens]

        # Arithmetic progression.
        diffs = [nums[i + 1] - nums[i] for i in range(L - 1)]
        if len(set(diffs)) == 1:
            preds["arithmetic_progression"] = str(nums[-1] + diffs[0])

        # Geometric progression with rational ratio; integer next item required.
        if all(x != 0 for x in nums):
            ratio = Fraction(nums[1], nums[0])
            if ratio != 0 and all(Fraction(nums[i + 1], nums[i]) == ratio for i in range(L - 1)):
                nxt = Fraction(nums[-1], 1) * ratio
                if nxt.denominator == 1:
                    preds["geometric_progression"] = str(nxt.numerator)

        # Fibonacci-like recurrence (need at least 4 terms to be non-trivial).
        if L >= 4 and all(nums[i] == nums[i - 1] + nums[i - 2] for i in range(2, L)):
            preds["fibonacci_like"] = str(nums[-1] + nums[-2])

        # Alternating two interleaved arithmetic streams (needs >= 5 terms).
        if L >= 5:
            streams = [nums[0::2], nums[1::2]]
            ok = True
            stream_diffs: List[int] = []
            for stream in streams:
                if len(stream) < 2:
                    ok = False
                    break
                d = stream[1] - stream[0]
                if any(stream[j + 1] - stream[j] != d for j in range(len(stream) - 1)):
                    ok = False
                    break
                stream_diffs.append(d)
            if ok:
                sid = L % 2
                idx = L // 2
                base = streams[sid][0]
                preds["alternating_two_streams"] = str(base + idx * stream_diffs[sid])

    # Alphabetical progressions.
    if L >= 2 and all(len(t) == 1 and "a" <= t <= "z" for t in tokens):
        vals = [ord(t) - ord("a") for t in tokens]
        diffs_a = [vals[i + 1] - vals[i] for i in range(L - 1)]
        if len(set(diffs_a)) == 1 and diffs_a[0] != 0:
            idx = vals[-1] + diffs_a[0]
            if 0 <= idx < 26:
                preds["alphabetical_progression"] = chr(ord("a") + idx)
    return preds


def is_unambiguous(tokens: Sequence[str], expected_next: str) -> Tuple[bool, Dict[str, str]]:
    preds = consistent_predictions(tokens)
    if not preds:
        return False, preds
    return set(preds.values()) == {expected_next}, preds


# ---------------------------------------------------------------------------
# Candidate generators (return seq tokens, rule or None)
# ---------------------------------------------------------------------------
def _candidate_ap(rng: random.Random, ood: bool):
    if ood:
        start = rng.randint(100, 800)
        diff = rng.choice([-1, 1]) * rng.randint(7, 60)
        L = rng.randint(6, 8)
    else:
        start = rng.randint(0, 140)
        diff = rng.choice([-1, 1]) * rng.randint(1, 25)
        L = rng.randint(4, 6)
    seq = [start + i * diff for i in range(L)]
    nxt = start + L * diff
    if any(x < 0 for x in seq) or nxt < 0:
        return None
    if max(seq + [nxt]) > 200000:
        return None
    return [str(x) for x in seq], {"type": "arithmetic_progression", "start": start, "difference": diff, "length": L, "next": str(nxt)}


def _candidate_gp(rng: random.Random, ood: bool):
    if ood:
        start = rng.randint(2, 20)
        ratio = rng.choice([2, 3])
        L = rng.choice([6])
    else:
        start = rng.randint(1, 40)
        ratio = rng.choice([2, 3, 4])
        L = rng.choice([5, 6]) if ratio == 2 else 5
    seq = [start * (ratio**i) for i in range(L)]
    nxt = start * (ratio**L)
    if nxt > 500000:
        return None
    return [str(x) for x in seq], {"type": "geometric_progression", "start": start, "ratio": ratio, "length": L, "next": str(nxt)}


def _candidate_alternating(rng: random.Random, ood: bool):
    if ood:
        a0, b0 = rng.randint(50, 300), rng.randint(50, 300)
        da, db = rng.choice([-1, 1]) * rng.randint(5, 35), rng.choice([-1, 1]) * rng.randint(5, 35)
        L = rng.randint(7, 9)
    else:
        a0, b0 = rng.randint(0, 80), rng.randint(0, 80)
        da, db = rng.randint(-9, 9), rng.randint(-9, 9)
        L = rng.randint(5, 6)
    if da == 0 and db == 0:
        return None
    seq: List[int] = []
    a_vals = [a0 + i * da for i in range((L + 1) // 2)]
    b_vals = [b0 + i * db for i in range(L // 2)]
    if a0 == b0 and da == db:
        return None
    for i in range(L):
        seq.append(a_vals[i // 2] if i % 2 == 0 else b_vals[i // 2])
    sid = L % 2
    idx = L // 2
    nxt = (a0 + idx * da) if sid == 0 else (b0 + idx * db)
    if any(x < 0 for x in seq) or nxt < 0:
        return None
    if max(seq + [nxt]) > 200000:
        return None
    rule = {
        "type": "alternating_two_streams",
        "stream_a_start": a0,
        "stream_a_diff": da,
        "stream_b_start": b0,
        "stream_b_diff": db,
        "length": L,
        "next": str(nxt),
    }
    return [str(x) for x in seq], rule


def _candidate_repeating(rng: random.Random, ood: bool):
    if ood:
        k = rng.choice([3, 4])
        L = rng.randint(2 * k + 1, min(3 * k + 1, 11))
    else:
        k = rng.choice([2, 2, 3])
        L = rng.randint(2 * k + 1, min(3 * k + 1, 9))
    block = [rng.choice("0123456789") for _ in range(k)]
    if len(set(block)) == 1:
        return None
    seq = [block[i % k] for i in range(L)]
    nxt = block[L % k]
    rule = {"type": "repeating_sequence", "block": block, "length": L, "next": nxt}
    return seq, rule


def _candidate_fibonacci(rng: random.Random, ood: bool):
    if ood:
        x0, x1 = rng.randint(40, 180), rng.randint(40, 180)
        L = rng.randint(7, 9)
    else:
        x0, x1 = rng.randint(1, 60), rng.randint(1, 60)
        L = rng.randint(5, 7)
    seq = [x0, x1]
    while len(seq) < L + 1:
        seq.append(seq[-1] + seq[-2])
    nxt = seq[L]
    if max(seq) > 200000:
        return None
    return [str(x) for x in seq[:L]], {"type": "fibonacci_like", "seeds": [x0, x1], "length": L, "next": str(nxt)}


def _candidate_alpha(rng: random.Random, ood: bool):
    if ood:
        step = rng.choice([-1, 1]) * rng.randint(2, 5)
        L = rng.randint(7, 9)
    else:
        step = rng.choice([-1, 1]) * rng.randint(1, 4)
        L = rng.randint(4, 6)
    start = rng.randint(0, 25)
    idxs = [start + i * step for i in range(L + 1)]
    if any(i < 0 or i > 25 for i in idxs):
        return None
    seq = [chr(ord("a") + i) for i in idxs[:L]]
    nxt = chr(ord("a") + idxs[L])
    rule = {"type": "alphabetical_progression", "start_char": seq[0], "step": step, "length": L, "next": nxt}
    return seq, rule


_FAMILY_FUNCS = {
    "arithmetic_progression": _candidate_ap,
    "geometric_progression": _candidate_gp,
    "alternating_two_streams": _candidate_alternating,
    "repeating_sequence": _candidate_repeating,
    "fibonacci_like": _candidate_fibonacci,
    "alphabetical_progression": _candidate_alpha,
}

_STANDARD_QUOTAS = {
    "arithmetic_progression": 5500,
    "geometric_progression": 140,
    "alphabetical_progression": 300,
    "alternating_two_streams": 7500,
    "repeating_sequence": 2500,
    "fibonacci_like": 4060,
}
_FALLBACK_ORDER = ["alternating_two_streams", "fibonacci_like", "arithmetic_progression"]
_OOD_QUOTAS = {
    "arithmetic_progression": 180,
    "geometric_progression": 38,
    "alphabetical_progression": 50,
    "alternating_two_streams": 260,
    "repeating_sequence": 220,
    "fibonacci_like": 252,
}


def _make_sample(family: str, seq: Sequence[str], rule: Dict[str, Any], context_length: int, ood: bool) -> Tuple[Optional[Dict[str, Any]], str]:
    inp = ",".join(seq) + "="
    target = str(rule["next"])
    full_len = len(inp) + len(target) + 1  # +1 for <EOS>
    if full_len > context_length:
        return None, "too_long"
    ok, preds = is_unambiguous(seq, target)
    if not ok:
        return None, "ambiguous"
    if family not in preds or preds[family] != target:
        return None, "family_mismatch"
    record = {
        "input": inp,
        "target": target,
        "task": family,
        "difficulty": "ood" if ood else ("easy" if len(seq) <= 5 else "medium"),
        "rule": rule,
    }
    return record, "ok"


def _generate_pool(count: int, seed: int, context_length: int, ood: bool) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    quotas = dict(_OOD_QUOTAS if ood else _STANDARD_QUOTAS)
    total_quota = sum(quotas.values())
    # Scale quotas to the requested count.
    quotas = {k: int(round(v * count / total_quota)) for k, v in quotas.items()}
    diff = count - sum(quotas.values())
    if diff:
        quotas["alternating_two_streams"] = quotas.get("alternating_two_streams", 0) + diff
    seen: Set[str] = set()
    records: List[Dict[str, Any]] = []
    stats = {"attempts": 0, "too_long": 0, "ambiguous": 0, "duplicate": 0, "family_mismatch": 0, "other": 0}

    def try_family(family: str, target: int, max_tries: int) -> int:
        made = 0
        tries = 0
        while made < target and tries < max_tries:
            tries += 1
            stats["attempts"] += 1
            cand = _FAMILY_FUNCS[family](rng, ood)
            if cand is None:
                stats["other"] += 1
                continue
            seq, rule = cand
            rec, status = _make_sample(family, seq, rule, context_length, ood)
            if rec is None:
                stats[status] = stats.get(status, 0) + 1
                continue
            if rec["input"] in seen:
                stats["duplicate"] += 1
                continue
            seen.add(rec["input"])
            records.append(rec)
            made += 1
        return made

    for family in FAMILY_NAMES:
        target = quotas.get(family, 0)
        made = try_family(family, target, max(target * 25, 2000))
        quotas[family] = target - made

    # Fill any shortfall from families with large hypothesis spaces.
    active_fallbacks = list(_FALLBACK_ORDER)
    while len(records) < count and active_fallbacks:
        remaining_need = count - len(records)
        next_active: List[str] = []
        for family in active_fallbacks:
            if len(records) >= count:
                next_active.append(family)
                continue
            made = try_family(family, remaining_need, max(remaining_need * 12, 500))
            if made > 0:
                next_active.append(family)
        active_fallbacks = next_active
    if len(records) < count:
        raise RuntimeError(f"Could only generate {len(records)}/{count} unambiguous patterns (ood={ood}); stats={stats}")
    if len(records) > count:
        records = records[:count]
    rng.shuffle(records)
    return records


def verify_pattern_sample(sample: Dict[str, Any]) -> Tuple[bool, str]:
    inp = str(sample.get("input", ""))
    target = str(sample.get("target", ""))
    rule = sample.get("rule")
    if not isinstance(rule, dict) or "type" not in rule:
        return False, "missing rule metadata"
    if not inp.endswith("="):
        return False, "input must end with '='"
    tokens = inp[:-1].split(",")
    try:
        reconstructed = sequence_from_rule(rule)
        predicted = predict_from_rule(rule)
    except Exception as exc:
        return False, f"invalid rule: {exc}"
    if reconstructed != tokens:
        return False, f"rule does not reconstruct visible sequence: {reconstructed} vs {tokens}"
    if predicted != target:
        return False, f"rule predicts {predicted}, target is {target}"
    if rule.get("type") not in FAMILY_NAMES:
        return False, f"unsupported rule family {rule.get('type')}"
    if str(rule.get("next")) != target:
        return False, "rule.next metadata disagrees with target"
    ok, preds = is_unambiguous(tokens, target)
    if not ok:
        return False, f"ambiguous or conflicting sequence: predictions={preds}"
    return True, "ok"


def split_records(
    records: Sequence[Dict[str, Any]], seed: int, ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> Dict[str, List[Dict[str, Any]]]:
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    n_train = int(len(records) * ratios[0])
    n_val = int(len(records) * ratios[1])
    return {
        "train": [records[i] for i in order[:n_train]],
        "validation": [records[i] for i in order[n_train : n_train + n_val]],
        "test": [records[i] for i in order[n_train + n_val :]],
    }


def write_jsonl(path: str | os.PathLike, records: Sequence[Dict[str, Any]]) -> int:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def generate_patterns(
    out_dir: str | os.PathLike,
    count: int = 20000,
    ood_count: int = 1000,
    seed: int = 42,
    context_length: int = 64,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = _generate_pool(count, seed + 707, context_length, ood=False)
    train_inputs = {r["input"] for r in records}
    splits = split_records(records, seed + 41)
    counts = {name: write_jsonl(out / f"patterns_{name}.jsonl", recs) for name, recs in splits.items()}
    # Generate extra OOD candidates and remove any input seen in training.
    raw_ood = _generate_pool(ood_count + 200, seed + 808, context_length, ood=True)
    ood_records = [r for r in raw_ood if r["input"] not in train_inputs][:ood_count]
    if len(ood_records) < ood_count:
        raise RuntimeError(f"Could only generate {len(ood_records)}/{ood_count} OOD pattern samples")
    counts["ood"] = write_jsonl(out / "patterns_ood.jsonl", ood_records)
    return {
        "name": "patterns",
        "display_name": "Pattern Recognition",
        "kind": "synthetic",
        "generator": "data/patterns.py",
        "seed": seed,
        "counts": counts,
        "requested": {"total": count, "ood": ood_count},
        "rule_distribution": dict(Counter(r["task"] for r in records)),
        "ood_rule_distribution": dict(Counter(r["task"] for r in ood_records)),
        "context_length_checked": context_length,
        "label_verification": "passed (rules reconstruct visible terms and ambiguity filter verifies unique next value)",
        "split_strategy": "deterministic 80/10/10 over unambiguous unique patterns",
    }


def verify_pattern_file(path: str | os.PathLike) -> Dict[str, Any]:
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
            ok, reason = verify_pattern_sample(sample)
            if ok:
                valid += 1
            elif len(errors) < 20:
                errors.append(f"line {i+1}: {reason}")
    return {"total": total, "valid": valid, "invalid": total - valid, "errors": errors}
