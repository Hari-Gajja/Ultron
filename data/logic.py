"""Synthetic Boolean logic dataset with explicit parser/evaluator (no eval())."""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ultron.utils import atomic_write_text

BINARY_OPS = ("AND", "OR", "XOR", "NAND", "NOR")
ALL_OPS = ("NOT",) + BINARY_OPS
_TOKEN_RE = re.compile(r"\s*(NAND|NOR|AND|OR|XOR|NOT|\(|\)|[01])")


def tokenize_logic(expr: str) -> List[str]:
    s = expr.strip()
    tokens: List[str] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"Unexpected character in Boolean expression at position {pos}: {s[pos:pos+20]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise ValueError("Empty Boolean expression")
    return tokens


def apply_boolean_op(op: str, a: bool, b: Optional[bool] = None) -> bool:
    """Explicit Boolean semantics; never calls eval()."""
    if op == "NOT":
        return not a
    if b is None:
        raise ValueError(f"Binary operator {op} requires two operands")
    if op == "AND":
        return bool(a and b)
    if op == "OR":
        return bool(a or b)
    if op == "XOR":
        return bool(a) != bool(b)
    if op == "NAND":
        return not (bool(a) and bool(b))
    if op == "NOR":
        return not (bool(a) or bool(b))
    raise ValueError(f"Unknown Boolean operator: {op}")


class LogicParser:
    """Recursive-descent parser with standard precedence:
    NOT > AND/NAND > XOR > OR/NOR (left-associative within levels)."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = list(tokens)
        self.pos = 0
        self.operator_count = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: Optional[str] = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of Boolean expression")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> bool:
        value = self._parse_or()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected token {self.peek()!r} at position {self.pos}")
        return value

    def _parse_or(self) -> bool:
        value = self._parse_xor()
        while self.peek() in ("OR", "NOR"):
            op = self.consume()
            self.operator_count += 1
            rhs = self._parse_xor()
            value = apply_boolean_op(op, value, rhs)
        return value

    def _parse_xor(self) -> bool:
        value = self._parse_and()
        while self.peek() == "XOR":
            op = self.consume()
            self.operator_count += 1
            rhs = self._parse_and()
            value = apply_boolean_op(op, value, rhs)
        return value

    def _parse_and(self) -> bool:
        value = self._parse_not()
        while self.peek() in ("AND", "NAND"):
            op = self.consume()
            self.operator_count += 1
            rhs = self._parse_not()
            value = apply_boolean_op(op, value, rhs)
        return value

    def _parse_not(self) -> bool:
        if self.peek() == "NOT":
            self.consume()
            self.operator_count += 1
            return apply_boolean_op("NOT", self._parse_not())
        return self._parse_atom()

    def _parse_atom(self) -> bool:
        tok = self.peek()
        if tok in ("0", "1"):
            self.consume()
            return tok == "1"
        if tok == "(":
            self.consume("(")
            value = self._parse_or()
            self.consume(")")
            return value
        raise ValueError(f"Unexpected token {tok!r} in Boolean atom")


def evaluate_logic_expression(expr: str) -> Tuple[bool, int]:
    tokens = tokenize_logic(expr)
    parser = LogicParser(tokens)
    value = parser.parse()
    return value, parser.operator_count


def _gen_expr(rng: random.Random, n_ops: int) -> Tuple[str, bool, int]:
    if n_ops == 0:
        bit = rng.choice(("0", "1"))
        return bit, bit == "1", 0
    if rng.random() < 0.16:
        child_text, child_val, child_ops = _gen_expr(rng, n_ops - 1)
        wrapped = child_text if child_ops == 0 else f"({child_text})"
        return f"NOT {wrapped}", not child_val, n_ops
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = n_ops - 1 - left_ops
    left_text, left_val, _ = _gen_expr(rng, left_ops)
    right_text, right_val, _ = _gen_expr(rng, right_ops)
    op = rng.choice(BINARY_OPS)
    lw = left_text if left_ops == 0 else f"({left_text})"
    rw = right_text if right_ops == 0 else f"({right_text})"
    text = f"{lw} {op} {rw}"
    return text, apply_boolean_op(op, left_val, right_val), n_ops


def _generate_pool(
    total: int, seed: int, ops_lo: int, ops_hi: int, context_length: int, ood: bool
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    seen = set()
    records: List[Dict[str, Any]] = []
    max_expr_chars = context_length - 3  # "=" + 1 target char + <EOS>
    attempts = 0
    max_attempts = total * 1000 + 100000
    while len(records) < total and attempts < max_attempts:
        attempts += 1
        n_ops = rng.randint(ops_lo, ops_hi)
        expr, value, ops = _gen_expr(rng, n_ops)
        expr = expr.strip()
        if ops != n_ops:
            continue
        if len(expr) > max_expr_chars:
            continue
        if expr in seen:
            continue
        # Verify with the independent parser; never trust generator arithmetic alone.
        try:
            parsed_value, parsed_ops = evaluate_logic_expression(expr)
        except ValueError:
            continue
        if parsed_value != value or parsed_ops != ops:
            raise RuntimeError(f"Logic generator/parser mismatch for {expr!r}")
        target = "1" if value else "0"
        record = {
            "input": f"{expr}=",
            "target": target,
            "task": "logic",
            "operations": ops,
            "difficulty": "hard" if ood else ("easy" if ops <= 2 else "medium"),
        }
        if len(record["input"]) + len(record["target"]) + 1 > context_length:
            continue
        seen.add(expr)
        records.append(record)
    if len(records) < total:
        raise RuntimeError(
            f"Could only generate {len(records)}/{total} unique logic expressions "
            f"for ops {ops_lo}-{ops_hi} (attempts={attempts})"
        )
    return records


def verify_logic_sample(sample: Dict[str, Any]) -> Tuple[bool, str]:
    inp = str(sample.get("input", ""))
    target = str(sample.get("target", ""))
    if not inp.endswith("="):
        return False, "input must end with '='"
    expr = inp[:-1]
    if target not in ("0", "1"):
        return False, "target must be 0 or 1"
    try:
        value, ops = evaluate_logic_expression(expr)
    except ValueError as exc:
        return False, f"parse error: {exc}"
    expected = "1" if value else "0"
    if target != expected:
        return False, f"target mismatch: expected {expected}, got {target}"
    if "operations" in sample and int(sample["operations"]) != ops:
        return False, f"operation count mismatch: metadata={sample['operations']}, parsed={ops}"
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


def generate_logic(
    out_dir: str | os.PathLike,
    count: int = 10000,
    ood_count: int = 1000,
    seed: int = 42,
    context_length: int = 64,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = _generate_pool(count, seed + 505, 1, 4, context_length, ood=False)
    splits = split_records(records, seed + 29)
    counts = {name: write_jsonl(out / f"logic_{name}.jsonl", recs) for name, recs in splits.items()}
    ood_records = _generate_pool(ood_count, seed + 606, 5, 8, context_length, ood=True)
    counts["ood"] = write_jsonl(out / "logic_ood.jsonl", ood_records)
    return {
        "name": "logic",
        "display_name": "Logical Reasoning",
        "kind": "synthetic",
        "generator": "data/logic.py",
        "seed": seed,
        "counts": counts,
        "requested": {"total": count, "ood": ood_count},
        "operation_depth_distribution": {str(k): v for k, v in sorted(Counter(r["operations"] for r in records).items())},
        "ood_operation_depth_distribution": {str(k): v for k, v in sorted(Counter(r["operations"] for r in ood_records).items())},
        "context_length_checked": context_length,
        "label_verification": "passed (explicit recursive-descent Boolean evaluator)",
        "split_strategy": "deterministic 80/10/10 over unique expressions",
    }


def verify_logic_file(path: str | os.PathLike) -> Dict[str, Any]:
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
            ok, reason = verify_logic_sample(sample)
            if ok:
                valid += 1
            elif len(errors) < 20:
                errors.append(f"line {i+1}: {reason}")
    return {"total": total, "valid": valid, "invalid": total - valid, "errors": errors}
