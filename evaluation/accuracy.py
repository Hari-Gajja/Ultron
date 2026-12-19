"""Synthetic task exact-match accuracy via deterministic greedy decoding."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from data.preprocess import get_tokenizer
from inference.sampling import batched_greedy_by_length
from ultron.utils import resolve_device


def _decode_until_eos(tokens: List[int], tokenizer) -> tuple[str, bool]:
    out: List[str] = []
    hit_eos = False
    for t in tokens:
        if int(t) == tokenizer.eos_id:
            hit_eos = True
            break
        out.append(tokenizer.decode([int(t)], skip_special_tokens=False))
    return "".join(out), hit_eos


def evaluate_synthetic_accuracy(
    model,
    source,
    tokenizer=None,
    max_samples: Optional[int] = None,
    batch_size: int = 128,
    max_new_tokens: Optional[int] = None,
    device: str = "auto",
    return_examples: int = 20,
) -> Dict[str, Any]:
    """Exact-match greedy accuracy on a ``SyntheticSource`` split."""
    tok = tokenizer or source.tokenizer
    dev = resolve_device(device)
    model.to(dev)
    model.eval()
    n = len(source)
    limit = n if max_samples is None else min(n, int(max_samples))
    prompts = source.prompts()[:limit]
    targets = source.targets()[:limit]
    tasks = source.tasks()[:limit]
    inputs = source.inputs()[:limit]
    if max_new_tokens is None:
        max_target_tokens = max((len(tok.encode(t)) for t in targets), default=1)
        max_new_tokens = max(1, min(40, max_target_tokens + 1))
    generated = batched_greedy_by_length(
        model,
        prompts,
        max_new_tokens=int(max_new_tokens),
        eos_id=tok.eos_id,
        context_length=int(source.context_length),
        batch_size=int(batch_size),
        device=dev,
    )
    per_task: Dict[str, Dict[str, Any]] = {}
    correct_total = 0
    eos_hits = 0
    empty_preds = 0
    lengths: List[int] = []
    examples: List[Dict[str, Any]] = []
    for i in range(limit):
        pred_text, hit_eos = _decode_until_eos(generated[i], tok)
        target = targets[i]
        ok = pred_text.strip() == target.strip()
        correct_total += int(ok)
        eos_hits += int(hit_eos)
        empty_preds += int(pred_text == "")
        lengths.append(len(generated[i]))
        task = tasks[i]
        st = per_task.setdefault(task, {"samples": 0, "correct": 0, "accuracy": 0.0})
        st["samples"] += 1
        st["correct"] += int(ok)
        if len(examples) < return_examples:
            examples.append(
                {
                    "input": inputs[i],
                    "target": target,
                    "prediction": pred_text,
                    "correct": bool(ok),
                    "hit_eos": bool(hit_eos),
                    "task": task,
                }
            )
    for task, st in per_task.items():
        st["accuracy"] = st["correct"] / st["samples"] if st["samples"] else 0.0
    macro = sum(st["accuracy"] for st in per_task.values()) / len(per_task) if per_task else 0.0
    return {
        "split": getattr(source, "name", "synthetic"),
        "samples_evaluated": int(limit),
        "total_available": int(n),
        "exact_match_accuracy": correct_total / limit if limit else 0.0,
        "macro_task_accuracy": float(macro),
        "per_task": per_task,
        "eos_hit_rate": eos_hits / limit if limit else 0.0,
        "empty_prediction_rate": empty_preds / limit if limit else 0.0,
        "mean_generated_tokens": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "max_new_tokens": int(max_new_tokens),
        "decoding": "greedy, grouped by identical prompt length (no padding artifacts)",
        "examples": examples,
    }
