"""Perplexity evaluation on deterministic fixed windows/batches."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch

from data.dataloader import build_data_sources
from data.preprocess import get_tokenizer
from training.trainer import evaluate_loss
from ultron.utils import resolve_device


def eval_batches_for_split(
    dataset: str,
    split: str,
    tokenizer,
    context_length: int = 64,
    batch_size: int = 32,
    max_batches: int = 50,
    seed: int = 42,
) -> List[Dict[str, torch.Tensor]]:
    sources = build_data_sources(dataset, tokenizer, context_length, seed=seed)
    src = sources[split]
    if sources["kind"] == "natural_language":
        return src.fixed_eval_batches(batch_size, max_batches)
    return src.eval_batches(batch_size, max_batches)


def evaluate_split_perplexity(
    model,
    dataset: str,
    split: str,
    tokenizer=None,
    context_length: int = 64,
    batch_size: int = 32,
    max_batches: int = 50,
    device: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    tok = tokenizer or get_tokenizer(dataset)
    dev = resolve_device(device)
    model.to(dev)
    batches = eval_batches_for_split(dataset, split, tok, context_length, batch_size, max_batches, seed)
    ev = evaluate_loss(model, batches, dev)
    loss = ev["loss"]
    out = {
        "dataset": dataset,
        "split": split,
        "loss": float(loss),
        "perplexity": float(ev["perplexity"]),
        "bits_per_token": float(loss / math.log(2.0)) if math.isfinite(loss) else float("inf"),
        "next_token_accuracy": float(ev["accuracy"]),
        "tokens_evaluated": int(ev["tokens"]),
        "batches_evaluated": int(ev["batches"]),
        "eval_seconds": float(ev["seconds"]),
        "batch_size": int(batch_size),
        "max_batches": int(max_batches),
        "context_length": int(context_length),
        "evaluation_windows": "deterministic fixed windows (evenly spaced across split); never cross split boundaries",
    }
    return out
