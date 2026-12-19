"""Deterministic language-modeling data sources and batching.

Natural-language datasets are encoded into contiguous token streams (windows
never cross split boundaries).  Synthetic tasks yield prompt/target batches
with an answer-only loss mask (prompt and padding positions are masked).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ultron.tokenizer import CharTokenizer
from ultron.utils import project_path

from .preprocess import get_tokenizer, load_split_texts

PAD_ID = 0


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TokenStreamSource:
    """Random/fixed-window next-token prediction over a contiguous token stream."""

    def __init__(self, tokens: Sequence[int], context_length: int, name: str = "stream") -> None:
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError("tokens must be one-dimensional")
        self.tokens = arr
        self.context_length = int(context_length)
        self.name = name
        if len(arr) <= self.context_length:
            raise ValueError(f"{name}: token stream length {len(arr)} must exceed context_length {self.context_length}")

    @property
    def num_tokens(self) -> int:
        return int(len(self.tokens))

    def _batch_from_starts(self, starts: Sequence[int]) -> Dict[str, torch.Tensor]:
        T = self.context_length
        x = np.stack([self.tokens[s : s + T] for s in starts], axis=0)
        y = np.stack([self.tokens[s + 1 : s + T + 1] for s in starts], axis=0)
        x_t = torch.from_numpy(x.astype(np.int64, copy=False))
        y_t = torch.from_numpy(y.astype(np.int64, copy=False))
        ones = torch.ones_like(x_t)
        return {"input_ids": x_t, "targets": y_t, "loss_mask": ones, "attention_mask": torch.ones_like(x_t)}

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        T = self.context_length
        high = len(self.tokens) - T  # exclusive; max start = len - T - 1
        starts = rng.integers(0, high, size=int(batch_size))
        return self._batch_from_starts(starts.tolist())

    def fixed_eval_starts(self, batch_size: int, max_batches: Optional[int] = None) -> List[List[int]]:
        T = self.context_length
        max_valid_start = len(self.tokens) - T - 1
        if max_batches is None:
            max_batches = max(1, int(np.ceil((max_valid_start + 1) / max(1, batch_size * 4))))
        total_windows = int(max_batches) * int(batch_size)
        # Evenly spaced deterministic evaluation windows spanning the split.
        starts = np.linspace(0, max(0, max_valid_start), num=total_windows, dtype=np.int64)
        # Avoid duplicates for very small streams while keeping deterministic order.
        seen = set()
        unique_starts: List[int] = []
        for s in starts.tolist():
            s = int(min(max(0, s), max_valid_start))
            if s not in seen:
                seen.add(s)
                unique_starts.append(s)
            if len(unique_starts) >= total_windows:
                break
        return [unique_starts[i : i + batch_size] for i in range(0, len(unique_starts), batch_size)]

    def fixed_eval_batches(self, batch_size: int, max_batches: Optional[int] = None) -> List[Dict[str, torch.Tensor]]:
        return [self._batch_from_starts(starts) for starts in self.fixed_eval_starts(batch_size, max_batches)]


class SyntheticSource:
    """Prompt/target synthetic task source with answer-only loss masks."""

    def __init__(self, records: Sequence[Dict[str, Any]], tokenizer: CharTokenizer, context_length: int, name: str = "synthetic") -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.context_length = int(context_length)
        self.name = name
        self._encoded: List[Dict[str, Any]] = []
        self.max_encoded_len = 0
        for i, rec in enumerate(self.records):
            prompt = str(rec["input"])
            target = str(rec["target"])
            p_ids = tokenizer.encode(prompt)
            t_ids = tokenizer.encode(target)
            full = p_ids + t_ids + [tokenizer.eos_id]
            if len(full) - 1 > self.context_length:
                raise ValueError(
                    f"{name} record {i}: encoded length {len(full)} exceeds context_length {self.context_length}: {prompt!r}"
                )
            if not p_ids or not t_ids:
                raise ValueError(f"{name} record {i}: empty prompt or target")
            x = full[:-1]
            y = full[1:]
            mask = [0] * (len(p_ids) - 1) + [1] * (len(t_ids) + 1)
            assert len(x) == len(y) == len(mask)
            self.max_encoded_len = max(self.max_encoded_len, len(x))
            self._encoded.append(
                {
                    "x": x,
                    "y": y,
                    "mask": mask,
                    "prompt_ids": p_ids,
                    "target_ids": t_ids + [tokenizer.eos_id],
                    "target": target,
                    "input": prompt,
                    "task": rec.get("task", "unknown"),
                }
            )

    def __len__(self) -> int:
        return len(self._encoded)

    def _batch_from_indices(self, indices: Sequence[int]) -> Dict[str, torch.Tensor]:
        b = len(indices)
        T = self.context_length
        x = np.full((b, T), PAD_ID, dtype=np.int64)
        y = np.full((b, T), PAD_ID, dtype=np.int64)
        mask = np.zeros((b, T), dtype=np.int64)
        attn = np.zeros((b, T), dtype=np.int64)
        for row, idx in enumerate(indices):
            rec = self._encoded[idx]
            L = len(rec["x"])
            x[row, :L] = rec["x"]
            y[row, :L] = rec["y"]
            mask[row, :L] = rec["mask"]
            attn[row, :L] = 1
        return {
            "input_ids": torch.from_numpy(x),
            "targets": torch.from_numpy(y),
            "loss_mask": torch.from_numpy(mask),
            "attention_mask": torch.from_numpy(attn),
        }

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        indices = rng.integers(0, len(self._encoded), size=int(batch_size)).tolist()
        return self._batch_from_indices(indices)

    def eval_batches(self, batch_size: int, max_batches: Optional[int] = None) -> List[Dict[str, torch.Tensor]]:
        n = len(self._encoded)
        limit = n if max_batches is None else min(n, int(max_batches) * int(batch_size))
        return [self._batch_from_indices(list(range(i, min(i + batch_size, limit)))) for i in range(0, limit, batch_size)]

    def prompts(self, indices: Optional[Sequence[int]] = None) -> List[List[int]]:
        if indices is None:
            indices = list(range(len(self._encoded)))
        return [self._encoded[i]["prompt_ids"] for i in indices]

    def targets(self, indices: Optional[Sequence[int]] = None) -> List[str]:
        if indices is None:
            indices = list(range(len(self._encoded)))
        return [self._encoded[i]["target"] for i in indices]

    def tasks(self, indices: Optional[Sequence[int]] = None) -> List[str]:
        if indices is None:
            indices = list(range(len(self._encoded)))
        return [self._encoded[i]["task"] for i in indices]

    def inputs(self, indices: Optional[Sequence[int]] = None) -> List[str]:
        if indices is None:
            indices = list(range(len(self._encoded)))
        return [self._encoded[i]["input"] for i in indices]


def pack_documents(dataset: str, split: str, tokenizer: CharTokenizer) -> np.ndarray:
    """Encode a natural-language split into a contiguous token stream."""
    if dataset == "shakespeare":
        p = project_path("datasets/splits", f"shakespeare_{split}.txt")
        text = p.read_text(encoding="utf-8")
        return np.asarray(tokenizer.encode(text), dtype=np.int64)
    p = project_path("datasets/splits", f"{dataset}_{split}.jsonl")
    rows = _read_jsonl(p)
    tokens: List[int] = []
    for row in rows:
        text = str(row.get("text", ""))
        tokens.append(tokenizer.bos_id)
        tokens.extend(tokenizer.encode(text))
        tokens.append(tokenizer.eos_id)
    return np.asarray(tokens, dtype=np.int64)


def build_data_sources(
    dataset: str,
    tokenizer: Optional[CharTokenizer] = None,
    context_length: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build train/validation/test sources (plus OOD for synthetic datasets)."""
    tok = tokenizer or get_tokenizer(dataset)
    if dataset in ("shakespeare", "names", "tinystories"):
        sources: Dict[str, Any] = {"dataset": dataset, "kind": "natural_language", "tokenizer": tok}
        for split in ("train", "validation", "test"):
            tokens = pack_documents(dataset, split, tok)
            sources[split] = TokenStreamSource(tokens, context_length, name=f"{dataset}_{split}")
        return sources
    if dataset in ("arithmetic", "sequences", "logic", "patterns"):
        out_dir = project_path("datasets/synthetic")
        sources = {"dataset": dataset, "kind": "synthetic", "tokenizer": tok}
        for split in ("train", "validation", "test", "ood"):
            p = out_dir / f"{dataset}_{split}.jsonl"
            rows = _read_jsonl(p)
            sources[split] = SyntheticSource(rows, tok, context_length, name=f"{dataset}_{split}")
        return sources
    raise KeyError(f"Unknown dataset: {dataset}")
