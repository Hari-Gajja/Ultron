"""Custom deterministic character-level tokenizer for ULTRON.

Special tokens always occupy ids 0..3:
    0 <PAD>, 1 <BOS>, 2 <EOS>, 3 <UNK>

Characters are appended in deterministic Unicode-codepoint order.  The default
vocabulary budget is 64 tokens.  If a dataset natively needs more characters
than that budget, the tokenizer expands rather than silently dropping symbols;
the trainer then compensates in hidden dimensions to keep the ~10k parameter
budget.
"""
from __future__ import annotations

import json
import os
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .utils import atomic_write_json, load_json

DEFAULT_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


class CharTokenizer:
    """Character-to-integer and integer-to-character tokenizer."""

    def __init__(
        self,
        chars: Sequence[str],
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if list(special_tokens[:4]) != DEFAULT_SPECIAL_TOKENS:
            raise ValueError("Special tokens must begin with <PAD>, <BOS>, <EOS>, <UNK> in that order")
        self.special_tokens: List[str] = list(special_tokens)
        self.special_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.pad_token = "<PAD>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.unk_token = "<UNK>"
        self.pad_id = self.special_to_id[self.pad_token]
        self.bos_id = self.special_to_id[self.bos_token]
        self.eos_id = self.special_to_id[self.eos_token]
        self.unk_id = self.special_to_id[self.unk_token]

        clean_chars: List[str] = []
        seen = set()
        for ch in chars:
            if ch in self.special_to_id or ch in seen:
                continue
            if not isinstance(ch, str) or len(ch) != 1:
                raise ValueError(f"Tokenizer characters must be length-1 strings, got {ch!r}")
            seen.add(ch)
            clean_chars.append(ch)
        self.chars: List[str] = clean_chars
        self.id_to_token: List[str] = list(self.special_tokens) + self.chars
        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self.char_to_id: Dict[str, int] = {ch: self.special_to_id[ch] for ch in self.special_tokens}
        self.char_to_id.update({ch: len(self.special_tokens) + i for i, ch in enumerate(self.chars)})
        self.id_to_char: Dict[int, str] = {idx: tok for idx, tok in enumerate(self.id_to_token)}
        self.metadata: Dict[str, Any] = dict(metadata or {})

    def __len__(self) -> int:
        return len(self.id_to_token)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        max_vocab_size: int = 64,
        expand_if_needed: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        min_chars: int = 0,
    ) -> "CharTokenizer":
        """Deterministically build a vocabulary from an iterable of texts.

        If the native character set fits into ``max_vocab_size`` (including the
        four special tokens) all characters are used.  If it does not fit:
          * ``expand_if_needed=True`` (default): keep every character and record
            the expansion, so no symbol is silently removed.
          * ``expand_if_needed=False``: keep the most frequent characters up to
            the budget; the remainder map to <UNK> and rate is recorded.
        """
        counter: Counter = Counter()
        total = 0
        for text in texts:
            if not text:
                continue
            counter.update(text)
            total += len(text)
        all_chars = sorted(counter.keys(), key=lambda c: ord(c))
        special_count = len(DEFAULT_SPECIAL_TOKENS)
        budget = max(0, int(max_vocab_size) - special_count)
        expanded = False
        if len(all_chars) <= budget:
            selected = all_chars
        elif expand_if_needed:
            selected = all_chars
            expanded = True
        else:
            ranked = sorted(all_chars, key=lambda c: (-counter[c], ord(c)))
            selected = sorted(ranked[:budget], key=lambda c: ord(c))
        covered = sum(counter[c] for c in selected)
        meta: Dict[str, Any] = dict(metadata or {})
        meta.update(
            {
                "max_vocab_size_requested": int(max_vocab_size),
                "native_unique_chars": len(all_chars),
                "retained_chars": len(selected),
                "expanded_beyond_budget": bool(expanded),
                "coverage_of_training_characters": (covered / total) if total else 1.0,
                "total_training_characters": int(total),
                "top_character_frequencies": [
                    {"char": c, "count": int(counter[c])} for c in sorted(all_chars, key=lambda x: (-counter[x], ord(x)))[:20]
                ],
            }
        )
        if min_chars and len(selected) < min_chars:
            pass
        tok = cls(selected, metadata=meta)
        if total:
            missing = [c for c in all_chars if c not in tok.char_to_id]
            tok.metadata["unmapped_characters"] = missing
            tok.metadata["training_unknown_rate"] = (
                sum(counter[c] for c in missing) / total if total else 0.0
            )
        return tok

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_unknown: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            idx = self.char_to_id.get(ch)
            if idx is None:
                if not allow_unknown:
                    raise KeyError(f"Character {ch!r} is not in the vocabulary")
                idx = self.unk_id
            ids.append(idx)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        n_special = len(self.special_tokens)
        for raw in ids:
            idx = int(raw)
            if skip_special_tokens and idx < n_special:
                continue
            if 0 <= idx < len(self.id_to_token):
                out.append(self.id_to_token[idx])
            else:
                out.append(self.unk_token)
        return "".join(out)

    def encode_batch(
        self,
        texts: Sequence[str],
        padding: bool = True,
        max_length: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = False,
        pad_to_multiple_of: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Encode a batch. Returns dict with input_ids, attention_mask, lengths."""
        encoded = [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]
        lengths = [len(x) for x in encoded]
        if max_length is not None:
            encoded = [x[:max_length] for x in encoded]
            lengths = [len(x) for x in encoded]
        target_len = max(lengths) if lengths else 0
        if max_length is not None:
            target_len = min(target_len, max_length)
        if pad_to_multiple_of:
            target_len = ((target_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        target_len = max(target_len, 1)
        input_ids: List[List[int]] = []
        masks: List[List[int]] = []
        for seq in encoded:
            pad_n = target_len - len(seq)
            if padding:
                input_ids.append(seq + [self.pad_id] * pad_n)
                masks.append([1] * len(seq) + [0] * pad_n)
            else:
                if pad_n != 0:
                    raise ValueError("Batch sequences have different lengths and padding=False")
                input_ids.append(list(seq))
                masks.append([1] * len(seq))
        return {
            "input_ids": input_ids,
            "attention_mask": masks,
            "lengths": lengths,
            "texts": list(texts),
        }

    def normalize(self, text: str, mode: str = "none") -> str:
        if mode == "none":
            return text
        if mode == "lower_strip":
            return text.strip().lower()
        if mode == "nfkc_strip":
            return unicodedata.normalize("NFKC", text).strip()
        if mode == "line_endings":
            return text.replace("\r\n", "\n").replace("\r", "\n")
        if mode == "nfkc_line_endings":
            return unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").strip()
        raise ValueError(f"Unknown normalization mode: {mode}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chars": self.chars,
            "special_tokens": self.special_tokens,
            "id_to_token": self.id_to_token,
            "token_to_id": self.token_to_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharTokenizer":
        return cls(
            chars=data["chars"],
            special_tokens=data.get("special_tokens", DEFAULT_SPECIAL_TOKENS),
            metadata=data.get("metadata", {}),
        )

    def save(self, path: str | os.PathLike) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | os.PathLike) -> "CharTokenizer":
        data = load_json(path)
        if data is None:
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        return cls.from_dict(data)
