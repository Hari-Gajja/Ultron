"""Learned token embedding layer."""
from __future__ import annotations

import torch
from torch import nn


class TokenEmbeddings(nn.Module):
    """Learned token embedding table E in R^{vocab_size x d_model}."""

    def __init__(self, vocab_size: int, d_model: int, padding_idx: int | None = None) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embedding = nn.Embedding(self.vocab_size, self.d_model, padding_idx=padding_idx)

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # [B, T] -> [B, T, D]
        return self.embedding(tokens)
