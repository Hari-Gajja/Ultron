"""Deterministic, non-trainable sinusoidal positional encoding."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Adds fixed sinusoidal positional encodings.

    PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
    PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))

    The table is stored as a buffer, so it contributes zero trainable
    parameters and is not modified by the optimizer.
    """

    def __init__(self, d_model: int, max_length: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_length = int(max_length)
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_length, d_model, dtype=torch.float32)
        position = torch.arange(0, max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.pe.size(1):
            raise ValueError(
                f"Sequence length {t} exceeds positional encoding length {self.pe.size(1)}"
            )
        return self.dropout(x + self.pe[:, :t, :].to(dtype=x.dtype, device=x.device))
