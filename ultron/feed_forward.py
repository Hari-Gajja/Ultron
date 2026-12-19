"""Manual feed-forward network: FFN(x) = W2(GELU(W1(x)))."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class FeedForwardNetwork(nn.Module):
    """Two-layer position-wise MLP with bias and GELU activation."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        bias: bool = True,
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.activation_name = activation.lower()
        self.fc1 = nn.Linear(self.d_in, self.d_hidden, bias=bias)
        self.fc2 = nn.Linear(self.d_hidden, self.d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "gelu":
            return F.gelu(x)
        if self.activation_name == "relu":
            return F.relu(x)
        if self.activation_name == "tanh":
            return torch.tanh(x)
        raise ValueError(f"Unsupported activation: {self.activation_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self._activate(self.fc1(x))))
