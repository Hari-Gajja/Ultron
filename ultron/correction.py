"""Residual correction network C = Wc2(GELU(Wc1(V)))."""
from __future__ import annotations

import torch
from torch import nn

from .feed_forward import FeedForwardNetwork


class CorrectionNetwork(nn.Module):
    """Produces a residual correction from concatenated [P, R] features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        bias: bool = True,
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.net = FeedForwardNetwork(in_dim, hidden_dim, out_dim, bias=bias, activation=activation, dropout=dropout)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.net(v)
