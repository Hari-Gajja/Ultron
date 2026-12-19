"""Representation refinement network R = Wr2(GELU(Wr1(U)))."""
from __future__ import annotations

import torch
from torch import nn

from .feed_forward import FeedForwardNetwork


class RefinementNetwork(nn.Module):
    """Refines concatenated [h, P, Q] interactions into a d_model vector."""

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

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)
