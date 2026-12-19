"""Adaptive token-level gate G = sigmoid(Wg(Z) + bg)."""
from __future__ import annotations

import torch
from torch import nn


class AdaptiveGate(nn.Module):
    """Maps concatenated [h, P, Q] features to one gate value per token."""

    def __init__(self, in_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.proj = nn.Linear(self.in_dim, 1, bias=bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # [B, T, in_dim] -> [B, T, 1], values strictly in (0, 1)
        return torch.sigmoid(self.proj(z))
