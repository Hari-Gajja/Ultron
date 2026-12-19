"""Manual multi-head causal self-attention implemented with PyTorch tensors.

This module uses explicit Q/K/V/O linear projections, manual score
computation, an explicit causal mask and softmax (no library attention layer
and no fused attention kernel).
"""
from __future__ import annotations

from typing import Optional, Tuple

import math
import torch
from torch import nn


class ManualCausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with explicit Q, K, V and O projections.

    Q = X Wq, K = X Wk, V = X Wv
    scores = Q K^T / sqrt(d_head), masked to the lower triangle
    weights = softmax(scores) (numerically stable PyTorch softmax)
    output = W_o(concat_h(weights V))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        bias: bool = True,
        dropout: float = 0.0,
        head_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim if head_dim is not None else d_model // n_heads)
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads ({n_heads}) * head_dim ({self.head_dim}) must equal d_model ({d_model})"
            )
        self.dropout_p = float(dropout)
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(self.dropout_p)
        self.resid_dropout = nn.Dropout(self.dropout_p)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: [B, T, D]
            attention_mask: optional [B, T] with 1 for valid tokens and 0 for pad.
            return_weights: also return attention probabilities [B, H, T, T].
        """
        b, t, _ = x.shape
        device = x.device
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
        # allowed[q, k] = k <= q  (lower triangular including diagonal)
        causal_allowed = torch.ones((t, t), dtype=torch.bool, device=device).tril()
        allowed = causal_allowed.view(1, 1, t, t).expand(b, self.n_heads, t, t).clone()
        if attention_mask is not None:
            if attention_mask.shape != (b, t):
                raise ValueError(f"attention_mask must have shape {(b, t)}, got {tuple(attention_mask.shape)}")
            key_valid = attention_mask.to(device=device, dtype=torch.bool).view(b, 1, 1, t)
            key_allowed = allowed & key_valid
            # For an all-padded query row, allow only its own diagonal key so
            # softmax stays finite. Valid rows are unaffected by this fallback.
            has_any_key = key_allowed.any(dim=-1, keepdim=True)
            diagonal = torch.eye(t, dtype=torch.bool, device=device).view(1, 1, t, t)
            allowed = key_allowed | (diagonal & ~has_any_key)
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights_dropped = self.attn_dropout(weights)
        context = torch.matmul(weights_dropped, v)  # [B, H, T, Dh]
        context = context.transpose(1, 2).contiguous().view(b, t, self.d_model)
        out = self.resid_dropout(self.o_proj(context))
        if return_weights:
            return out, weights
        return out, None
