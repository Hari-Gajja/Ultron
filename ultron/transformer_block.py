"""Decoder block combining pre-LayerNorm causal attention and the CDFN."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from .attention import ManualCausalSelfAttention
from .cdfn import CognitiveDualPathFeedbackNetwork


class UltronBlock(nn.Module):
    """H = X + MHA(LayerNorm(X));  Y = CDFN(H)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        activation: str = "gelu",
        primary_ffn_hidden: int = 58,
        secondary_ffn_hidden: int = 24,
        refinement_hidden: int = 12,
        correction_hidden: int = 8,
        use_primary: bool = True,
        use_secondary: bool = True,
        use_refinement: bool = True,
        use_correction: bool = True,
        gate_mode: str = "adaptive",
        gate_fixed: float = 0.5,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attention = ManualCausalSelfAttention(d_model=d_model, n_heads=n_heads, bias=bias, dropout=dropout)
        self.cdfn = CognitiveDualPathFeedbackNetwork(
            d_model=d_model,
            primary_hidden=primary_ffn_hidden,
            secondary_hidden=secondary_ffn_hidden,
            refinement_hidden=refinement_hidden,
            correction_hidden=correction_hidden,
            bias=bias,
            activation=activation,
            dropout=dropout,
            use_primary=use_primary,
            use_secondary=use_secondary,
            use_refinement=use_refinement,
            use_correction=use_correction,
            gate_mode=gate_mode,
            gate_fixed=gate_fixed,
        )
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
        collect_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        need_weights = return_attn_weights or collect_diagnostics
        attn_out, attn_weights = self.attention(
            self.attn_norm(x), attention_mask=attention_mask, return_weights=need_weights
        )
        H = x + self.resid_dropout(attn_out)
        Y, diagnostics, internals = self.cdfn(H, collect_diagnostics=collect_diagnostics)
        diagnostics = dict(diagnostics) if collect_diagnostics else {}
        if collect_diagnostics:
            diagnostics["attention_entropy"] = self._attention_entropy(attn_weights, attention_mask)
        return Y, {
            "diagnostics": diagnostics,
            "attention_weights": attn_weights if return_attn_weights else None,
            "internals": internals,
        }

    @staticmethod
    def _attention_entropy(weights: Optional[torch.Tensor], attention_mask: Optional[torch.Tensor]) -> float:
        # Computed only when diagnostics requested. Recompute if weights absent.
        if weights is None:
            return 0.0
        w = weights.detach().clamp_min(1e-12)
        ent = -(w * w.log()).sum(dim=-1)
        return float(ent.mean().item())
