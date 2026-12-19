"""ULTRON core innovation: Cognitive Dual-Path Feedback Network (CDFN).

All enabled components participate in one computational graph and are trained
end-to-end by ordinary backpropagation through the single next-token loss.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .adaptive_gate import AdaptiveGate
from .correction import CorrectionNetwork
from .feed_forward import FeedForwardNetwork
from .refinement import RefinementNetwork


class CognitiveDualPathFeedbackNetwork(nn.Module):
    """Implements the CDFN subsystem.

    Full (A0) equations:
        h = LayerNorm(H)
        P = Wp2(GELU(Wp1(h)))              primary feed-forward pathway
        Q = Wq2(GELU(Wq1(h)))              independent feature pathway
        R = Wr2(GELU(Wr1([h; P; Q])))      refinement network
        C = Wc2(GELU(Wc1([P; R])))         residual correction network
        G = sigmoid(Wg([h; P; Q]) + bg)    adaptive token-level gate
        Y = H + P + G * (Q + R + C)        representation fusion (unnormalized H)

    Ablation switches conditionally instantiate modules; disabled modules
    contribute zero parameters and are omitted from the computation.
    """

    def __init__(
        self,
        d_model: int = 24,
        primary_hidden: int = 58,
        secondary_hidden: int = 24,
        refinement_hidden: int = 12,
        correction_hidden: int = 8,
        bias: bool = True,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_primary: bool = True,
        use_secondary: bool = True,
        use_refinement: bool = True,
        use_correction: bool = True,
        gate_mode: str = "adaptive",
        gate_fixed: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.use_primary = bool(use_primary)
        self.use_secondary = bool(use_secondary)
        self.use_refinement = bool(use_refinement)
        self.use_correction = bool(use_correction)
        self.gate_mode = str(gate_mode).lower()
        self.gate_fixed = float(gate_fixed)
        if self.gate_mode not in {"adaptive", "fixed", "off"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")

        self.norm = nn.LayerNorm(d_model)
        self.primary: Optional[FeedForwardNetwork] = None
        if self.use_primary:
            self.primary = FeedForwardNetwork(
                d_model, primary_hidden, d_model, bias=bias, activation=activation, dropout=dropout
            )
        self.secondary: Optional[FeedForwardNetwork] = None
        if self.use_secondary:
            self.secondary = FeedForwardNetwork(
                d_model, secondary_hidden, d_model, bias=bias, activation=activation, dropout=dropout
            )

        # Refinement input: [h, P (if enabled), Q (if enabled)]
        self._refine_in_dim = d_model + (d_model if self.use_primary else 0) + (d_model if self.use_secondary else 0)
        self.refinement: Optional[RefinementNetwork] = None
        if self.use_refinement:
            self.refinement = RefinementNetwork(
                self._refine_in_dim, refinement_hidden, d_model, bias=bias, activation=activation, dropout=dropout
            )

        # Correction input: [P (if enabled), R (if enabled)]
        self._correction_in_dim = (d_model if self.use_primary else 0) + (d_model if self.use_refinement else 0)
        self.correction: Optional[CorrectionNetwork] = None
        if self.use_correction:
            if self._correction_in_dim == 0:
                raise ValueError("Correction network requires primary or refinement output as input")
            self.correction = CorrectionNetwork(
                self._correction_in_dim, correction_hidden, d_model, bias=bias, activation=activation, dropout=dropout
            )

        has_secondary_path = any([self.use_secondary, self.use_refinement, self.use_correction])
        self._gate_in_dim = d_model + (d_model if self.use_primary else 0) + (d_model if self.use_secondary else 0)
        self.gate: Optional[AdaptiveGate] = None
        if self.gate_mode == "adaptive" and has_secondary_path:
            self.gate = AdaptiveGate(self._gate_in_dim, bias=bias)
        elif not has_secondary_path:
            # No secondary branch to gate: gate is inactive and not instantiated.
            self.gate_mode = "off"

    def forward(
        self,
        hidden_states: torch.Tensor,
        collect_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Optional[torch.Tensor]]]:
        """Compute CDFN and return (Y, diagnostics, internals)."""
        H = hidden_states
        h = self.norm(H)

        P: Optional[torch.Tensor] = self.primary(h) if self.primary is not None else None

        Q: Optional[torch.Tensor] = self.secondary(h) if self.secondary is not None else None

        R: Optional[torch.Tensor] = None
        if self.refinement is not None:
            refine_parts: List[torch.Tensor] = [h]
            if P is not None:
                refine_parts.append(P)
            if Q is not None:
                refine_parts.append(Q)
            U = torch.cat(refine_parts, dim=-1) if len(refine_parts) > 1 else h
            R = self.refinement(U)

        C: Optional[torch.Tensor] = None
        if self.correction is not None:
            correction_parts: List[torch.Tensor] = []
            if P is not None:
                correction_parts.append(P)
            if R is not None:
                correction_parts.append(R)
            V = torch.cat(correction_parts, dim=-1) if len(correction_parts) > 1 else correction_parts[0]
            C = self.correction(V)

        secondary_terms = [t for t in (Q, R, C) if t is not None]
        G: Optional[torch.Tensor] = None
        if secondary_terms:
            secondary_total = secondary_terms[0]
            for term in secondary_terms[1:]:
                secondary_total = secondary_total + term
            if self.gate is not None:
                gate_parts: List[torch.Tensor] = [h]
                if P is not None:
                    gate_parts.append(P)
                if Q is not None:
                    gate_parts.append(Q)
                Z = torch.cat(gate_parts, dim=-1) if len(gate_parts) > 1 else h
                G = self.gate(Z)
                Y = H + (P if P is not None else 0.0) + G * secondary_total
            elif self.gate_mode == "fixed":
                G = torch.full_like(H[..., :1], self.gate_fixed)
                Y = H + (P if P is not None else 0.0) + G * secondary_total
            else:
                Y = H + (P if P is not None else 0.0) + secondary_total
        else:
            Y = H + (P if P is not None else 0.0)

        diagnostics: Dict[str, Any] = {}
        if collect_diagnostics:
            def mean_norm(t: Optional[torch.Tensor]) -> float:
                if t is None:
                    return 0.0
                return float(t.detach().norm(dim=-1).mean().item())

            gate_mean = gate_var = gate_sat = 0.0
            if G is not None:
                gd = G.detach()
                gate_mean = float(gd.mean().item())
                gate_var = float(gd.var(unbiased=False).item())
                gate_sat = float(((gd < 0.05) | (gd > 0.95)).float().mean().item() * 100.0)
            cosine_ps = 0.0
            if P is not None and Q is not None:
                cosine_ps = float(
                    F.cosine_similarity(P.detach().reshape(-1, self.d_model), Q.detach().reshape(-1, self.d_model), dim=-1)
                    .mean()
                    .item()
                )
            representation_variance = float(H.detach().var(dim=-1, unbiased=False).mean().item())
            diagnostics = {
                "primary_norm": mean_norm(P),
                "secondary_norm": mean_norm(Q),
                "refinement_norm": mean_norm(R),
                "correction_norm": mean_norm(C),
                "hidden_norm": mean_norm(H),
                "gate_mean": gate_mean,
                "gate_var": gate_var,
                "gate_saturation_pct": gate_sat,
                "primary_secondary_cosine": cosine_ps,
                "representation_variance": representation_variance,
                "secondary_path_active": bool(secondary_terms),
            }

        internals: Dict[str, Optional[torch.Tensor]] = {
            "h": h,
            "primary": P,
            "secondary": Q,
            "refinement": R,
            "correction": C,
            "gate": G,
        }
        return Y, diagnostics, internals
