"""Single next-token cross-entropy objective and perplexity utilities."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> Tuple[torch.Tensor, dict]:
    """Cross-entropy over next-token positions selected by ``loss_mask``.

    This is the *only* loss used for training (no auxiliary losses).  The
    returned dict reports supervised token count and per-token loss sums so
    callers can perform exact token-weighted aggregation.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be [B, T, V], got {tuple(logits.shape)}")
    if targets.ndim != 2 or targets.shape != logits.shape[:2]:
        raise ValueError(f"targets must be [B, T] matching logits, got {tuple(targets.shape)}")
    b, t, v = logits.shape
    if loss_mask is None:
        mask = targets.ne(ignore_index)
    else:
        if loss_mask.shape != targets.shape:
            raise ValueError(f"loss_mask shape {tuple(loss_mask.shape)} != targets {tuple(targets.shape)}")
        mask = loss_mask.to(dtype=torch.bool) & targets.ne(ignore_index)
    flat_logits = logits.reshape(b * t, v)
    flat_targets = targets.reshape(b * t).clone()
    flat_targets[~mask.reshape(-1)] = ignore_index
    per_token = F.cross_entropy(flat_logits.float(), flat_targets, ignore_index=ignore_index, reduction="none")
    valid = mask.reshape(-1)
    n_tokens = valid.sum()
    loss_sum = per_token.sum()
    if reduction == "none":
        loss = per_token.reshape(b, t)
    elif reduction == "sum":
        loss = loss_sum
    elif reduction == "mean":
        loss = loss_sum / n_tokens.clamp_min(1)
    else:
        raise ValueError(f"Unknown reduction: {reduction}")
    stats = {
        "loss_sum": loss_sum.detach(),
        "n_tokens": n_tokens.detach(),
        "reduction": reduction,
    }
    return loss, stats


def perplexity_from_loss(loss: float | torch.Tensor) -> float:
    value = float(loss.item()) if isinstance(loss, torch.Tensor) else float(loss)
    if not math.isfinite(value):
        return float("inf")
    # Clamp only to avoid overflow in the exponential; the reported loss is unmodified.
    return float(math.exp(min(value, 80.0)))
