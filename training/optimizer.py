"""Single optimizer construction (AdamW) shared by all trainable models."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import nn


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    decay_1d: bool = False,
) -> torch.optim.AdamW:
    """Build the project's single AdamW optimizer.

    Standard GPT-style weight-decay grouping: biases and 1-D LayerNorm /
    normalization parameters are excluded from weight decay (the decayed group
    uses the configured ``weight_decay``); this follows nanoGPT's practice so
    all architectures are optimized identically.  Exactly one optimizer is
    created for the whole model (no auxiliary optimizers).
    """
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    seen = set()
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 or decay_1d:
            decay.append(param)
        else:
            no_decay.append(param)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(
        groups,
        lr=float(lr),
        betas=(float(betas[0]), float(betas[1])),
        eps=float(eps),
    )
    # Record grouping metadata for the report.
    optimizer.ultron_metadata = {  # type: ignore[attr-defined]
        "name": "AdamW",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": [float(betas[0]), float(betas[1])],
        "eps": float(eps),
        "decayed_parameters": int(sum(p.numel() for p in decay)),
        "no_decay_parameters": int(sum(p.numel() for p in no_decay)),
        "num_optimizers": 1,
    }
    return optimizer


def optimizer_summary(optimizer: torch.optim.Optimizer, model: Optional[nn.Module] = None) -> Dict[str, Any]:
    meta = dict(getattr(optimizer, "ultron_metadata", {}))
    meta["num_param_groups"] = len(optimizer.param_groups)
    meta["current_lr"] = float(optimizer.param_groups[0]["lr"])
    if model is not None:
        params = {id(p) for p in model.parameters() if p.requires_grad}
        opt_params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        meta["all_trainable_parameters_in_optimizer"] = params == opt_params
        meta["trainable_parameters"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return meta
