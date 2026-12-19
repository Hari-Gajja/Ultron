"""Deterministic random initialization for ULTRON-CDFN (no pretrained weights).

The fixed sinusoidal positional encoding has unit-scale amplitude, so token
embeddings initialized at the GPT-2-style 0.02 std would be two orders of
magnitude smaller than the positional signal.  At the ~10k-parameter budget
that places optimization in a unigram saddle point (empirically observed as a
loss plateau at the training-set unigram entropy).  We instead use
Xavier-normal hidden linear weights, unit-scale-group token embeddings
(default std 0.2 for d_model=24), GPT-2-style residual-output scaling by
1/sqrt(2), zero biases and default LayerNorm affine parameters.  All weights
are drawn from scratch; no pretrained parameters are ever loaded.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn

RESIDUAL_OUTPUT_SUFFIXES = ("o_proj", "fc2")
SUPPORTED_LINEAR_INITS = ("xavier_normal", "xavier_uniform", "kaiming_normal")


def _standard_deviation(tensor: torch.Tensor) -> float:
    return float(tensor.detach().double().std(unbiased=False).item())


@torch.no_grad()
def initialize_weights(
    model: nn.Module,
    embedding_std: float = 0.2,
    linear_init: str = "xavier_normal",
    residual_scale: float = 1.0 / math.sqrt(2.0),
) -> nn.Module:
    """Initialize every submodule from scratch in a single deterministic pass.

    - Token embeddings: N(0, embedding_std^2)
    - Linear weights: Xavier-normal / Xavier-uniform / Kaiming-normal (GELU)
    - Residual output projections (attention ``o_proj`` and all CDFN ``fc2``
      output layers): scaled by ``residual_scale`` (GPT-2 residual scaling)
    - Biases: zero; LayerNorm gains: one, biases: zero
    """
    linear_init = str(linear_init).lower()
    if linear_init not in SUPPORTED_LINEAR_INITS:
        raise ValueError(f"Unsupported linear_init: {linear_init}")
    if embedding_std <= 0 or residual_scale <= 0:
        raise ValueError("embedding_std and residual_scale must be positive")

    seen = set()
    for name, module in model.named_modules():
        if id(module) in seen:
            continue
        seen.add(id(module))
        if isinstance(module, nn.Linear):
            if linear_init == "xavier_normal":
                nn.init.xavier_normal_(module.weight)
            elif linear_init == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            else:
                nn.init.kaiming_normal_(module.weight, nonlinearity="gelu")
            if residual_scale != 1.0:
                is_residual_output = name.endswith(RESIDUAL_OUTPUT_SUFFIXES) or (
                    name.split(".")[-1] in RESIDUAL_OUTPUT_SUFFIXES
                )
                if is_residual_output:
                    module.weight.mul_(residual_scale)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=float(embedding_std))
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model


def residual_scaled_std(n_layers: int, base_std: float = 0.2) -> float:
    """Residual projection std used for GPT-2-style depth scaling."""
    return base_std / math.sqrt(max(1, 2 * n_layers))
