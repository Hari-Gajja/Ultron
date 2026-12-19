"""Gradient-flow analysis: per-component gradient norms on a representative batch."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch

from training.loss import masked_cross_entropy
from ultron.utils import resolve_device


def _ultron_group(name: str) -> str:
    if name.startswith("embed."):
        return "Token embeddings (tied output projection)"
    if ".attention." in name or name.startswith("attention."):
        return "Attention projections (Q, K, V, O)"
    if "norm" in name.lower():
        return "LayerNorm modules"
    if ".cdfn.primary." in name or name.startswith("primary."):
        return "Primary FFN"
    if ".cdfn.secondary." in name or name.startswith("secondary."):
        return "Independent feature network (Q)"
    if ".cdfn.refinement." in name or name.startswith("refinement."):
        return "Refinement network (R)"
    if ".cdfn.correction." in name or name.startswith("correction."):
        return "Correction network (C)"
    if ".cdfn.gate." in name or name.startswith("gate."):
        return "Adaptive gate (G)"
    if name.startswith("output_projection."):
        return "Untied output projection"
    return "Other"


def _generic_group(name: str) -> str:
    low = name.lower()
    if "wte" in low or "embed" in low:
        return "Token embeddings"
    if "wpe" in low or "pos" in low:
        return "Positional embeddings"
    if "attn" in low or "attention" in low:
        return "Attention / recurrent input projections"
    if "ln_" in low or "norm" in low:
        return "LayerNorm modules"
    if "mlp" in low or "ffn" in low or "c_fc" in low:
        return "FFN"
    if "lm_head" in low or "head" in low or "output" in low:
        return "Output projection"
    if "rnn" in low or "lstm" in low or "gru" in low:
        return "Recurrent cell"
    return "Other"


def analyze_gradients(
    model,
    batch: Dict[str, torch.Tensor],
    device: str = "auto",
    is_ultron: Optional[bool] = None,
) -> Dict[str, Any]:
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()  # dropout-free deterministic analysis; gradients still flow
    b = {k: v.to(dev) for k, v in batch.items()}
    model.zero_grad(set_to_none=True)
    out = model(b["input_ids"], attention_mask=b.get("attention_mask")) if getattr(model, "forward_accepts_attention_mask", True) else model(b["input_ids"])
    logits = out["logits"] if isinstance(out, dict) else out
    loss, stats = masked_cross_entropy(logits, b["targets"], b.get("loss_mask"))
    loss.backward()
    if is_ultron is None:
        is_ultron = model.__class__.__name__ == "ULTRONCDFN"
    group_fn = _ultron_group if is_ultron else _generic_group
    groups: Dict[str, Dict[str, float]] = {}
    total_sq = 0.0
    total_params = 0
    per_param: List[Dict[str, Any]] = []
    zero_grad_params = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        g = param.grad
        if g is None:
            g = torch.zeros_like(param)
        gd = g.detach().float()
        sq = float(gd.pow(2).sum().item())
        abs_sum = float(gd.abs().sum().item())
        numel = int(param.numel())
        total_sq += sq
        total_params += numel
        gnorm = math.sqrt(sq)
        if gnorm == 0.0:
            zero_grad_params += 1
        grp = group_fn(name)
        st = groups.setdefault(grp, {"params": 0, "grad_sq_sum": 0.0, "grad_abs_sum": 0.0, "grad_max_abs": 0.0, "params_zero_grad": 0})
        st["params"] += numel
        st["grad_sq_sum"] += sq
        st["grad_abs_sum"] += abs_sum
        st["grad_max_abs"] = max(st["grad_max_abs"], float(gd.abs().max().item()))
        if gnorm == 0.0:
            st["params_zero_grad"] += 1
        per_param.append({"name": name, "shape": list(param.shape), "parameters": numel, "grad_norm": gnorm, "grad_mean_abs": abs_sum / max(1, numel)})
    total_norm = math.sqrt(total_sq)
    group_rows: Dict[str, Dict[str, Any]] = {}
    for grp, st in groups.items():
        gn = math.sqrt(st["grad_sq_sum"])
        group_rows[grp] = {
            "parameters": int(st["params"]),
            "grad_norm": gn,
            "grad_mean_abs": st["grad_abs_sum"] / max(1, st["params"]),
            "grad_max_abs": st["grad_max_abs"],
            "relative_grad_share": (gn / total_norm) if total_norm else 0.0,
            "zero_grad_parameter_tensors": int(st["params_zero_grad"]),
        }
    per_param_sorted = sorted(per_param, key=lambda x: (-x["grad_norm"], x["name"]))
    result = {
        "loss": float(loss.detach().cpu().item()),
        "supervised_tokens": int(stats["n_tokens"].item()),
        "total_grad_norm_l2": total_norm,
        "trainable_parameters": total_params,
        "parameter_tensors": len(per_param),
        "zero_grad_parameter_tensors": zero_grad_params,
        "zero_grad_fraction_tensors": zero_grad_params / max(1, len(per_param)),
        "groups": group_rows,
        "top_parameters_by_grad_norm": per_param_sorted[:20],
        "batch_shape": [int(x) for x in b["input_ids"].shape],
    }
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    return result
