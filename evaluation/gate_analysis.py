"""Gate behavior diagnostics for ULTRON-CDFN."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ultron.utils import resolve_device


@torch.no_grad()
def analyze_gate(
    model,
    batch: Dict[str, torch.Tensor],
    tokenizer=None,
    device: str = "auto",
    n_bins: int = 20,
) -> Dict[str, Any]:
    if model.__class__.__name__ != "ULTRONCDFN":
        return {"status": "not_applicable", "reason": "gate analysis applies to ULTRON-CDFN models"}
    dev = resolve_device(device)
    model.to(dev)
    model.eval()
    b = {k: v.to(dev) for k, v in batch.items()}
    accepts = getattr(model, "forward_accepts_attention_mask", True)
    out = model(b["input_ids"], attention_mask=b.get("attention_mask"), return_dict=True, collect_diagnostics=True) if accepts else model(b["input_ids"], return_dict=True, collect_diagnostics=True)
    gate = out.get("gate_values")
    diag = out.get("diagnostics", {})
    has_gate_module = any("gate" in name and "proj" in name for name, _ in model.named_parameters())
    cfg = getattr(model, "config", None)
    mode = getattr(cfg, "gate_mode", "unknown") if cfg is not None else "unknown"
    if gate is None or mode != "adaptive":
        res: Dict[str, Any] = {
            "status": "inactive",
            "gate_mode": mode,
            "reason": "adaptive gate is disabled or fixed in this ablation; no learned gate parameters exist",
            "gate_parameters_present": bool(has_gate_module),
            "diagnostics": diag,
        }
        if gate is not None:
            g_const = gate.detach().float().cpu()
            res["constant_gate_values"] = {
                "mean": float(g_const.mean().item()),
                "std": float(g_const.std().item()),
                "min": float(g_const.min().item()),
                "max": float(g_const.max().item()),
            }
        return res
    g = gate.detach().float().cpu()
    if g.ndim == 3 and g.shape[-1] == 1:
        g = g.squeeze(-1)
    if g.ndim != 2:
        raise ValueError(f"Unexpected gate shape: {tuple(g.shape)}")
    mask = b.get("attention_mask")
    if mask is not None:
        valid = mask.detach().cpu().bool()
    else:
        valid = torch.ones_like(g, dtype=torch.bool)
    vals = g[valid].numpy().astype(np.float64)
    if vals.size == 0:
        return {"status": "empty", "reason": "no valid tokens"}
    qs = np.quantile(vals, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).tolist()
    hist_counts, hist_edges = np.histogram(vals, bins=int(n_bins), range=(0.0, 1.0))
    sat_low = float((vals < 0.05).mean())
    sat_high = float((vals > 0.95).mean())
    # Per-position mean over valid rows.
    valid_f = valid.float()
    denom = valid_f.sum(dim=0).clamp_min(1.0)
    pos_mean = ((g * valid_f).sum(dim=0) / denom).tolist()
    pos_count = valid_f.sum(dim=0).to(torch.int64).tolist()
    # Per-token gate summary for frequent tokens.
    per_token: List[Dict[str, Any]] = []
    token_field = "input_ids"
    if token_field in b:
        ids = b[token_field].detach().cpu()
        for tid in torch.unique(ids[valid]).tolist():
            sel = valid & (ids == int(tid))
            n_tok = int(sel.sum().item())
            if n_tok < max(10, int(0.002 * vals.size)):
                continue
            tv = g[sel].numpy()
            tok_str = tokenizer.id_to_token[int(tid)] if tokenizer is not None and int(tid) < len(tokenizer.id_to_token) else str(int(tid))
            per_token.append(
                {
                    "token_id": int(tid),
                    "token": tok_str,
                    "count": n_tok,
                    "gate_mean": float(tv.mean()),
                    "gate_std": float(tv.std()),
                }
            )
        per_token.sort(key=lambda x: -x["count"])
        per_token = per_token[:20]
    seq_means = ((g * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)).tolist()
    return {
        "status": "ok",
        "gate_parameters_present": bool(has_gate_module),
        "valid_tokens": int(vals.size),
        "shape": list(g.shape),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "quantiles": {
            "0": qs[0], "1": qs[1], "5": qs[2], "25": qs[3], "50": qs[4],
            "75": qs[5], "95": qs[6], "99": qs[7], "100": qs[8],
        },
        "saturation_lt_0.05": sat_low,
        "saturation_gt_0.95": sat_high,
        "saturation_total": sat_low + sat_high,
        "below_0.1": float((vals < 0.1).mean()),
        "above_0.9": float((vals > 0.9).mean()),
        "histogram": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
        "per_position_mean": pos_mean,
        "per_position_valid_count": pos_count,
        "per_sequence_mean_distribution": {
            "mean": float(np.mean(seq_means)),
            "std": float(np.std(seq_means)),
            "min": float(np.min(seq_means)),
            "max": float(np.max(seq_means)),
        },
        "per_token": per_token,
        "forward_diagnostics": diag,
    }
