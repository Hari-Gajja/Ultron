"""nanoGPT adapter and secondary-baseline adapters + parameter matching search."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from ultron.utils import load_yaml, project_path, _git_commit

from .recurrent_baselines import RecurrentConfig, RecurrentLanguageModel


@dataclass
class NanoGPTConfig:
    vocab_size: int = 64
    block_size: int = 64
    n_layer: int = 1
    n_head: int = 4
    n_embd: int = 24
    dropout: float = 0.0
    bias: bool = False
    target_parameters: int = 10000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
            "dropout": self.dropout,
            "bias": self.bias,
            "target_parameters": self.target_parameters,
        }


def _load_official_nanogpt_module():
    path = project_path("external", "nanoGPT", "model.py")
    if not path.exists():
        raise FileNotFoundError(
            f"Official nanoGPT source missing at {path}; clone https://github.com/karpathy/nanoGPT into external/nanoGPT"
        )
    spec = importlib.util.spec_from_file_location("nanogpt_official_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class NanoGPTAdapter(nn.Module):
    """Thin wrapper around the unmodified official nanoGPT ``GPT`` class.

    nanoGPT's forward returns full logits only when ``targets`` is provided
    (otherwise it computes only the last-position logits for generation).  We
    pass a dummy target tensor to obtain full-sequence logits and ignore the
    baseline's internal loss; the project's single shared masked loss is used.
    """

    forward_accepts_attention_mask = False

    def __init__(self, config: NanoGPTConfig) -> None:
        super().__init__()
        self.config = config
        mod = _load_official_nanogpt_module()
        gpt_cfg = mod.GPTConfig(
            block_size=int(config.block_size),
            vocab_size=int(config.vocab_size),
            n_layer=int(config.n_layer),
            n_head=int(config.n_head),
            n_embd=int(config.n_embd),
            dropout=float(config.dropout),
            bias=bool(config.bias),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.gpt = mod.GPT(gpt_cfg)
        self.model_module_file = str(project_path("external", "nanoGPT", "model.py"))

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, return_dict: bool = False):
        logits, _ignored_loss = self.gpt(input_ids, targets=input_ids)
        if return_dict:
            return {"logits": logits}
        return logits


def nanogpt_parameter_count(vocab_size: int, block_size: int, n_layer: int, n_embd: int, bias: bool) -> int:
    """Exact analytic trainable parameter count of official nanoGPT GPT."""
    per_layer = 12 * n_embd * n_embd
    # nanoGPT's custom LayerNorm has weight+bias only when bias=True.
    per_layer += (4 * n_embd) if bias else (2 * n_embd)
    if bias:
        per_layer += 9 * n_embd  # c_attn 3d + c_proj d + c_fc 4d + c_proj d
    # wte tied with lm_head, wpe learned positional embeddings, ln_f
    ln_f = 2 * n_embd if bias else n_embd
    return (
        vocab_size * n_embd
        + block_size * n_embd
        + ln_f
        + n_layer * per_layer
    )


def _choose_heads(n_embd: int) -> int:
    for h in (4, 3, 2, 6, 8, 1):
        if n_embd % h == 0:
            return h
    return 1


def nanogpt_search(
    vocab_size: int,
    block_size: int = 64,
    target_parameters: int = 10000,
    tolerance: float = 0.01,
) -> Dict[str, Any]:
    """Search official nanoGPT architecture space for the nearest parameter count."""
    cfg = load_yaml("configs/baseline_10k.yaml")
    search = cfg.get("nanogpt_search", {})
    n_layers = list(search.get("n_layer", [1, 2, 3, 4]))
    n_embds = list(search.get("n_embd", [8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]))
    biases = list(search.get("bias", [False, True]))
    candidates: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    for n_layer in n_layers:
        for n_embd in n_embds:
            for bias in biases:
                count = nanogpt_parameter_count(vocab_size, block_size, int(n_layer), int(n_embd), bool(bias))
                dev = (count - target_parameters) / target_parameters
                cand = {
                    "vocab_size": int(vocab_size),
                    "block_size": int(block_size),
                    "n_layer": int(n_layer),
                    "n_head": _choose_heads(int(n_embd)),
                    "n_embd": int(n_embd),
                    "dropout": 0.0,
                    "bias": bool(bias),
                    "exact_parameters": int(count),
                    "deviation_from_target": round(dev, 6),
                    "abs_deviation": abs(dev),
                    "within_tolerance": bool(abs(dev) <= tolerance),
                }
                candidates.append(cand)
                key = (abs(dev), int(count), int(n_layer), int(n_embd), bool(bias))
                if best is None or key < best["key"]:
                    best = {"key": key, **cand}
    assert best is not None
    best = {k: v for k, v in best.items() if k != "key"}
    # Verify the selected candidate by instantiating the official GPT exactly once.
    # Verification instantiation must not perturb the caller's RNG stream used
    # to initialize the real baseline model.
    with torch.random.fork_rng(devices=[]):
        model = NanoGPTAdapter(NanoGPTConfig(**{k: best[k] for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout", "bias")}))
        actual = model.num_trainable_parameters()
    if actual != best["exact_parameters"]:
        raise RuntimeError(
            f"nanoGPT parameter formula mismatch: formula={best['exact_parameters']} actual={actual}"
        )
    best["verified_actual_parameters"] = int(actual)
    best["verified"] = True
    best["target_parameters"] = int(target_parameters)
    best["tolerance"] = float(tolerance)
    best["search_space"] = {"n_layer": n_layers, "n_embd": n_embds, "bias": biases, "block_size": block_size}
    best["nanogpt_commit"] = _git_commit(project_path("external", "nanoGPT"))
    best["within_1pct_target"] = bool(abs(best["deviation_from_target"]) <= 0.01)
    best["meets_configured_tolerance"] = bool(abs(best["deviation_from_target"]) <= tolerance)
    return best


# ---------------------------------------------------------------------------
# ULTRON analytic parameter accounting and auto-tuning
# ---------------------------------------------------------------------------
def ultron_param_count_formula(cfg: Dict[str, Any]) -> int:
    """Exact trainable parameter count for the ULTRON-CDFN architecture."""
    V = int(cfg["vocab_size"])
    d = int(cfg["embedding_dimension"])
    blocks = int(cfg.get("transformer_blocks", 1))
    bias = bool(cfg.get("linear_bias", True))
    use_primary = bool(cfg.get("use_primary", True))
    use_secondary = bool(cfg.get("use_secondary", True))
    use_refinement = bool(cfg.get("use_refinement", True))
    use_correction = bool(cfg.get("use_correction", True))
    gate_mode = str(cfg.get("gate_mode", "adaptive")).lower()
    tie = bool(cfg.get("weight_tying", True))

    embed = V * d
    final_norm = 2 * d
    output_proj = 0 if tie else d * V + (V if cfg.get("output_projection_bias", False) else 0)

    def ffn(in_dim: int, hidden: int, bias: bool) -> int:
        w = in_dim * hidden + hidden * d
        b = (hidden + d) if bias else 0
        return w + b

    block_total = 0
    for _ in range(blocks):
        # attention norm + attention + cdfn norm
        attn_norm = 2 * d
        attn = 4 * d * d + (4 * d if bias else 0)
        cdfn_norm = 2 * d
        cdfn = 0
        if use_primary:
            cdfn += ffn(d, int(cfg["primary_ffn_hidden"]), bias)
        if use_secondary:
            cdfn += ffn(d, int(cfg["secondary_ffn_hidden"]), bias)
        if use_refinement:
            rin = d + (d if use_primary else 0) + (d if use_secondary else 0)
            cdfn += ffn(rin, int(cfg["refinement_hidden"]), bias)
        if use_correction:
            cin = (d if use_primary else 0) + (d if use_refinement else 0)
            if cin == 0:
                raise ValueError("Correction network requires primary or refinement input")
            cdfn += ffn(cin, int(cfg["correction_hidden"]), bias)
        has_secondary_path = any([use_secondary, use_refinement, use_correction])
        if gate_mode == "adaptive" and has_secondary_path:
            gin = d + (d if use_primary else 0) + (d if use_secondary else 0)
            cdfn += gin * 1 + (1 if bias else 0)
        block_total += attn_norm + attn + cdfn_norm + cdfn
    return embed + final_norm + output_proj + block_total


def make_base_ultron_config_dict(
    vocab_size: int = 64,
    context_length: int = 64,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = load_yaml("configs/ultron_10k.yaml")
    keep = [
        "vocab_size",
        "context_length",
        "embedding_dimension",
        "attention_heads",
        "head_dimension",
        "transformer_blocks",
        "primary_ffn_hidden",
        "secondary_ffn_hidden",
        "refinement_hidden",
        "correction_hidden",
        "dropout",
        "activation",
        "normalization",
        "positional_encoding",
        "weight_tying",
        "linear_bias",
        "output_projection_bias",
        "use_primary",
        "use_secondary",
        "use_refinement",
        "use_correction",
        "gate_mode",
        "gate_fixed",
        "embedding_init_std",
        "linear_init",
        "residual_projection_scale",
        "target_parameters",
        "parameter_tolerance",
    ]
    out = {k: cfg[k] for k in keep if k in cfg}
    out["vocab_size"] = int(vocab_size)
    out["context_length"] = int(context_length)
    if overrides:
        for k, v in overrides.items():
            if k in {
                "vocab_size",
                "context_length",
                "embedding_dimension",
                "attention_heads",
                "head_dimension",
                "transformer_blocks",
                "primary_ffn_hidden",
                "secondary_ffn_hidden",
                "refinement_hidden",
                "correction_hidden",
                "dropout",
                "activation",
                "normalization",
                "positional_encoding",
                "weight_tying",
                "linear_bias",
                "output_projection_bias",
                "use_primary",
                "use_secondary",
                "use_refinement",
                "use_correction",
                "gate_mode",
                "gate_fixed",
                "embedding_init_std",
                "linear_init",
                "residual_projection_scale",
                "pad_token_id",
                "target_parameters",
                "parameter_tolerance",
            }:
                out[k] = v
    return out


def _generate_deltas(n_dims: int, l1: int):
    """Yield tuples of integer deltas with sum(abs(delta)) == l1."""
    if n_dims == 1:
        for sign in ((1,) if l1 == 0 else (1, -1)):
            yield (sign * l1,)
        return
    for d0 in range(-l1, l1 + 1):
        for rest in _generate_deltas(n_dims - 1, l1 - abs(d0)):
            yield (d0,) + rest


def tune_ultron_config(
    base: Dict[str, Any],
    parameter_matched: bool = True,
    target_parameters: Optional[int] = None,
    tolerance: Optional[float] = None,
    fixed_hidden: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Auto-tune integer hidden dimensions to the ~10k target.

    Disabled pathways have no parameters and are not tuned.  If the default
    configuration is already within tolerance it is kept unchanged.  Otherwise
    deltas are enumerated by increasing L1 distance from the defaults and the
    first L1 level containing a within-tolerance configuration is used; ties
    are broken by smallest absolute parameter error and then deterministically.
    """
    cfg = dict(base)
    target = int(target_parameters if target_parameters is not None else cfg.get("target_parameters", 10000))
    tol = float(tolerance if tolerance is not None else cfg.get("parameter_tolerance", 0.005))
    natural_cfg = dict(cfg)
    natural_count = ultron_param_count_formula(natural_cfg)
    record: Dict[str, Any] = {
        "natural_parameters": int(natural_count),
        "target_parameters": target,
        "tolerance": tol,
        "parameter_matched": bool(parameter_matched),
        "default_hidden": {
            "primary_ffn_hidden": int(cfg["primary_ffn_hidden"]),
            "secondary_ffn_hidden": int(cfg["secondary_ffn_hidden"]),
            "refinement_hidden": int(cfg["refinement_hidden"]),
            "correction_hidden": int(cfg["correction_hidden"]),
        },
    }
    if not parameter_matched:
        record.update(
            {
                "tuned": False,
                "hidden": dict(record["default_hidden"]),
                "final_parameters": int(natural_count),
                "deviation_from_target": round((natural_count - target) / target, 6),
                "within_tolerance": bool(abs(natural_count - target) / target <= tol),
                "l1_hidden_change": 0,
            }
        )
        return {"config": natural_cfg, **record}

    fixed_set = set(fixed_hidden or [])
    # Which hidden dims contribute to the parameter count and are free to tune?
    active_names: List[str] = []
    if bool(cfg.get("use_primary", True)) and "primary_ffn_hidden" not in fixed_set:
        active_names.append("primary_ffn_hidden")
    if bool(cfg.get("use_secondary", True)) and "secondary_ffn_hidden" not in fixed_set:
        active_names.append("secondary_ffn_hidden")
    if bool(cfg.get("use_refinement", True)) and "refinement_hidden" not in fixed_set:
        active_names.append("refinement_hidden")
    if bool(cfg.get("use_correction", True)) and "correction_hidden" not in fixed_set:
        active_names.append("correction_hidden")
    if fixed_set:
        record["fixed_hidden"] = sorted(fixed_set)
        record["tunable_hidden"] = list(active_names)

    default_vals = [int(cfg[n]) for n in active_names]
    base_no_hidden = dict(cfg)
    for n in active_names:
        base_no_hidden[n] = 0  # linear contribution -> 0
    # Count computed with hidden zero: parameters linear in hidden dims.
    constant = ultron_param_count_formula(base_no_hidden)
    coeffs = []
    for i, n in enumerate(active_names):
        probe = dict(base_no_hidden)
        probe[n] = 1
        coeffs.append(ultron_param_count_formula(probe) - constant)
    # coefficient for dims that are inactive is not needed; they stay default.

    def total_for(deltas: Tuple[int, ...]) -> int:
        return int(constant + sum(c * (v + d) for c, v, d in zip(coeffs, default_vals, deltas)))

    low_abs = target * (1.0 - tol)
    high_abs = target * (1.0 + tol)
    best_within: Optional[Tuple[Tuple[int, int, Tuple[int, ...]], Tuple[int, ...], int]] = None
    best_any: Optional[Tuple[Tuple[int, Tuple[int, ...]], Tuple[int, ...], int]] = None
    max_l1 = 80
    found_at: Optional[int] = None
    for l1 in range(0, max_l1 + 1):
        if found_at is not None and l1 > found_at:
            break
        for deltas in _generate_deltas(len(active_names), l1):
            new_vals = [v + d for v, d in zip(default_vals, deltas)]
            if any(v < 1 for v in new_vals):
                continue
            tot = total_for(deltas)
            err = abs(tot - target)
            if best_any is None or (err, l1, deltas) < best_any[0]:
                best_any = ((err, l1, deltas), deltas, tot)
            if low_abs <= tot <= high_abs:
                key = (l1, err, tuple(deltas))
                if best_within is None or key < best_within[0]:
                    best_within = (key, deltas, tot)
                found_at = l1 if found_at is None else min(found_at, l1)
    if best_within is not None:
        _, deltas, tot = best_within
        used = "within_tolerance"
    else:
        assert best_any is not None, "No hidden-dimension candidates were enumerated"
        _, deltas, tot = best_any
        used = "closest_available_outside_tolerance"
    tuned = dict(cfg)
    for n, v, d in zip(active_names, default_vals, deltas):
        tuned[n] = int(v + d)
    record.update(
        {
            "tuned": bool(tuple(deltas) != tuple(0 for _ in deltas)),
            "hidden": {
                "primary_ffn_hidden": int(tuned["primary_ffn_hidden"]),
                "secondary_ffn_hidden": int(tuned["secondary_ffn_hidden"]),
                "refinement_hidden": int(tuned["refinement_hidden"]),
                "correction_hidden": int(tuned["correction_hidden"]),
            },
            "final_parameters": int(tot),
            "deviation_from_target": round((tot - target) / target, 6),
            "within_tolerance": bool(low_abs <= tot <= high_abs),
            "selection": used,
            "l1_hidden_change": int(sum(abs(d) for d in deltas)),
            "hidden_deltas": {n: int(d) for n, d in zip(active_names, deltas)},
            "active_hidden_terms": {
                "coefficients": {n: int(c) for n, c in zip(active_names, coeffs)},
                "constant_parameters": int(constant),
            },
        }
    )
    return {"config": tuned, **record}


def build_ultron_config_dict(
    vocab_size: int,
    context_length: int = 64,
    overrides: Optional[Dict[str, Any]] = None,
    parameter_matched: bool = True,
    target_parameters: int = 10000,
    tolerance: float = 0.005,
    fixed_hidden: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (resolved UltronConfig dict, tuning record)."""
    base = make_base_ultron_config_dict(vocab_size, context_length, overrides)
    tuned = tune_ultron_config(
        base,
        parameter_matched=parameter_matched,
        target_parameters=target_parameters,
        tolerance=tolerance,
        fixed_hidden=fixed_hidden,
    )
    return tuned["config"], tuned


def build_ultron_model(
    vocab_size: int,
    context_length: int = 64,
    overrides: Optional[Dict[str, Any]] = None,
    parameter_matched: bool = True,
    target_parameters: int = 10000,
    tolerance: float = 0.005,
    fixed_hidden: Optional[Sequence[str]] = None,
):
    from ultron.model import ULTRONCDFN, UltronConfig

    cfg_dict, rec = build_ultron_config_dict(
        vocab_size, context_length, overrides, parameter_matched, target_parameters, tolerance, fixed_hidden
    )
    model = ULTRONCDFN(UltronConfig.from_dict(cfg_dict))
    actual = model.num_trainable_parameters()
    formula = ultron_param_count_formula(cfg_dict)
    if actual != formula:
        raise RuntimeError(f"ULTRON parameter formula mismatch: formula={formula} actual={actual} config={cfg_dict}")
    rec["verified_actual_parameters"] = int(actual)
    return model, rec


# ---------------------------------------------------------------------------
# Recurrent baseline search
# ---------------------------------------------------------------------------
def _recurrent_parameter_count(vocab_size: int, emb: int, hidden: int, cell: str, layers: int = 1, out_bias: bool = True) -> int:
    emb_p = vocab_size * emb
    if cell == "lstm":
        rec_p = layers * (4 * hidden * (emb if layers == 1 else hidden) + 4 * hidden * hidden + 8 * hidden)
        # layer 0 input emb; subsequent layers input hidden
        rec_p = 4 * hidden * emb + 4 * hidden * hidden + 8 * hidden
        for _ in range(layers - 1):
            rec_p += 4 * hidden * hidden + 4 * hidden * hidden + 8 * hidden
    elif cell == "gru":
        # PyTorch GRU has 3 gates; bias has 3*hidden + 3*hidden (ih + hh)
        rec_p = 3 * hidden * emb + 3 * hidden * hidden + 6 * hidden
        for _ in range(layers - 1):
            rec_p += 3 * hidden * hidden + 3 * hidden * hidden + 6 * hidden
    else:  # rnn
        rec_p = hidden * emb + hidden * hidden + 2 * hidden
        for _ in range(layers - 1):
            rec_p += hidden * hidden + hidden * hidden + 2 * hidden
    head_p = hidden * vocab_size + (vocab_size if out_bias else 0)
    return emb_p + rec_p + head_p


def recurrent_search(
    vocab_size: int,
    cell: str,
    context_length: int = 64,
    target_parameters: int = 10000,
    tolerance: float = 0.01,
) -> Dict[str, Any]:
    cfg = load_yaml("configs/baseline_10k.yaml")
    search = cfg.get("recurrent_search", {})
    emb_dims = list(search.get("embedding_dim", [4, 6, 8, 10, 12, 16, 20, 24]))
    hidden_dims = list(search.get("hidden_dim", [8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]))
    layers = int(search.get("num_layers", 1))
    out_bias = bool(search.get("output_bias", True))
    best: Optional[Dict[str, Any]] = None
    for emb in emb_dims:
        for hidden in hidden_dims:
            count = _recurrent_parameter_count(vocab_size, int(emb), int(hidden), cell, layers, out_bias)
            dev = (count - target_parameters) / target_parameters
            cand = {
                "cell": cell,
                "vocab_size": int(vocab_size),
                "embedding_dim": int(emb),
                "hidden_dim": int(hidden),
                "num_layers": layers,
                "dropout": 0.0,
                "output_bias": out_bias,
                "context_length": int(context_length),
                "exact_parameters": int(count),
                "deviation_from_target": round(dev, 6),
                "within_tolerance": bool(abs(dev) <= tolerance),
            }
            key = (abs(dev), int(count), int(emb), int(hidden))
            if best is None or key < best[0]:
                best = (key, cand)
    assert best is not None
    cand = best[1]
    with torch.random.fork_rng(devices=[]):
        model = RecurrentLanguageModel(RecurrentConfig(**{k: cand[k] for k in ("cell", "vocab_size", "embedding_dim", "hidden_dim", "num_layers", "dropout", "output_bias", "context_length")}))
        actual = model.num_trainable_parameters()
    if actual != cand["exact_parameters"]:
        raise RuntimeError(f"Recurrent parameter formula mismatch: formula={cand['exact_parameters']} actual={actual} cell={cell}")
    cand["verified_actual_parameters"] = int(actual)
    cand["verified"] = True
    cand["target_parameters"] = int(target_parameters)
    cand["tolerance"] = float(tolerance)
    return cand


def run_parameter_matching(write: bool = True) -> Dict[str, Any]:
    """Compute parameter-matched configs for all dataset vocabularies and report."""
    from ultron.utils import atomic_write_json, atomic_write_text, load_json

    tok_manifest = load_json("datasets/manifests/tokenizer_manifest.json", default={}) or {}
    vocab_by_name = {"default_vocab_64": 64}
    for ds, info in tok_manifest.items():
        if isinstance(info, dict) and info.get("vocab_size"):
            vocab_by_name[ds] = int(info["vocab_size"])
    # include all config vocab entries even if tokenizer manifest incomplete
    for ds, v in {"names": 30, "shakespeare": 69, "tinystories": 94, "arithmetic": 19, "sequences": 42, "logic": 17, "patterns": 42}.items():
        vocab_by_name.setdefault(ds, v)

    results: Dict[str, Any] = {
        "schema": "ultron-parameter-matching-v1",
        "target_parameters": 10000,
        "nanogpt_target_tolerance": 0.01,
        "ultron_tolerance": 0.005,
        "entries": {},
        "default_ultron_param_count": 10015,
    }
    seen: Dict[int, Dict[str, Any]] = {}
    for name, vocab in vocab_by_name.items():
        if vocab in seen:
            results["entries"][name] = {"vocab_size": vocab, "same_as": seen[vocab]["key"]}
            continue
        ultron_cfg, ultron_tune = build_ultron_config_dict(vocab, 64, None, parameter_matched=True, target_parameters=10000, tolerance=0.005)
        from ultron.model import ULTRONCDFN, UltronConfig

        um = ULTRONCDFN(UltronConfig.from_dict(ultron_cfg))
        actual = um.num_trainable_parameters()
        if actual != ultron_tune["final_parameters"]:
            raise RuntimeError(f"ULTRON actual {actual} != tuned {ultron_tune['final_parameters']} for vocab {vocab}")
        ultron_tune["verified_actual_parameters"] = actual
        ultron_tune["vocab_size"] = vocab
        ultron_tune["config"] = ultron_cfg
        ng = nanogpt_search(vocab, 64, 10000, 0.01)
        rec = {cell: recurrent_search(vocab, cell, 64, 10000, 0.01) for cell in ("lstm", "gru", "rnn")}
        entry = {
            "key": name,
            "vocab_size": vocab,
            "ultron": ultron_tune,
            "nanogpt": ng,
            "recurrent": rec,
        }
        seen[vocab] = entry
        results["entries"][name] = entry
    if write:
        atomic_write_json("results/parameter_matching.json", results)
        atomic_write_json("experiments/resolved_configs.json", results)
        atomic_write_text("reports/parameter_accounting.md", _parameter_report(results))
    return results


def _parameter_report(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# ULTRON-CDFN Nano v0.1 Parameter Accounting and Baseline Matching\n")
    lines.append("All counts below were verified by instantiating the actual `nn.Module` classes.  "
                 "Target budget: **10,000 trainable parameters**; ULTRON tolerance: ±0.5%; "
                 "nanoGPT/recurrent matching tolerance: ±1% (nearest configuration is always reported).\n")
    lines.append("\n## Default ULTRON-CDFN (vocab 64, context 64)\n")
    from ultron.model import ULTRONCDFN, UltronConfig

    default_model = ULTRONCDFN(UltronConfig())
    total = default_model.num_trainable_parameters()
    lines.append(f"- **Exact trainable parameter count: {total:,}** (target 10,000; deviation {100*(total-10000)/10000:+.3f}%).\n")
    lines.append("\n| Component | Parameters | Share |\n|---|---:|---:|")
    for row in default_model.parameter_breakdown():
        lines.append(f"| {row['component']} | {row['parameters']:,} | {row['percentage']:.2f}% |")
    lines.append(f"| **Total** | **{total:,}** | **100.00%** |\n")
    lines.append("\n### Default parameter shapes\n")
    lines.append("| Parameter | Shape | Parameters |\n|---|---|---:|")
    for row in default_model.shape_summary():
        lines.append(f"| `{row['name']}` | {row['shape']} | {row['parameters']:,} |")

    lines.append("\n\n## Dataset-vocabulary matching\n")
    lines.append("When a tokenizer's native alphabet expands beyond the 64-token default budget, "
                 "integer hidden dimensions are auto-tuned to remain within ±0.5% of 10,000 parameters; "
                 "no characters are dropped.  The table records the natural (default-hidden) count, the "
                 "resolved tuned count, and the nearest official nanoGPT / recurrent baseline counts.\n")
    lines.append("| Dataset/Vocab | Vocab | ULTRON natural | ULTRON tuned (hidden P/Q/R/C) | ULTRON dev | nanoGPT nearest | nanoGPT dev | LSTM nearest | GRU nearest | RNN nearest |")
    lines.append("|---|---:|---:|---|---:|---|---:|---:|---:|---:|")
    for name, entry in results["entries"].items():
        if "same_as" in entry:
            continue
        vocab = entry["vocab_size"]
        u = entry["ultron"]
        h = u["hidden"]
        ng = entry["nanogpt"]
        rec = entry["recurrent"]
        lines.append(
            f"| {name} | {vocab} | {u['natural_parameters']:,} | {u['final_parameters']:,} "
            f"({h['primary_ffn_hidden']}/{h['secondary_ffn_hidden']}/{h['refinement_hidden']}/{h['correction_hidden']}) | "
            f"{u['deviation_from_target']*100:+.2f}% | "
            f"L{ng['n_layer']} D{ng['n_embd']} H{ng['n_head']} bias={ng['bias']} = {ng['verified_actual_parameters']:,} | "
            f"{ng['deviation_from_target']*100:+.2f}% | "
            f"{rec['lstm']['verified_actual_parameters']:,} ({rec['lstm']['deviation_from_target']*100:+.2f}%) | "
            f"{rec['gru']['verified_actual_parameters']:,} ({rec['gru']['deviation_from_target']*100:+.2f}%) | "
            f"{rec['rnn']['verified_actual_parameters']:,} ({rec['rnn']['deviation_from_target']*100:+.2f}%) |"
        )
    lines.append("\n### Notes on matching honesty\n")
    ng0 = results["entries"].get("default_vocab_64", {}).get("nanogpt")
    if ng0:
        dev0 = float(ng0["deviation_from_target"])
        within = abs(dev0) <= 0.01
        lines.append(
            f"- For vocab 64/context 64, the nearest valid official nanoGPT configuration under the declared search grid "
            f"is `n_layer={ng0['n_layer']}, n_head={ng0['n_head']}, n_embd={ng0['n_embd']}, bias={ng0['bias']}` "
            f"with **{ng0['verified_actual_parameters']:,} trainable parameters** "
            f"({dev0*100:+.2f}% versus 10,000), which is {'within' if within else 'outside'} the configured ±1% tolerance. "
            "nanoGPT includes learned positional embeddings (context × d) and tied input/output embeddings, so the grid "
            "may not contain a width within ±1% for every vocabulary; the exact nearest configuration is always reported."
        )
    fail = []
    for name, entry in results["entries"].items():
        if "same_as" in entry:
            continue
        ng = entry.get("nanogpt") or {}
        if abs(float(ng.get("deviation_from_target", 0.0))) > 0.01:
            fail.append(f"`{name}` ({int(ng['verified_actual_parameters']):,}, {float(ng['deviation_from_target'])*100:+.2f}%)")
    if fail:
        lines.append("- nanoGPT entries outside ±1%: " + ", ".join(fail) + " (see table above).")
    else:
        lines.append("- Every nearest nanoGPT entry is within the configured ±1% tolerance.")
    lines.append("- Official nanoGPT source was cloned unmodified from https://github.com/karpathy/nanoGPT; "
                 f"commit `{ng0.get('nanogpt_commit') if ng0 else 'unknown'}` (MIT license).")
    lines.append("- The odd-looking tuned hidden dimensions for some vocabularies are a direct consequence of "
                 "integer parameter matching; the natural-default counts are reported alongside so readers can judge capacity differences.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    r = run_parameter_matching()
    print({k: (v.get("vocab_size"), v.get("ultron", {}).get("final_parameters")) for k, v in r["entries"].items()})
