"""Ablation runner for variants A0-A6 (parameter-matched and natural capacity)."""
from __future__ import annotations

import csv
import time
from typing import Any, Dict, List, Optional

from data.preprocess import get_tokenizer
from ultron.utils import atomic_write_json, atomic_write_text, load_yaml, project_path

from .models import build_model_for_dataset
from .runner import ensure_parameter_matching, run_with_retry

# Fixed structural constraint for A6: primary FFN width stays 24; the other
# hidden widths absorb the parameter-matching adjustment.
FIXED_HIDDEN_BY_VARIANT = {
    "A6": ["primary_ffn_hidden"],
}


def _active_summary(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "use_primary": bool(cfg.get("use_primary", True)),
        "use_secondary": bool(cfg.get("use_secondary", True)),
        "use_refinement": bool(cfg.get("use_refinement", True)),
        "use_correction": bool(cfg.get("use_correction", True)),
        "gate_mode": str(cfg.get("gate_mode", "adaptive")),
        "gate_fixed": float(cfg.get("gate_fixed", 0.5)),
        "primary_ffn_hidden": int(cfg["primary_ffn_hidden"]),
        "secondary_ffn_hidden": int(cfg["secondary_ffn_hidden"]),
        "refinement_hidden": int(cfg["refinement_hidden"]),
        "correction_hidden": int(cfg["correction_hidden"]),
    }


def run_ablations(
    profile: str = "quick",
    dataset: str = "shakespeare",
    seed: int = 42,
    include_natural: bool = True,
    skip_existing: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    ensure_parameter_matching()
    exp_cfg = load_yaml("configs/experiments.yaml")
    variants = exp_cfg.get("ablations", {}).get("variants", {})
    tokenizer = get_tokenizer(dataset)
    vocab = int(tokenizer.vocab_size)
    rows: List[Dict[str, Any]] = []
    configs: Dict[str, Any] = {}
    for variant_id, spec in variants.items():
        flags = dict(spec.get("flags", {}))
        label = spec.get("label", variant_id)
        fixed_hidden = FIXED_HIDDEN_BY_VARIANT.get(variant_id)
        # Natural capacity (flags only, no hidden re-tuning)
        nat_model, nat_cfg, nat_rec = build_model_for_dataset(
            "ultron", vocab, 64, ablation_overrides=flags, parameter_matched=False, fixed_hidden=fixed_hidden
        )
        natural_count = int(nat_model.num_trainable_parameters())
        # Parameter-matched model
        mat_model, mat_cfg, mat_rec = build_model_for_dataset(
            "ultron", vocab, 64, ablation_overrides=flags, parameter_matched=True, fixed_hidden=fixed_hidden
        )
        matched_count = int(mat_model.num_trainable_parameters())
        configs[variant_id] = {
            "variant": variant_id,
            "label": label,
            "flags": flags,
            "fixed_hidden": fixed_hidden,
            "natural_config": nat_cfg.to_dict(),
            "natural_parameters": natural_count,
            "matched_config": mat_cfg.to_dict(),
            "matched_parameters": matched_count,
            "matched_tuning_record": mat_rec,
            "active_modules": _active_summary(mat_cfg.to_dict()),
        }
        modes = [("matched", True)] + ([("natural", False)] if include_natural else [])
        for mode_name, matched_flag in modes:
            run_id = f"ablation_{variant_id}_{mode_name}_{dataset}_seed{seed}"
            rec = run_with_retry(
                run_id=run_id,
                model_name="ultron",
                dataset=dataset,
                seed=seed,
                profile=profile,
                ablation_overrides=flags,
                fixed_hidden=fixed_hidden,
                parameter_matched=matched_flag,
                generate_examples=False,
                skip_existing=skip_existing,
                verbose=verbose,
            )
            ts = rec.get("train_summary") or {}
            ev = rec.get("evaluation") or {}
            test = (ev.get("splits") or {}).get("test", {})
            val = (ev.get("splits") or {}).get("validation", {})
            gate = ev.get("gate_analysis") or {}
            grad = ev.get("gradient_analysis") or {}
            cfg_used = rec.get("model_build", {}).get("model_config_resolved") or {}
            row = {
                "variant": variant_id,
                "label": label,
                "flags": flags,
                "capacity_mode": mode_name,
                "parameter_matched": bool(matched_flag),
                "run_id": run_id,
                "status": rec.get("status"),
                "trainable_parameters": rec.get("trainable_parameters"),
                "natural_parameters": natural_count,
                "matched_parameters": matched_count,
                "resolved_hidden": {
                    k: int(cfg_used[k])
                    for k in ("primary_ffn_hidden", "secondary_ffn_hidden", "refinement_hidden", "correction_hidden")
                    if k in cfg_used
                },
                "steps_completed": ts.get("steps_completed"),
                "tokens_seen": ts.get("tokens_seen"),
                "wall_time_seconds": ts.get("wall_time_seconds"),
                "tokens_per_second": ts.get("tokens_per_second"),
                "best_val_loss": ts.get("best_val_loss"),
                "val_loss": (val.get("perplexity") or {}).get("loss"),
                "val_perplexity": (val.get("perplexity") or {}).get("perplexity"),
                "test_loss": (test.get("perplexity") or {}).get("loss"),
                "test_perplexity": (test.get("perplexity") or {}).get("perplexity"),
                "test_next_token_accuracy": (test.get("perplexity") or {}).get("next_token_accuracy"),
                "test_exact_match_accuracy": (test.get("accuracy") or {}).get("exact_match_accuracy"),
                "gate_status": gate.get("status"),
                "gate_mean": gate.get("mean"),
                "gate_std": gate.get("std"),
                "gate_saturation_total": gate.get("saturation_total"),
                "gradient_total_grad_norm": grad.get("total_grad_norm_l2"),
                "checkpoint_path": rec.get("checkpoint_path"),
            }
            rows.append(row)
    out = {
        "schema": "ultron-ablation-results-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": dataset,
        "seed": seed,
        "profile": profile,
        "vocab_size": vocab,
        "note": "matched = integer hidden dims auto-tuned to ~10k after applying ablation flags; natural = flags only with default hidden dims (inactive modules not instantiated, so their parameters are not counted). A6 keeps primary_ffn_hidden=24 fixed and tunes only the other hidden dims.",
        "variants": configs,
        "rows": rows,
    }
    atomic_write_json("results/ablations.json", out)
    _write_csv(rows)
    atomic_write_text("reports/ablation_report.md", _markdown(out))
    return out


def _write_csv(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    flat_rows = []
    for r in rows:
        fr = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        fr["resolved_hidden"] = "/".join(str(r["resolved_hidden"].get(k)) for k in ("primary_ffn_hidden", "secondary_ffn_hidden", "refinement_hidden", "correction_hidden"))
        fr["flags"] = str(r["flags"])
        flat_rows.append(fr)
    path = project_path("results", "ablations.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)


def _markdown(out: Dict[str, Any]) -> str:
    rows = out["rows"]
    lines = [
        "# ULTRON-CDFN Ablation Study Report\n",
        f"Dataset: `{out['dataset']}`, seed: {out['seed']}, profile: {out['profile']}, vocab: {out['vocab_size']}.\n",
        "All values were produced by actual training and evaluation runs.  Disabled modules are not instantiated "
        "(conditional module construction), so inactive pathway parameters are never counted.\n",
        "\n## Architecture variants\n",
        "| Variant | Description | Flags | Natural params | Matched params | Matched hidden P/Q/R/C |",
        "|---|---|---|---:|---:|---|",
    ]
    for vid, c in out["variants"].items():
        h = c["matched_config"]
        lines.append(
            f"| {vid} | {c['label']} | `{c['flags']}` | {c['natural_parameters']:,} | {c['matched_parameters']:,} | "
            f"{h['primary_ffn_hidden']}/{h['secondary_ffn_hidden']}/{h['refinement_hidden']}/{h['correction_hidden']} |"
        )
    lines.append("\n## Results (parameter-matched capacity)\n")
    lines.append("| Variant | Description | Params | Val loss | Val PPL | Test loss | Test PPL | Test next-token acc | Gate mean ± std | Gate status | Time (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|")
    for r in rows:
        if not r["parameter_matched"]:
            continue
        gm = f"{r['gate_mean']:.4f} ± {r['gate_std']:.4f}" if r.get("gate_mean") is not None else "n/a"
        lines.append(
            f"| {r['variant']} | {r['label']} | {r['trainable_parameters']:,} | {r['val_loss']:.4f} | {r['val_perplexity']:.2f} | "
            f"{r['test_loss']:.4f} | {r['test_perplexity']:.2f} | {r['test_next_token_accuracy']:.4f} | {gm} | {r['gate_status']} | {r['wall_time_seconds']:.1f} |"
        )
    if any(not r["parameter_matched"] for r in rows):
        lines.append("\n## Results (natural capacity, flags only — no hidden re-tuning)\n")
        lines.append("| Variant | Description | Params | Val loss | Val PPL | Test loss | Test PPL | Test next-token acc | Time (s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["parameter_matched"]:
                continue
            lines.append(
                f"| {r['variant']} | {r['label']} | {r['trainable_parameters']:,} | {r['val_loss']:.4f} | {r['val_perplexity']:.2f} | "
                f"{r['test_loss']:.4f} | {r['test_perplexity']:.2f} | {r['test_next_token_accuracy']:.4f} | {r['wall_time_seconds']:.1f} |"
            )
    lines.append("\n**Interpretation note:** The two tables answer different questions.  The parameter-matched table "
                 "isolates architectural contribution at fixed ~10k capacity (with remaining widths widened to compensate "
                 "for removed parameters).  The natural table shows what happens when a pathway is simply removed without "
                 "reallocating capacity; lower performance there reflects both the missing computation and reduced parameter count.\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    r = run_ablations()
    print({row["run_id"]: (row["trainable_parameters"], row["test_perplexity"]) for row in r["rows"]})
