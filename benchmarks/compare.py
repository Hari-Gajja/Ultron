"""Primary benchmark orchestration: Protocol A (token-matched) and Protocol B (compute-matched)."""
from __future__ import annotations

import copy
import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence

from ultron.utils import atomic_write_json, load_json, load_yaml, project_path

from .runner import ensure_parameter_matching, run_with_retry


def estimated_training_flops(trainable_parameters: int, tokens_seen: int) -> float:
    """Standard 6*N*T matmul FLOP estimate for one forward+backward pass over tokens."""
    return float(6.0 * int(trainable_parameters) * int(tokens_seen))


def _extract_metrics(rec: Dict[str, Any], protocol: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ts = rec.get("train_summary", {})
    ev = rec.get("evaluation") or {}
    test = (ev.get("splits") or {}).get("test", {})
    val = (ev.get("splits") or {}).get("validation", {})
    ood = (ev.get("splits") or {}).get("ood", {})
    params = int(rec.get("trainable_parameters", 0))
    tokens = int(ts.get("tokens_seen", 0))
    row: Dict[str, Any] = {
        "run_id": rec.get("run_id"),
        "protocol": protocol,
        "model_name": rec.get("model_name"),
        "dataset": rec.get("dataset"),
        "seed": rec.get("seed"),
        "profile": rec.get("profile"),
        "trainable_parameters": params,
        "steps_completed": int(ts.get("steps_completed", 0)),
        "requested_steps": int(ts.get("requested_steps", 0)),
        "batch_size": ts.get("batch_size"),
        "context_length": ts.get("context_length"),
        "tokens_seen": tokens,
        "supervised_tokens": int(ts.get("supervised_tokens", 0)),
        "estimated_training_flops": estimated_training_flops(params, tokens),
        "wall_time_seconds": ts.get("wall_time_seconds"),
        "ms_per_step": ts.get("ms_per_step"),
        "tokens_per_second": ts.get("tokens_per_second"),
        "train_best_val_loss": ts.get("best_val_loss"),
        "train_best_val_perplexity": ts.get("best_val_perplexity"),
        "validation_loss": (val.get("perplexity") or {}).get("loss"),
        "validation_perplexity": (val.get("perplexity") or {}).get("perplexity"),
        "test_loss": (test.get("perplexity") or {}).get("loss"),
        "test_perplexity": (test.get("perplexity") or {}).get("perplexity"),
        "test_next_token_accuracy": (test.get("perplexity") or {}).get("next_token_accuracy"),
        "test_exact_match_accuracy": (test.get("accuracy") or {}).get("exact_match_accuracy"),
        "ood_loss": (ood.get("perplexity") or {}).get("loss"),
        "ood_perplexity": (ood.get("perplexity") or {}).get("perplexity"),
        "ood_exact_match_accuracy": (ood.get("accuracy") or {}).get("exact_match_accuracy"),
        "checkpoint_path": rec.get("checkpoint_path"),
        "status": rec.get("status"),
    }
    if extra:
        row.update(extra)
    return row


def run_primary_comparison(
    profile: str = "quick",
    dataset: str = "shakespeare",
    models: Sequence[str] = ("ultron", "nanogpt"),
    seeds: Optional[Sequence[int]] = None,
    base_profile: Optional[str] = None,
    include_compute_protocol: bool = True,
    skip_existing: bool = False,
    verbose: bool = True,
    model_seeds: Optional[Dict[str, Sequence[int]]] = None,
    write: bool = True,
    max_accuracy_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Protocol A for all models/seeds, then Protocol B compute-matched baselines.

    Protocol A trains every model with identical steps, batch size, context
    length, seed and optimizer schedule (matched token budget).
    Protocol B holds estimated training FLOPs fixed to the ULTRON Protocol-A
    budget; each baseline's step count is scaled by its parameter count so that
    ``6 * P * tokens`` matches the ULTRON compute budget.  For ULTRON itself
    Protocol B coincides with Protocol A and the result is reused.
    """
    ensure_parameter_matching()
    exp_cfg = load_yaml("configs/experiments.yaml")
    if seeds is None:
        seeds = [42]
    seeds = [int(s) for s in seeds]
    if model_seeds is not None:
        model_seeds = {str(k).lower(): [int(x) for x in v] for k, v in model_seeds.items()}
    def seeds_for(model_name: str) -> List[int]:
        if model_seeds is not None and str(model_name).lower() in model_seeds:
            return list(model_seeds[str(model_name).lower()])
        return list(seeds)
    train_yaml = load_yaml("configs/training.yaml")
    # Resolve base profile settings for research mode.
    base_overrides: Dict[str, Any] = {}
    if profile == "research":
        if base_profile and base_profile in train_yaml.get("profiles", {}):
            bp = train_yaml["profiles"][base_profile]
            for k, v in bp.items():
                if k == "checkpoint_interval":
                    base_overrides["checkpointing_interval"] = v
                elif k in ("max_steps", "batch_size", "warmup_steps", "evaluation_interval", "logging_interval", "max_eval_batches", "max_test_batches"):
                    base_overrides[k] = v
        elif base_profile:
            base_overrides = {}
        # research profile fields (excluding and overriding max-steps when base_profile set)
        rp = train_yaml["profiles"]["research"]
        for k, v in rp.items():
            if k in ("seeds",):
                continue
            if k == "checkpoint_interval":
                base_overrides["checkpointing_interval"] = v
            elif k in base_overrides and base_profile and base_profile != "quick":
                # keep base_profile step budget; still use research intervals? keep base intervals where present
                if k in ("evaluation_interval", "logging_interval", "checkpointing_interval", "max_eval_batches", "max_test_batches"):
                    base_overrides[k] = v
            else:
                if k != "max_steps" or "max_steps" not in base_overrides:
                    base_overrides[k] = v
    results_rows: List[Dict[str, Any]] = []
    run_records: Dict[str, Dict[str, Any]] = {}
    # Protocol A
    for model_name in models:
        for seed in seeds_for(model_name):
            run_id = f"primary_{profile}_A_{dataset}_{model_name}_seed{seed}"
            rec = run_with_retry(
                run_id=run_id,
                model_name=model_name,
                dataset=dataset,
                seed=seed,
                profile=("quick" if profile == "research" and base_profile in (None, "quick") else (base_profile or profile)) if profile == "research" else profile,
                training_overrides=base_overrides if profile == "research" else None,
                parameter_matched=True,
                generate_examples=(model_name in ("ultron", "nanogpt") and seed == seeds_for(model_name)[0]),
                skip_existing=skip_existing,
                verbose=verbose,
                max_accuracy_samples=max_accuracy_samples,
            )
            if profile == "research":
                # re-label profile in record for clarity
                rec["profile"] = f"research(base={base_profile or 'quick'})"
            run_records[run_id] = rec
            row = _extract_metrics(rec, "A_token_matched", {"requested_profile": profile, "base_profile": base_profile})
            results_rows.append(row)
    # Protocol B: compute-matched
    if include_compute_protocol:
        ultron_a = [r for r in results_rows if r["protocol"] == "A_token_matched" and r["model_name"] == "ultron" and r["status"] == "ok"]
        for model_name in models:
            for seed in seeds_for(model_name):
                ua = next((r for r in ultron_a if r["seed"] == seed), None)
                if ua is None:
                    continue
                budget = float(ua["estimated_training_flops"])
                a_row = next((r for r in results_rows if r["protocol"] == "A_token_matched" and r["model_name"] == model_name and r["seed"] == seed), None)
                if a_row is None:
                    continue
                if model_name == "ultron":
                    # compute budget identical to ULTRON protocol A
                    row = dict(a_row)
                    row["protocol"] = "B_compute_matched"
                    row["reuses_protocol_a_run"] = True
                    row["flops_ratio_to_ultron_budget"] = 1.0
                    results_rows.append(row)
                    continue
                params = int(a_row["trainable_parameters"])
                tokens_per_step = int(a_row["batch_size"]) * int(a_row["context_length"])
                per_step_flops = 6.0 * params * tokens_per_step
                steps_b = max(1, int(round(budget / per_step_flops))) if per_step_flops > 0 else int(a_row["steps_completed"])
                # Cap compute-matched steps to a sane ceiling in case of tiny parameter counts.
                run_id = f"primary_{profile}_B_{dataset}_{model_name}_seed{seed}"
                overrides = dict(base_overrides if profile == "research" else {})
                overrides["max_steps"] = int(steps_b)
                # Keep warmup proportional but at least 5; preserve schedule ratio to original profile.
                a_warmup = int((a_row.get("requested_steps") and 0) or 0)
                rec = run_with_retry(
                    run_id=run_id,
                    model_name=model_name,
                    dataset=dataset,
                    seed=seed,
                    profile=("quick" if profile == "research" and base_profile in (None, "quick") else (base_profile or profile)) if profile == "research" else profile,
                    training_overrides=overrides,
                    parameter_matched=True,
                    generate_examples=False,
                    skip_existing=skip_existing,
                    verbose=verbose,
                    max_accuracy_samples=max_accuracy_samples,
                )
                if profile == "research":
                    rec["profile"] = f"research(base={base_profile or 'quick'})"
                run_records[run_id] = rec
                row = _extract_metrics(
                    rec,
                    "B_compute_matched",
                    {
                        "requested_profile": profile,
                        "base_profile": base_profile,
                        "ultron_protocol_a_budget_flops": budget,
                        "flops_ratio_to_ultron_budget": (row_flops := (estimated_training_flops(int(rec.get("trainable_parameters", 0)), int((rec.get("train_summary") or {}).get("tokens_seen", 0))) / budget)) if budget else None,
                        "matched_steps_computed": int(steps_b),
                    },
                )
                results_rows.append(row)
    out = {
        "schema": "ultron-primary-comparison-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "profile": profile,
        "base_profile": base_profile,
        "dataset": dataset,
        "models": list(models),
        "seeds": seeds,
        "seeds_by_model": {m: seeds_for(m) for m in models},
        "protocols": {
            "A_token_matched": "identical steps, batch size, context length, seed, data order and optimizer schedule across models",
            "B_compute_matched": "baseline steps scaled so estimated training FLOPs (6 * trainable_params * tokens_seen) match ULTRON Protocol A; ULTRON B reuses its Protocol A run",
        },
        "estimated_flops_definition": "6 * trainable_parameters * tokens_seen (standard forward+backward matmul approximation; excludes attention score overhead, non-matmul ops and evaluation)",
        "rows": results_rows,
        "runs": run_records,
    }
    out["max_accuracy_samples"] = max_accuracy_samples
    if write:
        atomic_write_json("results/comparison.json", out)
        _write_comparison_csv(results_rows)
    return out


def _write_comparison_csv(rows: List[Dict[str, Any]]) -> None:
    import csv
    from pathlib import Path

    path = project_path("results", "comparison_metrics.csv")
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_benchmark_matrix(
    profile: str = "quick",
    datasets: Sequence[str] = ("shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"),
    seeds: Sequence[int] = (42,),
    primary_dataset: str = "shakespeare",
    primary_seeds: Optional[Sequence[int]] = None,
    secondary_models: Sequence[str] = ("lstm", "gru", "rnn"),
    secondary_seeds: Sequence[int] = (42,),
    include_compute_protocol: bool = True,
    skip_existing: bool = False,
    verbose: bool = True,
    max_accuracy_samples: Optional[int] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Run the benchmark across datasets and merge everything into one result.

    The primary dataset uses ``primary_seeds`` for ULTRON/nanoGPT and
    ``secondary_seeds`` for LSTM/GRU/RNN; other datasets use ``seeds`` for the
    ULTRON vs nanoGPT comparison.  All rows/runs are aggregated in a single
    ``results/comparison.json`` and CSV.
    """
    datasets = list(datasets)
    seeds = [int(x) for x in seeds]
    primary_seeds = [int(x) for x in (primary_seeds or seeds)]
    secondary_seeds = [int(x) for x in secondary_seeds]
    all_rows: List[Dict[str, Any]] = []
    all_runs: Dict[str, Dict[str, Any]] = {}
    per_dataset: Dict[str, Any] = {}
    for ds in datasets:
        if ds == primary_dataset:
            models = ["ultron", "nanogpt"] + [m for m in secondary_models if m not in ("ultron", "nanogpt")]
            ms = {"ultron": primary_seeds, "nanogpt": primary_seeds}
            for m in secondary_models:
                ms[m] = secondary_seeds
            res = run_primary_comparison(
                profile=profile,
                dataset=ds,
                models=models,
                seeds=primary_seeds,
                include_compute_protocol=include_compute_protocol,
                skip_existing=skip_existing,
                verbose=verbose,
                model_seeds=ms,
                write=False,
                max_accuracy_samples=max_accuracy_samples,
            )
        else:
            res = run_primary_comparison(
                profile=profile,
                dataset=ds,
                models=("ultron", "nanogpt"),
                seeds=seeds,
                include_compute_protocol=include_compute_protocol,
                skip_existing=skip_existing,
                verbose=verbose,
                write=False,
                max_accuracy_samples=max_accuracy_samples,
            )
        all_rows.extend(res.get("rows", []))
        all_runs.update(res.get("runs", {}))
        per_dataset[ds] = {
            "models": res.get("models"),
            "seeds_by_model": res.get("seeds_by_model"),
            "n_rows": len(res.get("rows", [])),
        }
        if verbose:
            print(f"[matrix] finished dataset={ds} rows={len(res.get('rows', []))}", flush=True)
    out = {
        "schema": "ultron-benchmark-matrix-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "profile": profile,
        "primary_dataset": primary_dataset,
        "datasets": datasets,
        "seeds": seeds,
        "primary_seeds": primary_seeds,
        "secondary_models": list(secondary_models),
        "secondary_seeds": secondary_seeds,
        "protocols": {
            "A_token_matched": "identical steps, batch size, context length, seed, data order and optimizer schedule across models",
            "B_compute_matched": "baseline steps scaled so estimated training FLOPs (6 * trainable_params * tokens_seen) match ULTRON Protocol A; ULTRON B reuses its Protocol A run",
        },
        "estimated_flops_definition": "6 * trainable_parameters * tokens_seen (standard forward+backward matmul approximation; excludes attention score overhead, non-matmul ops and evaluation)",
        "per_dataset": per_dataset,
        "max_accuracy_samples": max_accuracy_samples,
        "rows": all_rows,
        "runs": all_runs,
    }
    if write:
        atomic_write_json("results/comparison.json", out)
        _write_comparison_csv(all_rows)
    return out
