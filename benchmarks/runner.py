"""High-level benchmark runner: train a model on a dataset and evaluate the best checkpoint."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.evaluate import evaluate_checkpoint
from data.dataloader import build_data_sources
from data.preprocess import get_tokenizer
from training import Trainer, load_training_config
from ultron.utils import atomic_write_json, load_json, project_path, set_seed

from .models import build_model_for_dataset
from .parameter_match import run_parameter_matching


def ensure_parameter_matching() -> Dict[str, Any]:
    existing = load_json("results/parameter_matching.json", default=None)
    if existing and existing.get("entries"):
        return existing
    return run_parameter_matching(write=True)


def train_and_evaluate(
    run_id: str,
    model_name: str,
    dataset: str,
    seed: int = 42,
    profile: str = "quick",
    training_overrides: Optional[Dict[str, Any]] = None,
    ablation_overrides: Optional[Dict[str, Any]] = None,
    parameter_matched: bool = True,
    fixed_hidden: Optional[Sequence[str]] = None,
    run_eval: bool = True,
    generate_examples: bool = False,
    max_accuracy_samples: Optional[int] = None,
    verbose: bool = True,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    """Train one model/seed and evaluate the best validation checkpoint."""
    record_path = project_path("results/runs", f"{run_id}.json")
    if skip_existing and record_path.exists():
        existing = load_json(record_path)
        if existing and existing.get("status") == "ok" and existing.get("evaluation"):
            if verbose:
                print(f"[runner] reusing existing complete run {run_id}", flush=True)
            return existing
    started = time.time()
    tokenizer = get_tokenizer(dataset)
    context_length = int((training_overrides or {}).get("context_length", 64))
    sources = build_data_sources(dataset, tokenizer, context_length=context_length, seed=seed)
    build_rec: Dict[str, Any] = {}
    # Seed before model construction so initial weights are reproducible and
    # use the same seed protocol across every architecture.
    set_seed(int(seed))
    model, model_config, build_rec = build_model_for_dataset(
        model_name,
        tokenizer.vocab_size,
        context_length=context_length,
        ablation_overrides=ablation_overrides,
        parameter_matched=parameter_matched,
        fixed_hidden=fixed_hidden,
    )
    build_rec = dict(build_rec)
    build_rec.update(
        {
            "run_id": run_id,
            "model_name": model_name,
            "dataset": dataset,
            "seed": seed,
            "profile": profile,
            "tokenizer_vocab_size": int(tokenizer.vocab_size),
            "ablation_overrides": ablation_overrides or {},
            "fixed_hidden": list(fixed_hidden or []),
            "parameter_matched": bool(parameter_matched),
            "actual_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "model_config_resolved": model_config.to_dict() if hasattr(model_config, "to_dict") else model_config,
        }
    )
    overrides = {
        "run_id": run_id,
        "model_name": model_name,
        "dataset": dataset,
        "seed": int(seed),
        **(training_overrides or {}),
    }
    tcfg = load_training_config(profile, overrides)
    if verbose:
        print(
            f"[runner] {run_id}: model={model_name} dataset={dataset} seed={seed} profile={profile} "
            f"vocab={tokenizer.vocab_size} params={build_rec['actual_parameters']} max_steps={tcfg.max_steps}",
            flush=True,
        )
    trainer = Trainer(model, sources["train"], tcfg, tokenizer=tokenizer, model_config=model_config, verbose=verbose)
    summary = trainer.train()
    build_path = project_path("results/training", f"{run_id}_model_build.json")
    atomic_write_json(build_path, build_rec)
    ckpt_path = summary.get("checkpoints", {}).get("best") or summary.get("checkpoints", {}).get("latest")
    evaluation = None
    if run_eval and ckpt_path and Path(ckpt_path).exists():
        evaluation = evaluate_checkpoint(
            ckpt_path,
            dataset=dataset,
            generate_examples=generate_examples,
            run_gate=True,
            run_gradient=True,
            max_accuracy_samples=max_accuracy_samples,
            seed=seed,
            write=True,
        )
    record = {
        "schema": "ultron-run-record-v1",
        "status": "ok",
        "run_id": run_id,
        "model_name": model_name,
        "dataset": dataset,
        "seed": int(seed),
        "profile": profile,
        "parameter_matched": bool(parameter_matched),
        "ablation_overrides": ablation_overrides or {},
        "run_seconds": round(time.time() - started, 3),
        "trainable_parameters": int(build_rec["actual_parameters"]),
        "model_build": build_rec,
        "model_build_path": str(build_path),
        "train_summary": summary,
        "checkpoint_path": ckpt_path,
        "evaluation": evaluation,
        "result_path": str(record_path),
    }
    atomic_write_json(record_path, record)
    if verbose:
        eval_note = ""
        if evaluation:
            test = evaluation["splits"]["test"]
            eval_note = f" test_loss={test['perplexity']['loss']:.4f} test_ppl={test['perplexity']['perplexity']:.2f}"
            if "accuracy" in test:
                eval_note += f" test_acc={test['accuracy']['exact_match_accuracy']:.4f}"
        print(f"[runner] {run_id} done in {record['run_seconds']}s{eval_note}", flush=True)
    return record


def run_with_retry(**kwargs) -> Dict[str, Any]:
    """Run one experiment defensively; record failures instead of crashing the suite."""
    run_id = kwargs.get("run_id", "unknown")
    try:
        return train_and_evaluate(**kwargs)
    except Exception as exc:  # pragma: no cover - defensive path
        tb = traceback.format_exc()
        rec = {
            "schema": "ultron-run-record-v1",
            "status": "error",
            "run_id": run_id,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
            **{k: v for k, v in kwargs.items() if isinstance(v, (str, int, float, bool, type(None)))},
        }
        atomic_write_json(project_path("results/runs", f"{run_id}.json"), rec)
        print(f"[runner] ERROR in {run_id}: {type(exc).__name__}: {exc}", flush=True)
        return rec
