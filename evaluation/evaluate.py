"""Full checkpoint evaluation: perplexity, synthetic accuracy, OOD, gate and gradient probes."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from benchmarks.models import model_from_checkpoint
from data.dataloader import build_data_sources
from data.preprocess import get_tokenizer
from inference.generate import generate_text
from ultron.utils import atomic_write_json, project_path, resolve_device

from .accuracy import evaluate_synthetic_accuracy
from .gate_analysis import analyze_gate
from .gradient_analysis import analyze_gradients
from .perplexity import evaluate_split_perplexity


def _validation_probe_batch(model, dataset: str, tokenizer, context_length: int, seed: int = 42) -> Dict[str, torch.Tensor]:
    sources = build_data_sources(dataset, tokenizer, context_length, seed=seed)
    if sources["kind"] == "natural_language":
        batches = sources["validation"].fixed_eval_batches(32, 1)
        return batches[0]
    batches = sources["validation"].eval_batches(32, 1)
    return batches[0]


def generate_examples_for_checkpoint(
    model,
    tokenizer,
    dataset: str,
    context_length: int = 64,
    examples_per_setting: int = 3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Generate deterministic qualitative examples for the checkpoint."""
    prompts_by_dataset = {
        "shakespeare": "ROMEO:",
        "names": "",
        "tinystories": "Once upon a time",
    }
    out: Dict[str, Any] = {"dataset": dataset, "examples": []}
    if dataset in prompts_by_dataset:
        prompt = prompts_by_dataset[dataset]
        settings = [
            {"temperature": 0.0, "top_k": None, "top_p": None, "greedy": True},
            {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "greedy": False},
            {"temperature": 1.0, "top_k": None, "top_p": 0.95, "greedy": False},
        ]
        max_new = 160 if dataset != "names" else 64
        for si, st in enumerate(settings):
            for k in range(examples_per_setting):
                seed = 1000 + si * 100 + k
                r = generate_text(
                    model, tokenizer, prompt=prompt, max_new_tokens=max_new,
                    temperature=st["temperature"], top_k=st["top_k"], top_p=st["top_p"],
                    greedy=st["greedy"], seed=seed, device=device, context_length=context_length,
                )
                out["examples"].append(
                    {
                        "prompt": prompt,
                        "generated_text": r["generated_text"],
                        "full_text": r["full_text"],
                        "stop_reason": r["stop_reason"],
                        "seed": seed,
                        "temperature": 0.0 if st["greedy"] else st["temperature"],
                        "top_k": st["top_k"],
                        "top_p": st["top_p"],
                        "greedy": st["greedy"],
                    }
                )
    else:
        sources = build_data_sources(dataset, tokenizer, context_length)
        src = sources["test"]
        n = min(3, len(src))
        for i in range(n):
            sample = src._encoded[i]
            generated = generate_examples_from_prompt_ids(model, tokenizer, sample["prompt_ids"], max_new_tokens=24, device=device, context_length=context_length)
            out["examples"].append(
                {
                    "prompt": sample["input"],
                    "target": sample["target"],
                    "task": sample["task"],
                    "generated_text": generated["text"],
                    "hit_eos": generated["hit_eos"],
                    "greedy": True,
                }
            )
    return out


@torch.no_grad()
def generate_examples_from_prompt_ids(model, tokenizer, prompt_ids: List[int], max_new_tokens: int = 24, device: str = "auto", context_length: int = 64) -> Dict[str, Any]:
    dev = resolve_device(device)
    model.eval()
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    from inference.sampling import generate_ids as _gen

    out, _ = _gen(model, seq, max_new_tokens=max_new_tokens, greedy=True, eos_id=tokenizer.eos_id, context_length=context_length)
    new = out[0, len(prompt_ids) :].detach().cpu().tolist()
    hit_eos = False
    kept: List[int] = []
    for t in new:
        if int(t) == tokenizer.eos_id:
            hit_eos = True
            break
        kept.append(int(t))
    return {"text": tokenizer.decode(kept, skip_special_tokens=True), "hit_eos": hit_eos, "ids": kept}


def evaluate_checkpoint(
    checkpoint_path: str,
    dataset: Optional[str] = None,
    generate_examples: bool = True,
    run_gate: bool = True,
    run_gradient: bool = True,
    max_accuracy_samples: Optional[int] = None,
    seed: int = 42,
    device: str = "auto",
    write: bool = True,
) -> Dict[str, Any]:
    started = time.time()
    model, ckpt, tokenizer = model_from_checkpoint(checkpoint_path)
    extra = ckpt.get("extra") or {}
    tcfg = ckpt.get("training_config") or {}
    mcfg = ckpt.get("model_config") or {}
    run_id = str(extra.get("run_id") or Path(checkpoint_path).stem)
    dataset = str(dataset or extra.get("dataset") or tcfg.get("dataset") or "shakespeare")
    if tokenizer is None:
        tokenizer = get_tokenizer(dataset)
    context_length = int(mcfg.get("context_length") or mcfg.get("block_size") or tcfg.get("context_length") or 64)
    batch_size = int(tcfg.get("eval_batch_size") or 32)
    max_eval_batches = int(tcfg.get("max_eval_batches") or 25)
    max_test_batches = int(tcfg.get("max_test_batches") or 50)
    dev = resolve_device(device)
    model.to(dev)
    model.eval()
    is_synthetic = dataset in ("arithmetic", "sequences", "logic", "patterns")
    splits = ["validation", "test", "ood"] if is_synthetic else ["validation", "test"]
    result: Dict[str, Any] = {
        "schema": "ultron-evaluation-v1",
        "run_id": run_id,
        "checkpoint": str(checkpoint_path),
        "model_name": ckpt.get("model_name"),
        "dataset": dataset,
        "seed": seed,
        "model_config": mcfg,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "checkpoint_step": int(ckpt.get("step", 0)),
        "ckpt_best_val_loss": ckpt.get("best_val_loss"),
        "eval_batch_size": batch_size,
        "context_length": context_length,
        "splits": {},
    }
    for split in splits:
        max_b = max_test_batches if split in ("test", "ood") else max_eval_batches
        ppl = evaluate_split_perplexity(
            model, dataset, split, tokenizer=tokenizer, context_length=context_length,
            batch_size=batch_size, max_batches=max_b, device=device, seed=seed,
        )
        entry: Dict[str, Any] = {"perplexity": ppl}
        if is_synthetic:
            sources = build_data_sources(dataset, tokenizer, context_length, seed=seed)
            acc = evaluate_synthetic_accuracy(
                model, sources[split], tokenizer=tokenizer, max_samples=max_accuracy_samples,
                device=device, return_examples=25,
            )
            entry["accuracy"] = acc
        result["splits"][split] = entry
    if is_synthetic:
        test_loss = result["splits"]["test"]["perplexity"]["loss"]
        ood_loss = result["splits"]["ood"]["perplexity"]["loss"]
        test_acc = result["splits"]["test"]["accuracy"]["exact_match_accuracy"]
        ood_acc = result["splits"]["ood"]["accuracy"]["exact_match_accuracy"]
        result["generalization"] = {
            "test_loss": test_loss,
            "ood_loss": ood_loss,
            "loss_gap_ood_minus_test": ood_loss - test_loss,
            "loss_ratio_ood_over_test": (ood_loss / test_loss) if test_loss else None,
            "test_exact_match": test_acc,
            "ood_exact_match": ood_acc,
            "accuracy_drop_ood_minus_test": ood_acc - test_acc,
            "accuracy_ratio_ood_over_test": (ood_acc / test_acc) if test_acc else None,
        }
    else:
        result["generalization"] = {"status": "not_applicable", "reason": "natural-language dataset has no separate OOD split"}
    # Diagnostics on a fixed validation probe batch.
    probe = _validation_probe_batch(model, dataset, tokenizer, context_length, seed)
    if run_gate:
        try:
            result["gate_analysis"] = analyze_gate(model, probe, tokenizer=tokenizer, device=device)
        except Exception as exc:
            result["gate_analysis"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if run_gradient:
        try:
            result["gradient_analysis"] = analyze_gradients(model, probe, device=device)
        except Exception as exc:
            result["gradient_analysis"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if generate_examples:
        try:
            result["generated_examples"] = generate_examples_for_checkpoint(
                model, tokenizer, dataset, context_length=context_length, device=device
            )
        except Exception as exc:
            result["generated_examples"] = {"error": f"{type(exc).__name__}: {exc}"}
    result["evaluation_seconds"] = round(time.time() - started, 3)
    if write:
        path = project_path("results/eval", f"{run_id}_eval.json")
        atomic_write_json(path, result)
        result["result_path"] = str(path)
    return result


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--dataset", default=None)
    p.add_argument("--no-examples", action="store_true")
    args = p.parse_args()
    r = evaluate_checkpoint(args.checkpoint, dataset=args.dataset, generate_examples=not args.no_examples)
    print(json.dumps({k: r[k] for k in ("run_id", "dataset", "trainable_parameters", "generalization")}, indent=2, default=str))
    for split, e in r["splits"].items():
        ppl = e["perplexity"]
        print(split, "loss", round(ppl["loss"], 4), "ppl", round(ppl["perplexity"], 2), "acc", e.get("accuracy", {}).get("exact_match_accuracy"))
