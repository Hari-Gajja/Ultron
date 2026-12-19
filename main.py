#!/usr/bin/env python3
"""ULTRON-CDFN Nano v0.1 command-line interface.

Examples
--------
    python main.py setup                 # download + prepare data + parameter match
    python main.py validate              # validate datasets/splits/leakage + reports
    python main.py train --model ultron --dataset shakespeare --profile quick
    python main.py eval --checkpoint checkpoints/<run>_best.pt
    python main.py generate --checkpoint checkpoints/<run>_best.pt --prompt "ROMEO:"
    python main.py compare --dataset shakespeare --seeds 42,123,456,789,2026
    python main.py matrix --profile quick --seeds 42
    python main.py ablate --profile quick --seed 42
    python main.py efficiency
    python main.py analyze
    python main.py visualize
    python main.py report
    python main.py all --profile quick
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TRAIN_PROFILES = ("smoke", "quick", "standard", "research")
ALL_DATASETS = ["shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"]
ALL_MODELS = ["ultron", "nanogpt", "lstm", "gru", "rnn"]


def _csv_list(value: Optional[str], default: Sequence[str]) -> List[str]:
    if value is None:
        return list(default)
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _csv_ints(value: Optional[str], default: Sequence[int]) -> List[int]:
    if value is None:
        return list(default)
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------
def cmd_download(args: argparse.Namespace) -> int:
    from data.download import download_all

    manifest = download_all(force=bool(args.force))
    statuses = {k: v.get("status", "recorded") for k, v in (manifest.get("entries") or {}).items()}
    print("Download manifest: datasets/manifests/download_manifest.json")
    _print_json(statuses)
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from benchmarks.parameter_match import run_parameter_matching
    from data.preprocess import prepare_all
    from data.synthetic import generate_all_synthetic
    from ultron.utils import atomic_write_json

    if not args.skip_synthetic:
        synthetic = generate_all_synthetic(force=bool(args.force))
        print("Synthetic manifest: datasets/manifests/synthetic_manifest.json")
        _print_json({k: v.get("counts") for k, v in (synthetic.get("entries") or {}).items()})
    prep = prepare_all(force=bool(args.force))
    print("Tokenizer vocab sizes:")
    _print_json({k: v.get("vocab_size") for k, v in (prep.get("tokenizers") or {}).items() if isinstance(v, dict)})
    matching = run_parameter_matching(write=True)
    summary = {
        "synthetic_counts": {k: v.get("counts") for k, v in (prep.get("reports", {}).get("datasets", {}) or {}).items()},
        "tokenizer_vocab_sizes": {k: v.get("vocab_size") for k, v in (prep.get("tokenizers") or {}).items() if isinstance(v, dict)},
        "default_ultron_parameters": matching.get("default_ultron_param_count"),
        "parameter_matching_entries": list((matching.get("entries") or {}).keys()),
    }
    atomic_write_json("results/prepare_summary.json", summary)
    print("Prepared splits, tokenizers, dataset reports and parameter matching.")
    _print_json({"tokenizer_vocab_sizes": summary["tokenizer_vocab_sizes"], "default_ultron_parameters": summary["default_ultron_parameters"]})
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    from run_all import ensure_data_ready

    summary = ensure_data_ready(
        force=bool(args.force),
        skip_download=bool(args.skip_download),
        skip_synthetic=bool(args.skip_synthetic),
    )
    _print_json(summary)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from data.validation import build_dataset_reports

    stats = build_dataset_reports()
    all_ok = True
    rows = []
    for ds, info in (stats.get("datasets") or {}).items():
        checks = info.get("checks") or {}
        kind = info.get("kind")
        if kind == "synthetic":
            ok = bool(checks.get("no_ood_leakage")) and bool(checks.get("label_verification_all_valid"))
            detail = {
                "no_ood_leakage": checks.get("no_ood_leakage"),
                "label_verification_all_valid": checks.get("label_verification_all_valid"),
                "split_counts": checks.get("split_counts"),
                "ood_samples": (checks.get("ood") or {}).get("samples"),
                "cross_split_input_overlap": checks.get("cross_split_input_overlap"),
            }
        else:
            ok = bool(checks.get("no_train_test_leakage")) and bool(checks.get("no_validation_test_leakage", True))
            detail = {
                "no_train_test_leakage": checks.get("no_train_test_leakage"),
                "no_validation_test_leakage": checks.get("no_validation_test_leakage", True),
                "split_counts": checks.get("split_counts"),
                "cross_split_text_overlap": checks.get("cross_split_text_overlap"),
            }
        all_ok = all_ok and ok
        rows.append({"dataset": ds, "kind": kind, "ok": ok, **detail})
    _print_json({"all_ok": all_ok, "datasets": rows})
    return 0 if all_ok else 1


def cmd_train(args: argparse.Namespace) -> int:
    from benchmarks.runner import train_and_evaluate

    overrides: Dict[str, Any] = {}
    if args.max_steps is not None:
        overrides["max_steps"] = int(args.max_steps)
    if args.batch_size is not None:
        overrides["batch_size"] = int(args.batch_size)
    if args.context_length is not None:
        overrides["context_length"] = int(args.context_length)
    if args.device is not None:
        overrides["device"] = args.device
    if args.lr is not None:
        overrides["lr"] = float(args.lr)
    if args.checkpoint_dir is not None:
        overrides["checkpoint_dir"] = args.checkpoint_dir
    if args.no_tensorboard:
        overrides["tensorboard"] = False
    run_id = args.run_id or f"manual_{args.model}_{args.dataset}_seed{args.seed}_{args.profile}"
    rec = train_and_evaluate(
        run_id=run_id,
        model_name=args.model,
        dataset=args.dataset,
        seed=int(args.seed),
        profile=args.profile,
        training_overrides=overrides or None,
        parameter_matched=True,
        run_eval=not args.no_eval,
        generate_examples=bool(args.generate_examples),
        max_accuracy_samples=args.max_accuracy_samples,
        verbose=not args.quiet,
    )
    summary: Dict[str, Any] = {
        "run_id": rec.get("run_id"),
        "status": rec.get("status"),
        "model_name": rec.get("model_name"),
        "dataset": rec.get("dataset"),
        "seed": rec.get("seed"),
        "trainable_parameters": rec.get("trainable_parameters"),
        "checkpoint_path": rec.get("checkpoint_path"),
        "steps_completed": (rec.get("train_summary") or {}).get("steps_completed"),
        "best_val_loss": (rec.get("train_summary") or {}).get("best_val_loss"),
        "best_val_perplexity": (rec.get("train_summary") or {}).get("best_val_perplexity"),
    }
    ev = rec.get("evaluation")
    if ev:
        for split in ("validation", "test", "ood"):
            if split in (ev.get("splits") or {}):
                s = ev["splits"][split]
                summary[f"{split}_loss"] = s["perplexity"]["loss"]
                summary[f"{split}_perplexity"] = s["perplexity"]["perplexity"]
                summary[f"{split}_next_token_accuracy"] = s["perplexity"].get("next_token_accuracy")
                if "accuracy" in s:
                    summary[f"{split}_exact_match_accuracy"] = s["accuracy"].get("exact_match_accuracy")
    if not args.quiet:
        print(f"Run record: results/runs/{run_id}.json")
    _print_json(summary)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from evaluation.evaluate import evaluate_checkpoint

    res = evaluate_checkpoint(
        args.checkpoint,
        dataset=args.dataset,
        generate_examples=not args.no_examples,
        run_gate=not args.no_gate,
        run_gradient=not args.no_gradient,
        max_accuracy_samples=args.max_accuracy_samples,
        seed=int(args.seed),
        device=args.device,
        write=not args.no_write,
    )
    summary: Dict[str, Any] = {
        "run_id": res["run_id"],
        "model_name": res["model_name"],
        "dataset": res["dataset"],
        "checkpoint": res["checkpoint"],
        "checkpoint_step": res["checkpoint_step"],
        "trainable_parameters": res["trainable_parameters"],
        "splits": {},
        "generalization": res.get("generalization"),
        "gate_status": (res.get("gate_analysis") or {}).get("status"),
        "gradient_total_grad_norm": (res.get("gradient_analysis") or {}).get("total_grad_norm_l2"),
    }
    for split, entry in (res.get("splits") or {}).items():
        item = {
            "loss": entry["perplexity"]["loss"],
            "perplexity": entry["perplexity"]["perplexity"],
            "tokens_evaluated": entry["perplexity"].get("tokens_evaluated"),
        }
        if "accuracy" in entry:
            item["exact_match_accuracy"] = entry["accuracy"].get("exact_match_accuracy")
        summary["splits"][split] = item
    if not args.no_write:
        summary["result_path"] = res.get("result_path") or f"results/eval/{res['run_id']}_eval.json"
    _print_json(summary)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from inference.generate import generate_from_checkpoint

    out = generate_from_checkpoint(
        args.checkpoint,
        args.prompt,
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_k=args.top_k,
        top_p=args.top_p,
        greedy=bool(args.greedy),
        seed=int(args.seed),
        device=args.device,
    )
    if args.json:
        _print_json(out)
    else:
        print(out["full_text"])
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from benchmarks.compare import run_primary_comparison

    models = _csv_list(args.models, ("ultron", "nanogpt"))
    seeds = _csv_ints(args.seeds, (42,))
    res = run_primary_comparison(
        profile=args.profile,
        base_profile=args.base_profile,
        dataset=args.dataset,
        models=models,
        seeds=seeds,
        include_compute_protocol=not args.no_protocol_b,
        skip_existing=bool(args.skip_existing),
        verbose=not args.quiet,
        max_accuracy_samples=args.max_accuracy_samples,
        write=True,
    )
    rows = res.get("rows", [])
    print(f"Wrote results/comparison.json and results/comparison_metrics.csv ({len(rows)} rows)")
    for r in rows:
        print(
            f"  {r['protocol']:17s} {r['dataset']:11s} {r['model_name']:8s} seed={r['seed']} "
            f"params={r['trainable_parameters']} test_ppl={r.get('test_perplexity')} "
            f"test_acc={r.get('test_exact_match_accuracy')} status={r.get('status')}"
        )
    return 0


def cmd_matrix(args: argparse.Namespace) -> int:
    from benchmarks.compare import run_benchmark_matrix

    datasets = _csv_list(args.datasets, ALL_DATASETS)
    seeds = _csv_ints(args.seeds, (42,))
    secondary = _csv_list(args.secondary_models, ("lstm", "gru", "rnn"))
    res = run_benchmark_matrix(
        profile=args.profile,
        datasets=datasets,
        seeds=seeds,
        primary_dataset=args.primary_dataset,
        primary_seeds=seeds,
        secondary_models=secondary,
        secondary_seeds=seeds,
        include_compute_protocol=not args.no_protocol_b,
        skip_existing=bool(args.skip_existing),
        verbose=not args.quiet,
        max_accuracy_samples=args.max_accuracy_samples,
        write=True,
    )
    print(f"Wrote results/comparison.json with {len(res.get('rows', []))} rows across {len(datasets)} datasets")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    from benchmarks.ablation import run_ablations

    res = run_ablations(
        profile=args.profile,
        dataset=args.dataset,
        seed=int(args.seed),
        include_natural=not args.no_natural,
        skip_existing=bool(args.skip_existing),
        verbose=not args.quiet,
    )
    print(f"Wrote results/ablations.json / results/ablations.csv and reports/ablation_report.md ({len(res.get('rows', []))} rows)")
    for r in res.get("rows", []):
        print(
            f"  {r['variant']} {r['capacity_mode']:8s} params={r['trainable_parameters']:5d} "
            f"test_ppl={r.get('test_perplexity'):.3f} test_acc={r.get('test_exact_match_accuracy')} "
            f"gate_mean={r.get('gate_mean')}"
        )
    return 0


def cmd_efficiency(args: argparse.Namespace) -> int:
    from benchmarks.efficiency import run_efficiency_benchmark

    models = _csv_list(args.models, ("ultron", "nanogpt", "lstm", "gru", "rnn"))
    res = run_efficiency_benchmark(dataset=args.dataset, models=models, device=args.device, write=True)
    print("Wrote results/efficiency.json and results/efficiency.csv")
    for row in res.get("rows", []):
        print(
            f"  {row['model_name']:8s} params={row['trainable_parameters']:5d} "
            f"ms/step={row['training_ms_per_step']:.2f} train_tok/s={row['training_tokens_per_second']:.0f} "
            f"infer_ms@64={row['inference_ms_per_token_len64']:.2f}"
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from benchmarks.statistical_analysis import run_statistical_analysis

    res = run_statistical_analysis(
        comparison_path=args.comparison,
        baseline_model=args.baseline_model,
        reference_model=args.reference_model,
        write=True,
    )
    print(f"Wrote results/statistical_analysis.json and reports/statistical_analysis.md ({len(res.get('analyses', []))} analyses)")
    return 0


def cmd_visualize(args: argparse.Namespace) -> int:
    from visualization import generate_all_charts

    res = generate_all_charts(write=True)
    print(f"Wrote {res.get('count')} charts (PNG + SVG) to results/charts/; manifest results/charts_manifest.json")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from visualization import generate_research_report

    text = generate_research_report(write=True)
    print(f"Wrote reports/ULTRON_CDFN_RESEARCH_REPORT.md ({len(text)} characters)")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    import run_all

    return run_all.main(
        [
            "--profile",
            args.profile,
            *(("--base-profile", args.base_profile) if args.base_profile else ()),
            *(("--seed", str(args.seed)) if args.seed is not None else ()),
            *(("--stages", args.stages) if args.stages else ()),
            *(("--skip-setup",) if args.skip_setup else ()),
            *(("--force",) if args.force else ()),
            *(("--skip-download",) if args.skip_download else ()),
            *(("--skip-synthetic",) if args.skip_synthetic else ()),
        ]
    )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="ULTRON-CDFN Nano v0.1: from-scratch model, training, evaluation, benchmarks and report CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Download Tiny Shakespeare, Names and bounded TinyStories")
    p.add_argument("--force", action="store_true", help="Redownload even if valid cached files exist")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("prepare", help="Generate synthetic datasets, splits, tokenizers, reports and parameter matching")
    p.add_argument("--force", action="store_true", help="Regenerate synthetic data and splits/tokenizers")
    p.add_argument("--skip-synthetic", action="store_true", help="Do not regenerate synthetic datasets")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("setup", help="Idempotent data + tokenizer + validation + parameter-matching setup")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-synthetic", action="store_true")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("validate", help="Validate all datasets (leakage checks) and rewrite dataset reports")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("train", help="Train one model configuration and evaluate the best checkpoint")
    p.add_argument("--model", default="ultron", choices=ALL_MODELS)
    p.add_argument("--dataset", default="shakespeare", choices=ALL_DATASETS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", default="quick", choices=TRAIN_PROFILES)
    p.add_argument("--run-id", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--context-length", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--no-eval", action="store_true", help="Skip post-training evaluation")
    p.add_argument("--generate-examples", action="store_true")
    p.add_argument("--max-accuracy-samples", type=int, default=None)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="Evaluate a saved checkpoint (perplexity, accuracy, gate, gradients, examples)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-accuracy-samples", type=int, default=None)
    p.add_argument("--no-examples", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--no-gradient", action="store_true")
    p.add_argument("--no-write", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("generate", help="Autoregressive text generation from a saved checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("compare", help="Run Protocol A/B primary comparison (ULTRON vs baselines)")
    p.add_argument("--dataset", default="shakespeare", choices=ALL_DATASETS)
    p.add_argument("--models", default="ultron,nanogpt", help="Comma-separated model names")
    p.add_argument("--seeds", default="42", help="Comma-separated integer seeds")
    p.add_argument("--profile", default="quick", choices=TRAIN_PROFILES)
    p.add_argument("--base-profile", default=None, choices=("smoke", "quick", "standard"))
    p.add_argument("--no-protocol-b", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--max-accuracy-samples", type=int, default=None)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("matrix", help="Run the dataset benchmark matrix (ULTRON, nanoGPT, recurrent baselines)")
    p.add_argument("--datasets", default=",".join(ALL_DATASETS))
    p.add_argument("--seeds", default="42")
    p.add_argument("--primary-dataset", default="shakespeare", choices=ALL_DATASETS)
    p.add_argument("--secondary-models", default="lstm,gru,rnn")
    p.add_argument("--profile", default="quick", choices=TRAIN_PROFILES)
    p.add_argument("--no-protocol-b", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--max-accuracy-samples", type=int, default=None)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("ablate", help="Run A0-A6 ablations in parameter-matched and natural capacity")
    p.add_argument("--dataset", default="shakespeare", choices=ALL_DATASETS)
    p.add_argument("--profile", default="quick", choices=("smoke", "quick", "standard", "research"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-natural", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("efficiency", help="Measure training step time, generation latency and model size")
    p.add_argument("--dataset", default="shakespeare", choices=ALL_DATASETS)
    p.add_argument("--models", default="ultron,nanogpt,lstm,gru,rnn")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_efficiency)

    p = sub.add_parser("analyze", help="Paired multi-seed statistical analysis of results/comparison.json")
    p.add_argument("--comparison", default="results/comparison.json")
    p.add_argument("--reference-model", default="ultron")
    p.add_argument("--baseline-model", default="nanogpt")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("visualize", help="Generate the 16 research charts as PNG and SVG")
    p.set_defaults(func=cmd_visualize)

    p = sub.add_parser("report", help="Generate reports/ULTRON_CDFN_RESEARCH_REPORT.md from results")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("all", help="Run the full end-to-end pipeline (setup + all benchmark stages + charts + report)")
    p.add_argument("--profile", default="quick", choices=TRAIN_PROFILES)
    p.add_argument("--base-profile", default=None, choices=("smoke", "quick", "standard"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stages", default="matrix,research,ablations,efficiency,stats,charts,report")
    p.add_argument("--skip-setup", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-synthetic", action="store_true")
    p.set_defaults(func=cmd_all)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
