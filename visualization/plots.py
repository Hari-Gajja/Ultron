"""Generate the sixteen ULTRON-CDFN research charts (PNG + SVG) from real results."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from ultron.utils import atomic_write_json, load_json, project_path

from .style import (
    PALETTE,
    SPLIT_COLORS,
    configure_style,
    placeholder_figure,
    save_figure,
    write_manifest,
)

PRIMARY_RUN_ULT = "primary_quick_A_shakespeare_ultron_seed42"
PRIMARY_RUN_NG = "primary_quick_A_shakespeare_nanogpt_seed42"
MODEL_ORDER = ["ultron", "nanogpt", "lstm", "gru", "rnn"]
DATASET_ORDER = ["shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"]
SYNTHETIC = ["arithmetic", "sequences", "logic", "patterns"]
NATURAL = ["shakespeare", "names", "tinystories"]
VARIANT_ORDER = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]


def _load(path: str, default: Any = None) -> Any:
    try:
        val = load_json(path, default=default)
        return default if val is None else val
    except Exception:
        return default


def _mean(vals: Sequence[float]) -> float:
    return float(np.mean(vals)) if len(vals) else float("nan")


def _std(vals: Sequence[float]) -> float:
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _rows() -> List[Dict[str, Any]]:
    comp = _load("results/comparison.json", {}) or {}
    return [r for r in comp.get("rows", []) if isinstance(r, dict)]


def _plot_01_dataset_splits(manifest: Dict[str, Any]) -> None:
    title = "Dataset split sizes"
    stats = (_load("reports/dataset_statistics.json", {}) or {}).get("datasets", {})
    present = [d for d in DATASET_ORDER if d in stats and stats[d].get("splits")]
    if not present:
        fig = placeholder_figure(title, "reports/dataset_statistics.json has no dataset splits")
        save_figure(fig, "01_dataset_splits", manifest, ["reports/dataset_statistics.json"], title)
        return
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = np.arange(len(present))
    width = 0.26
    for j, split in enumerate(("train", "validation", "test")):
        vals = []
        for ds in present:
            sp = stats[ds]["splits"].get(split, {})
            # Shakespeare splits are contiguous character slices; report characters.
            vals.append(float(sp.get("characters", 0) if ds == "shakespeare" else sp.get("samples", 0)))
        bars = ax.bar(x + (j - 1) * width, vals, width=width, label=split, color=SPLIT_COLORS[split])
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v * 1.08, f"{int(v):,}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(present, rotation=15)
    ax.set_ylabel("units (log scale)\nShakespeare = characters; others = samples/records")
    ax.set_title(title + " — contiguous/grouped splits, no cross-split leakage")
    ax.legend(ncol=3, loc="upper right")
    save_figure(fig, "01_dataset_splits", manifest, ["reports/dataset_statistics.json"], "Split sizes for all prepared datasets")


def _plot_02_tokenizer_vocab(manifest: Dict[str, Any]) -> None:
    title = "Tokenizer vocabularies vs 64-token budget"
    tok_manifest = _load("datasets/manifests/tokenizer_manifest.json", {}) or {}
    present = [d for d in DATASET_ORDER if d in tok_manifest and isinstance(tok_manifest[d], dict)]
    if not present:
        fig = placeholder_figure(title, "tokenizer manifest unavailable")
        save_figure(fig, "02_tokenizer_vocab", manifest, ["datasets/manifests/tokenizer_manifest.json"], title)
        return
    vocab = [int(tok_manifest[d].get("vocab_size", 0)) for d in present]
    native = [int(tok_manifest[d].get("native_unique_chars", max(0, v - 4))) for d, v in zip(present, vocab)]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(present))
    bars = ax.bar(x - 0.18, vocab, width=0.36, label="final vocab size (incl. 4 specials)", color="#4c78a8")
    ax.bar(x + 0.18, native, width=0.36, label="native unique characters (train only)", color="#f58518")
    ax.axhline(64, color="#d62728", linestyle="--", linewidth=1.4, label="default 64-token budget")
    for b, v in zip(bars, vocab):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, str(v), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(present, rotation=15)
    ax.set_ylabel("tokens")
    ax.set_ylim(0, max(max(vocab, default=64), 64) + 12)
    ax.set_title(title + " — full character coverage; hidden widths compensate")
    ax.legend(loc="upper left")
    save_figure(fig, "02_tokenizer_vocab", manifest, ["datasets/manifests/tokenizer_manifest.json", "reports/dataset_statistics.json"], "Actual tokenizer vocab sizes built from training splits")


def _read_history(run_id: str) -> Optional[List[Dict[str, str]]]:
    p = project_path("results", "training", f"{run_id}_history.csv")
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _plot_03_training_curves(manifest: Dict[str, Any]) -> None:
    title = "Training and validation loss — primary seed 42"
    ult = _read_history(PRIMARY_RUN_ULT)
    ng = _read_history(PRIMARY_RUN_NG)
    if ult is None and ng is None:
        fig = placeholder_figure(title, "primary training histories are not available yet")
        save_figure(fig, "03_training_curves", manifest, [], title)
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for run_id, hist, color in ((PRIMARY_RUN_ULT, ult, PALETTE["ultron"]), (PRIMARY_RUN_NG, ng, PALETTE["nanogpt"])):
        if not hist:
            continue
        tr = [(int(r["step"]), float(r["train_loss"])) for r in hist if r.get("event") == "train" and r.get("train_loss")]
        ev = [(int(r["step"]), float(r["val_loss"])) for r in hist if r.get("event") == "eval" and r.get("val_loss")]
        label = "ULTRON-CDFN" if "ultron" in run_id else "nanoGPT"
        if tr:
            axes[0].plot([s for s, _ in tr], [v for _, v in tr], color=color, label=label, linewidth=1.6)
        if ev:
            axes[1].plot([s for s, _ in ev], [v for _, v in ev], marker="o", markersize=3, color=color, label=label, linewidth=1.5)
    for ax, subtitle in zip(axes, ("Training loss (logging intervals)", "Validation loss (fixed windows)")):
        ax.set_title(subtitle)
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("cross-entropy loss (nats/token)")
        ax.legend()
    fig.suptitle(title, y=1.02)
    save_figure(
        fig,
        "03_training_curves",
        manifest,
        [f"results/training/{PRIMARY_RUN_ULT}_history.csv", f"results/training/{PRIMARY_RUN_NG}_history.csv"],
        "Training/validation loss curves from actual seed-42 quick-profile histories",
    )


def _plot_04_validation_by_seed(manifest: Dict[str, Any]) -> None:
    title = "Validation perplexity by seed (Shakespeare, Protocol A)"
    rows = [r for r in _rows() if r.get("dataset") == "shakespeare" and r.get("protocol") == "A_token_matched" and r.get("model_name") in ("ultron", "nanogpt") and r.get("status") == "ok"]
    data: Dict[str, Dict[int, float]] = defaultdict(dict)
    for r in rows:
        if r.get("validation_perplexity") is not None:
            data[r["model_name"]][int(r["seed"])] = float(r["validation_perplexity"])
    seeds = sorted({s for d in data.values() for s in d})
    if not seeds:
        fig = placeholder_figure(title, "no multi-seed validation perplexity rows available")
        save_figure(fig, "04_validation_ppl_by_seed", manifest, ["results/comparison.json"], title)
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(seeds))
    width = 0.36
    for j, m in enumerate(("ultron", "nanogpt")):
        vals = [data.get(m, {}).get(s, np.nan) for s in seeds]
        bars = ax.bar(x + (j - 0.5) * width, vals, width=width, label=("ULTRON-CDFN" if m == "ultron" else "nanoGPT"), color=PALETTE[m])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("random seed")
    ax.set_ylabel("validation perplexity")
    ax.set_title(title)
    ax.legend()
    save_figure(fig, "04_validation_ppl_by_seed", manifest, ["results/comparison.json"], "Validation perplexity per seed for ULTRON and nanoGPT")


def _plot_05_test_perplexity_primary(manifest: Dict[str, Any]) -> None:
    title = "Test perplexity — Shakespeare Protocol A"
    rows = [r for r in _rows() if r.get("dataset") == "shakespeare" and r.get("protocol") == "A_token_matched" and r.get("status") == "ok" and r.get("test_perplexity") is not None]
    if not rows:
        fig = placeholder_figure(title, "no Protocol A test perplexities available")
        save_figure(fig, "05_test_perplexity_primary", manifest, ["results/comparison.json"], title)
        return
    models = [m for m in MODEL_ORDER if any(r["model_name"] == m for r in rows)]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    xs = np.arange(len(models))
    for i, m in enumerate(models):
        vals = [float(r["test_perplexity"]) for r in rows if r["model_name"] == m]
        mean, std = _mean(vals), _std(vals)
        ax.bar(i, mean, yerr=std, capsize=4, color=PALETTE.get(m, "#888888"), alpha=0.85, label=f"{m} (n={len(vals)})")
        ax.scatter([i] * len(vals), vals, color="black", s=14, zorder=3)
        ax.text(i, mean + (std if len(vals) > 1 else 0) + 0.3, f"{mean:.2f}\nn={len(vals)}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(models)
    ax.set_ylabel("test perplexity (lower is better)")
    ax.set_title(title + " — mean ± sample std, individual seeds shown")
    ax.legend(loc="upper right", fontsize=8)
    save_figure(fig, "05_test_perplexity_primary", manifest, ["results/comparison.json"], "Test perplexity by model on Shakespeare Protocol A")


def _plot_06_protocol_ab(manifest: Dict[str, Any]) -> None:
    title = "Protocol A (token-matched) vs Protocol B (compute-matched)"
    rows = [r for r in _rows() if r.get("dataset") == "shakespeare" and r.get("status") == "ok"]
    models = [m for m in MODEL_ORDER if any(r["model_name"] == m for r in rows)]
    if not models:
        fig = placeholder_figure(title, "no protocol comparison rows available")
        save_figure(fig, "06_protocol_token_vs_compute_matched", manifest, ["results/comparison.json"], title)
        return
    protocols = ["A_token_matched", "B_compute_matched"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    x = np.arange(len(models))
    width = 0.37
    for j, proto in enumerate(protocols):
        ppls, steps = [], []
        for m in models:
            sel = [r for r in rows if r["model_name"] == m and r["protocol"] == proto and r.get("test_perplexity") is not None]
            ppls.append(_mean([float(r["test_perplexity"]) for r in sel]) if sel else np.nan)
            st = [float(r.get("steps_completed", 0)) for r in sel if r.get("steps_completed") is not None]
            steps.append(_mean(st) if st else np.nan)
        color = "#4c78a8" if proto == protocols[0] else "#e45756"
        label = "A: token-matched" if proto == protocols[0] else "B: compute-matched"
        bars = axes[0].bar(x + (j - 0.5) * width, ppls, width=width, color=color, label=label)
        for b, v in zip(bars, ppls):
            if np.isfinite(v):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        bars2 = axes[1].bar(x + (j - 0.5) * width, steps, width=width, color=color, label=label)
        for b, v in zip(bars2, steps):
            if np.isfinite(v):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    for ax, ylabel, sub in (
        (axes[0], "test perplexity (lower is better)", "Test perplexity by protocol"),
        (axes[1], "completed optimizer steps (mean across seeds)", "Step budget executed"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(sub)
        ax.legend(fontsize=7.5)
    fig.suptitle(title + " — ULTRON B reuses its A run", y=1.02)
    save_figure(fig, "06_protocol_token_vs_compute_matched", manifest, ["results/comparison.json"], "Token-matched vs compute-matched protocol outcomes")


def _plot_07_natural_datasets(manifest: Dict[str, Any]) -> None:
    title = "Natural-language comparison (seed 42, Protocol A)"
    rows = [
        r for r in _rows()
        if r.get("dataset") in NATURAL and r.get("model_name") in ("ultron", "nanogpt")
        and r.get("protocol") == "A_token_matched" and r.get("status") == "ok" and r.get("test_perplexity") is not None
    ]
    present = [d for d in NATURAL if any(r["dataset"] == d for r in rows)]
    if not present:
        fig = placeholder_figure(title, "natural-dataset comparison rows unavailable")
        save_figure(fig, "07_natural_datasets_comparison", manifest, ["results/comparison.json"], title)
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(present))
    width = 0.36
    for j, m in enumerate(("ultron", "nanogpt")):
        vals = []
        counts = []
        for ds in present:
            sel = [r for r in rows if r["dataset"] == ds and r["model_name"] == m]
            # Prefer seed 42 when several seeds exist.
            s42 = [r for r in sel if int(r["seed"]) == 42]
            use = s42 or sel
            vals.append(_mean([float(r["test_perplexity"]) for r in use]) if use else np.nan)
            counts.append(len(use))
        bars = ax.bar(x + (j - 0.5) * width, vals, width=width, color=PALETTE[m], label=("ULTRON-CDFN" if m == "ultron" else "nanoGPT"))
        for b, v, n in zip(bars, vals, counts):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + (0.3 if v > 15 else 0.08), f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(present)
    ax.set_ylabel("test perplexity (lower is better)")
    ax.set_title(title)
    ax.legend()
    save_figure(fig, "07_natural_datasets_comparison", manifest, ["results/comparison.json"], "ULTRON vs nanoGPT test perplexity across natural-language datasets")


def _synthetic_rows() -> List[Dict[str, Any]]:
    return [
        r for r in _rows()
        if r.get("dataset") in SYNTHETIC and r.get("model_name") in ("ultron", "nanogpt")
        and r.get("protocol") == "A_token_matched" and r.get("status") == "ok"
    ]


def _plot_08_synthetic_accuracy(manifest: Dict[str, Any]) -> None:
    title = "Synthetic task exact-match accuracy (seed 42)"
    rows = _synthetic_rows()
    present = [d for d in SYNTHETIC if any(r["dataset"] == d for r in rows)]
    if not present:
        fig = placeholder_figure(title, "synthetic task accuracy rows unavailable")
        save_figure(fig, "08_synthetic_task_accuracy", manifest, ["results/comparison.json"], title)
        return
    fig, ax = plt.subplots(figsize=(9.4, 4.3))
    x = np.arange(len(present))
    width = 0.2
    series = [
        ("ultron", "test_exact_match_accuracy", "ULTRON test", PALETTE["ultron"], 1.0),
        ("ultron", "ood_exact_match_accuracy", "ULTRON OOD", PALETTE["ultron"], 0.45),
        ("nanogpt", "test_exact_match_accuracy", "nanoGPT test", PALETTE["nanogpt"], 1.0),
        ("nanogpt", "ood_exact_match_accuracy", "nanoGPT OOD", PALETTE["nanogpt"], 0.45),
    ]
    max_val = 0.0
    for j, (model, field, label, color, alpha) in enumerate(series):
        vals = []
        for ds in present:
            sel = [r for r in rows if r["dataset"] == ds and r["model_name"] == model and r.get(field) is not None]
            s42 = [r for r in sel if int(r["seed"]) == 42]
            use = s42 or sel
            vals.append(_mean([float(r[field]) for r in use]) if use else np.nan)
        bars = ax.bar(x + (j - 1.5) * width, vals, width=width, color=color, alpha=alpha, label=label)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                max_val = max(max_val, v)
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(present)
    ax.set_ylabel("greedy exact-match accuracy")
    ax.set_ylim(0, max(0.05, max_val * 1.25))
    ax.set_title(title + " — answers scored exactly, answer-only loss mask")
    ax.legend(ncol=2, fontsize=7.5)
    save_figure(fig, "08_synthetic_task_accuracy", manifest, ["results/comparison.json"], "Exact-match accuracy on synthetic test and OOD splits")


def _plot_09_ood_gap(manifest: Dict[str, Any]) -> None:
    title = "In-distribution vs out-of-distribution generalization"
    rows = _synthetic_rows()
    present = [d for d in SYNTHETIC if any(r["dataset"] == d for r in rows)]
    if not present:
        fig = placeholder_figure(title, "synthetic generalization rows unavailable")
        save_figure(fig, "09_ood_generalization_gap", manifest, ["results/comparison.json"], title)
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    x = np.arange(len(present))
    width = 0.36
    for j, m in enumerate(("ultron", "nanogpt")):
        loss_gap, acc_gap = [], []
        for ds in present:
            sel = [r for r in rows if r["dataset"] == ds and r["model_name"] == m]
            s42 = [r for r in sel if int(r["seed"]) == 42]
            use = s42 or sel
            lg = [float(r["ood_loss"]) - float(r["test_loss"]) for r in use if r.get("ood_loss") is not None and r.get("test_loss") is not None]
            ag = [float(r["test_exact_match_accuracy"]) - float(r["ood_exact_match_accuracy"]) for r in use if r.get("test_exact_match_accuracy") is not None and r.get("ood_exact_match_accuracy") is not None]
            loss_gap.append(_mean(lg) if lg else np.nan)
            acc_gap.append(_mean(ag) if ag else np.nan)
        label = "ULTRON-CDFN" if m == "ultron" else "nanoGPT"
        bars = axes[0].bar(x + (j - 0.5) * width, loss_gap, width=width, color=PALETTE[m], label=label)
        for b, v in zip(bars, loss_gap):
            if np.isfinite(v):
                axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
        bars2 = axes[1].bar(x + (j - 0.5) * width, acc_gap, width=width, color=PALETTE[m], label=label)
        for b, v in zip(bars2, acc_gap):
            if np.isfinite(v):
                axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Loss gap: OOD − test (lower is better)")
    axes[0].set_ylabel("Δ cross-entropy (nats/token)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Accuracy drop: test − OOD")
    axes[1].set_ylabel("Δ exact-match accuracy")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(present, rotation=15)
        ax.legend(fontsize=7.5)
    fig.suptitle(title, y=1.02)
    save_figure(fig, "09_ood_generalization_gap", manifest, ["results/comparison.json"], "OOD loss gap and accuracy drop for synthetic tasks")


def _plot_10_ablations(manifest: Dict[str, Any]) -> None:
    title = "Ablation study (Shakespeare, seed 42)"
    abl = _load("results/ablations.json", {}) or {}
    rows = [r for r in abl.get("rows", []) if r.get("test_perplexity") is not None]
    if not rows:
        fig = placeholder_figure(title, "results/ablations.json is unavailable")
        save_figure(fig, "10_ablation_perplexity", manifest, ["results/ablations.json"], title)
        return
    variants = [v for v in VARIANT_ORDER if any(r.get("variant") == v for r in rows)]
    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    x = np.arange(len(variants))
    width = 0.36
    for j, (mode, label, color) in enumerate(
        (("matched", "Parameter-matched (~10k)", "#4c78a8"), ("natural", "Natural capacity (flags only)", "#f58518"))
    ):
        vals = []
        for v in variants:
            sel = [r for r in rows if r.get("variant") == v and r.get("capacity_mode") == mode]
            vals.append(float(sel[0]["test_perplexity"]) if sel else np.nan)
        bars = ax.bar(x + (j - 0.5) * width, vals, width=width, color=color, label=label)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_xlabel("ablation variant")
    ax.set_ylabel("test perplexity (lower is better)")
    ax.set_title(title + " — mean test perplexity")
    ax.legend(fontsize=8)
    save_figure(fig, "10_ablation_perplexity", manifest, ["results/ablations.json"], "Test perplexity for A0-A6 parameter-matched and natural variants")


def _primary_ultron_eval() -> Optional[Dict[str, Any]]:
    candidates = [
        f"results/eval/{PRIMARY_RUN_ULT}_eval.json",
        "results/eval/smoke_test_ultron_eval.json",
    ]
    for c in candidates:
        d = _load(c, None)
        if isinstance(d, dict):
            return d
    eval_dir = project_path("results", "eval")
    if eval_dir.exists():
        for p in sorted(eval_dir.glob("*shakespeare*ultron*_eval.json")):
            d = _load(str(p), None)
            if isinstance(d, dict):
                return d
    return None


def _plot_11_gate_histogram(manifest: Dict[str, Any]) -> None:
    title = "Adaptive gate distribution (validation probe)"
    ev = _primary_ultron_eval()
    gate = (ev or {}).get("gate_analysis") or {}
    if gate.get("status") != "ok" or not gate.get("histogram"):
        fig = placeholder_figure(title, "no trained adaptive-gate diagnostics available")
        save_figure(fig, "11_gate_histogram", manifest, ["results/eval"], title)
        return
    hist = gate["histogram"]
    counts = np.asarray(hist["counts"], dtype=float)
    edges = np.asarray(hist["edges"], dtype=float)
    widths = np.diff(edges)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(edges[:-1], counts / max(1.0, counts.sum()), width=widths, align="edge", color="#4c78a8", edgecolor="white", alpha=0.9)
    mean = float(gate.get("mean", 0.0))
    ax.axvline(mean, color="#d62728", linestyle="--", linewidth=1.6, label=f"mean = {mean:.4f}")
    ax.axvline(float(gate.get("quantiles", {}).get("5", mean)), color="#666666", linestyle=":", linewidth=1.0, label="5th / 95th percentile")
    ax.axvline(float(gate.get("quantiles", {}).get("95", mean)), color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xlim(0, 1)
    ax.set_xlabel("gate value G = sigmoid(Wg[h,P,Q] + bg)")
    ax.set_ylabel("fraction of valid tokens")
    ax.set_title(title + f" — saturation (<0.05 or >0.95): {float(gate.get('saturation_total', 0))*100:.1f}%")
    ax.legend()
    save_figure(fig, "11_gate_histogram", manifest, [f"results/eval/{PRIMARY_RUN_ULT}_eval.json"], "Histogram of learned adaptive gate values")


def _plot_12_gate_position(manifest: Dict[str, Any]) -> None:
    title = "Gate value across sequence positions"
    ev = _primary_ultron_eval()
    gate = (ev or {}).get("gate_analysis") or {}
    vals = gate.get("per_position_mean") if gate.get("status") == "ok" else None
    if not vals:
        fig = placeholder_figure(title, "no per-position gate diagnostics available")
        save_figure(fig, "12_gate_by_position", manifest, ["results/eval"], title)
        return
    vals_arr = np.asarray(vals, dtype=float)
    pos = np.arange(len(vals_arr))
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(pos, vals_arr, color="#4c78a8", marker="o", markersize=3, linewidth=1.6)
    ax.axhline(float(gate.get("mean", float(np.mean(vals_arr)))), color="#d62728", linestyle="--", linewidth=1.2, label=f"overall mean {float(gate.get('mean', 0)):.4f}")
    ax.set_xlabel("token position within 64-token validation windows")
    ax.set_ylabel("mean gate value")
    lo = max(0.0, float(np.nanmin(vals_arr)) - 0.03)
    hi = min(1.0, float(np.nanmax(vals_arr)) + 0.02)
    if hi > lo:
        ax.set_ylim(lo, hi)
    ax.set_title(title)
    ax.legend()
    save_figure(fig, "12_gate_by_position", manifest, [f"results/eval/{PRIMARY_RUN_ULT}_eval.json"], "Mean gate value per token position")


def _plot_13_gradient_groups(manifest: Dict[str, Any]) -> None:
    title = "Gradient norm by module group (fixed validation batch)"
    ev = _primary_ultron_eval()
    grad = (ev or {}).get("gradient_analysis") or {}
    groups = grad.get("groups") if isinstance(grad, dict) else None
    if not groups:
        fig = placeholder_figure(title, "no gradient-flow diagnostics available")
        save_figure(fig, "13_gradient_norms_by_component", manifest, ["results/eval"], title)
        return
    items = sorted(groups.items(), key=lambda kv: float(kv[1].get("grad_norm", 0.0)))
    names = [k for k, _ in items]
    norms = [max(float(v.get("grad_norm", 0.0)), 1e-12) for _, v in items]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    colors = ["#4c78a8" if n > 0 else "#cccccc" for n in norms]
    bars = ax.barh(names, norms, color=colors)
    ax.set_xscale("log")
    for b, (_, v) in zip(bars, items):
        ax.text(float(v.get("grad_norm", 0.0)) * 1.15, b.get_y() + b.get_height() / 2, f"{float(v.get('grad_norm', 0.0)):.3e}", va="center", fontsize=7.5)
    ax.set_xlabel("L2 gradient norm (log scale)")
    ax.set_title(title + f" — total grad norm {float(grad.get('total_grad_norm_l2', 0.0)):.3e}, loss {float(grad.get('loss', 0.0)):.3f}")
    save_figure(fig, "13_gradient_norms_by_component", manifest, [f"results/eval/{PRIMARY_RUN_ULT}_eval.json"], "Per-component gradient norms for the trained ULTRON model")


def _plot_14_parameter_allocation(manifest: Dict[str, Any]) -> None:
    title = "Default ULTRON-CDFN parameter allocation (10,015 trainable params)"
    try:
        from ultron.model import ULTRONCDFN, UltronConfig

        model = ULTRONCDFN(UltronConfig())
        breakdown = model.parameter_breakdown()
        atomic_write_json(
            "results/parameter_breakdown.json",
            {"total_trainable_parameters": model.num_trainable_parameters(), "components": breakdown, "shapes": model.shape_summary()},
        )
    except Exception as exc:
        fig = placeholder_figure(title, f"could not instantiate canonical model: {type(exc).__name__}: {exc}")
        save_figure(fig, "14_parameter_allocation", manifest, [], title)
        return
    labels = [f"{r['component']} ({r['parameters']:,}, {r['percentage']:.1f}%)" for r in breakdown]
    vals = [int(r["parameters"]) for r in breakdown]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = plt.cm.tab20(np.linspace(0, 1, len(vals)))
    wedges, _ = ax.pie(vals, colors=colors, startangle=90, counterclock=False, wedgeprops={"linewidth": 0.8, "edgecolor": "white"})
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    ax.set_title(title)
    ax.axis("equal")
    save_figure(fig, "14_parameter_allocation", manifest, ["results/parameter_breakdown.json"], "Trainable parameter breakdown of the canonical vocab-64 ULTRON-CDFN")


def _plot_15_efficiency_training(manifest: Dict[str, Any]) -> None:
    title = "Training-step efficiency (batch 32 × context 64, CPU, fp32)"
    eff = _load("results/efficiency.json", {}) or {}
    rows = eff.get("rows", [])
    if not rows:
        fig = placeholder_figure(title, "results/efficiency.json unavailable")
        save_figure(fig, "15_efficiency_training_throughput", manifest, ["results/efficiency.json"], title)
        return
    models = [r["model_name"] for r in rows]
    ms = [float(r.get("training_ms_per_step", 0.0)) for r in rows]
    tps = [float(r.get("training_tokens_per_second", 0.0)) for r in rows]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    bars = axes[0].bar(x, ms, color=[PALETTE.get(m, "#888888") for m in models])
    for b, v in zip(bars, ms):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15)
    axes[0].set_ylabel("milliseconds per step (lower is better)")
    axes[0].set_title("Wall time per optimizer step")
    bars2 = axes[1].bar(x, tps, color=[PALETTE.get(m, "#888888") for m in models])
    for b, v in zip(bars2, tps):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(tps) * 0.01, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15)
    axes[1].set_ylabel("training tokens/second (higher is better)")
    axes[1].set_title("Effective throughput")
    fig.suptitle(title + f" — threads={eff.get('threads')}, device={eff.get('hardware', {}).get('device_used')}", y=1.02)
    save_figure(fig, "15_efficiency_training_throughput", manifest, ["results/efficiency.json"], "Measured training step time and throughput")


def _plot_16_efficiency_inference(manifest: Dict[str, Any]) -> None:
    title = "Greedy autoregressive decoding latency (no KV cache, batch 1)"
    eff = _load("results/efficiency.json", {}) or {}
    rows = eff.get("rows", [])
    if not rows:
        fig = placeholder_figure(title, "results/efficiency.json unavailable")
        save_figure(fig, "16_efficiency_inference_latency", manifest, ["results/efficiency.json"], title)
        return
    lengths = [8, 16, 32, 64]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for r in rows:
        m = r["model_name"]
        ys = [float(r.get(f"inference_ms_per_token_len{L}", np.nan)) for L in lengths]
        ax.plot(lengths, ys, marker="o", linewidth=1.6, label=m, color=PALETTE.get(m, None))
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(L) for L in lengths])
    ax.set_xlabel("prompt prefix length (tokens)")
    ax.set_ylabel("milliseconds per generated token (lower is better)")
    ax.set_title(title + " — 16 generated tokens, 3 timed repeats")
    ax.legend()
    save_figure(fig, "16_efficiency_inference_latency", manifest, ["results/efficiency.json"], "Inference latency as prefix length grows")


CHART_FUNCTIONS = [
    ("01_dataset_splits", _plot_01_dataset_splits),
    ("02_tokenizer_vocab", _plot_02_tokenizer_vocab),
    ("03_training_curves", _plot_03_training_curves),
    ("04_validation_ppl_by_seed", _plot_04_validation_by_seed),
    ("05_test_perplexity_primary", _plot_05_test_perplexity_primary),
    ("06_protocol_token_vs_compute_matched", _plot_06_protocol_ab),
    ("07_natural_datasets_comparison", _plot_07_natural_datasets),
    ("08_synthetic_task_accuracy", _plot_08_synthetic_accuracy),
    ("09_ood_generalization_gap", _plot_09_ood_gap),
    ("10_ablation_perplexity", _plot_10_ablations),
    ("11_gate_histogram", _plot_11_gate_histogram),
    ("12_gate_by_position", _plot_12_gate_position),
    ("13_gradient_norms_by_component", _plot_13_gradient_groups),
    ("14_parameter_allocation", _plot_14_parameter_allocation),
    ("15_efficiency_training_throughput", _plot_15_efficiency_training),
    ("16_efficiency_inference_latency", _plot_16_efficiency_inference),
]


def generate_all_charts(write: bool = True) -> Dict[str, Any]:
    configure_style()
    manifest: Dict[str, Any] = {
        "schema": "ultron-charts-manifest-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "charts": [],
    }
    for name, fn in CHART_FUNCTIONS:
        fn(manifest)
    manifest["count"] = len(manifest["charts"])
    manifest["formats"] = ["png", "svg"]
    if write:
        write_manifest(manifest)
    return manifest
