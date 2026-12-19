"""Measured efficiency benchmark: training step time, inference latency, memory, checkpoint size."""
from __future__ import annotations

import csv
import gc
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import psutil
import torch

from data.preprocess import get_tokenizer
from training.loss import masked_cross_entropy
from ultron.utils import atomic_write_json, hardware_info, resolve_device, set_seed

from .models import build_model_for_dataset
from .runner import ensure_parameter_matching


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _state_dict_bytes(model: torch.nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


@torch.no_grad()
def _measure_inference_latency(model, device: torch.device, prefix_lengths: Sequence[int], new_tokens: int = 16, context_length: int = 64, vocab_size: int = 64, seed: int = 0) -> Dict[str, Any]:
    model.eval()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    out: Dict[str, Any] = {}
    for L in prefix_lengths:
        prompt = torch.randint(0, vocab_size, (1, int(L)), generator=g).to(device)
        # warmup one generation
        with torch.no_grad():
            seq = prompt.clone()
            for _ in range(2):
                window = seq[:, -context_length:]
                logits = model(window)
                if isinstance(logits, dict):
                    logits = logits["logits"]
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
        _sync(device)
        started = time.perf_counter()
        repeats = 3
        with torch.no_grad():
            for _ in range(repeats):
                seq = prompt.clone()
                for _ in range(int(new_tokens)):
                    window = seq[:, -context_length:]
                    logits = model(window)
                    if isinstance(logits, dict):
                        logits = logits["logits"]
                    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    seq = torch.cat([seq, nxt], dim=1)
        _sync(device)
        elapsed = (time.perf_counter() - started) / repeats
        out[str(L)] = {
            "prefix_length": int(L),
            "generated_tokens": int(new_tokens),
            "seconds": round(elapsed, 5),
            "ms_per_generated_token": round(1000.0 * elapsed / new_tokens, 4),
            "tokens_per_second": round(new_tokens / max(elapsed, 1e-12), 2),
        }
    return out


def _measure_training_step(model, device: torch.device, batch_size: int = 32, context_length: int = 64, vocab_size: int = 64, warmup: int = 3, steps: int = 10, seed: int = 0) -> Dict[str, Any]:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    x_cpu = torch.randint(0, vocab_size, (batch_size, context_length), generator=g)
    y_cpu = torch.randint(0, vocab_size, (batch_size, context_length), generator=g)
    x = x_cpu.to(device)
    y = y_cpu.to(device)
    mask = torch.ones_like(y)
    times: List[float] = []
    for i in range(warmup + steps):
        opt.zero_grad(set_to_none=True)
        _sync(device)
        t0 = time.perf_counter()
        accepts = getattr(model, "forward_accepts_attention_mask", True)
        out = model(x, attention_mask=torch.ones_like(x)) if accepts else model(x)
        logits = out["logits"] if isinstance(out, dict) else out
        loss, _ = masked_cross_entropy(logits, y, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _sync(device)
        t1 = time.perf_counter()
        if i >= warmup:
            times.append(t1 - t0)
    mean_s = float(np.mean(times))
    tokens_per_step = int(batch_size) * int(context_length)
    return {
        "batch_size": int(batch_size),
        "context_length": int(context_length),
        "mean_step_seconds": round(mean_s, 6),
        "ms_per_step": round(1000.0 * mean_s, 4),
        "std_step_seconds": round(float(np.std(times)), 6),
        "tokens_per_step": tokens_per_step,
        "training_tokens_per_second": round(tokens_per_step / max(mean_s, 1e-12), 2),
    }


def run_efficiency_benchmark(
    dataset: str = "shakespeare",
    models: Sequence[str] = ("ultron", "nanogpt", "lstm", "gru", "rnn"),
    device: str = "auto",
    write: bool = True,
) -> Dict[str, Any]:
    ensure_parameter_matching()
    tok = get_tokenizer(dataset)
    vocab = int(tok.vocab_size)
    dev = resolve_device(device)
    # Configure the same default thread count as training (half of logical CPUs).
    frac = 0.5
    try:
        from ultron.utils import load_yaml

        frac = float(load_yaml("configs/training.yaml").get("cpu_threads_fraction", 0.5))
    except Exception:
        pass
    threads = max(1, int(round((os.cpu_count() or 2) * frac)))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    proc = psutil.Process()
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}
    for model_name in models:
        gc.collect()
        rss_before = proc.memory_info().rss
        set_seed(42)
        model, cfg, rec = build_model_for_dataset(model_name, vocab, 64, parameter_matched=True)
        model.to(dev)
        rss_after_build = proc.memory_info().rss
        params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        train_bench = _measure_training_step(model, dev, batch_size=32, context_length=64, vocab_size=vocab)
        infer_bench = _measure_inference_latency(model, dev, prefix_lengths=(8, 16, 32, 64), new_tokens=16, context_length=64, vocab_size=vocab)
        sd_bytes = _state_dict_bytes(model)
        detail = {
            "model_name": model_name,
            "dataset": dataset,
            "vocab_size": vocab,
            "trainable_parameters": params,
            "model_config": cfg.to_dict() if hasattr(cfg, "to_dict") else cfg,
            "state_dict_parameter_bytes": sd_bytes,
            "state_dict_parameter_kib": round(sd_bytes / 1024.0, 3),
            "process_rss_before_build_mb": round(rss_before / (1024**2), 2),
            "process_rss_after_build_mb": round(rss_after_build / (1024**2), 2),
            "training_step": train_bench,
            "inference_latency": infer_bench,
            "meets_target_1pct": abs(params - 10000) / 10000 <= 0.01,
            "threads": threads,
            "device": str(dev),
        }
        details[model_name] = detail
        row = {
            "model_name": model_name,
            "dataset": dataset,
            "vocab_size": vocab,
            "trainable_parameters": params,
            "state_dict_parameter_bytes": sd_bytes,
            "training_ms_per_step": train_bench["ms_per_step"],
            "training_tokens_per_second": train_bench["training_tokens_per_second"],
            "inference_ms_per_token_len8": infer_bench["8"]["ms_per_generated_token"],
            "inference_ms_per_token_len16": infer_bench["16"]["ms_per_generated_token"],
            "inference_ms_per_token_len32": infer_bench["32"]["ms_per_generated_token"],
            "inference_ms_per_token_len64": infer_bench["64"]["ms_per_generated_token"],
            "process_rss_after_build_mb": detail["process_rss_after_build_mb"],
        }
        rows.append(row)
        print(f"[efficiency] {model_name}: params={params} step_ms={train_bench['ms_per_step']} train_tok/s={train_bench['training_tokens_per_second']} infer_ms@64={infer_bench['64']['ms_per_generated_token']}", flush=True)
        del model
        gc.collect()
    out = {
        "schema": "ultron-efficiency-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": dataset,
        "vocab_size": vocab,
        "hardware": hardware_info(),
        "threads": threads,
        "protocol": {
            "training_step": "batch 32 x context 64, AdamW lr 1e-3, 3 warmup + 10 timed steps, CPU fp32",
            "inference": "batch 1 greedy decoding of 16 tokens without KV cache, 2 warmup + 3 timed repeats per prefix length",
            "state_dict_size": "sum(param.numel() * param.element_size()) for all parameters (fp32 bytes); excludes optimizer state",
            "memory": "process RSS from psutil after model creation on top of already-imported runtime; not a peak measurement",
        },
        "models": details,
        "rows": rows,
    }
    if write:
        atomic_write_json("results/efficiency.json", out)
        path = "results/efficiency.csv"
        if rows:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    return out
