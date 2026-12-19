"""Generic reproducible training loop used by ULTRON and all baselines."""
from __future__ import annotations

import copy
import json
import math
import os
import signal
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from ultron.utils import (
    atomic_write_json,
    configure_cpu_threads,
    hardware_info,
    load_yaml,
    project_path,
    resolve_device,
    set_seed,
)

from .checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from .logger import TrainingLogger
from .loss import masked_cross_entropy, perplexity_from_loss
from .optimizer import build_optimizer, optimizer_summary
from .scheduler import WarmupCosineScheduler


@dataclass
class TrainingConfig:
    run_id: str = "run"
    dataset: str = "shakespeare"
    model_name: str = "ultron"
    seed: int = 42
    profile: str = "custom"
    max_steps: int = 5000
    batch_size: int = 32
    context_length: int = 64
    lr: float = 1e-3
    minimum_lr: float = 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    warmup_steps: int = 100
    gradient_clipping: float = 1.0
    evaluation_interval: int = 100
    logging_interval: int = 25
    checkpointing_interval: int = 500
    precision: str = "fp32"
    device: str = "auto"
    threads: Optional[int] = None
    max_eval_batches: int = 50
    max_test_batches: int = 100
    eval_batch_size: int = 32
    early_stopping_patience: Optional[int] = None
    save_checkpoints: bool = True
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    results_dir: str = "results/training"
    resume_from: Optional[str] = None
    max_wall_time_seconds: Optional[float] = None
    tensorboard: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


def load_training_config(profile: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> TrainingConfig:
    """Merge configs/training.yaml defaults, selected profile and explicit overrides."""
    raw = load_yaml("configs/training.yaml")
    merged: Dict[str, Any] = {}
    mapping = {
        "optimizer": None,
        "learning_rate": "lr",
        "weight_decay": "weight_decay",
        "beta1": "beta1",
        "beta2": "beta2",
        "epsilon": "eps",
        "batch_size": "batch_size",
        "context_length": "context_length",
        "gradient_clipping": "gradient_clipping",
        "warmup_steps": "warmup_steps",
        "max_steps": "max_steps",
        "evaluation_interval": "evaluation_interval",
        "logging_interval": "logging_interval",
        "checkpoint_interval": "checkpointing_interval",
        "minimum_learning_rate": "minimum_lr",
        "precision": "precision",
        "seed": "seed",
        "max_eval_batches": "max_eval_batches",
        "max_test_batches": "max_test_batches",
        "early_stopping_patience": "early_stopping_patience",
    }
    for src, dst in mapping.items():
        if dst and src in raw and raw[src] is not None:
            merged[dst] = raw[src]
    if raw.get("cpu_threads_fraction") is not None:
        # Threads are resolved in Trainer from the fraction / hardware.
        merged["_cpu_threads_fraction"] = raw["cpu_threads_fraction"]
    prof = None
    if profile:
        profiles = raw.get("profiles", {})
        if profile not in profiles:
            raise KeyError(f"Unknown training profile {profile!r}; available: {sorted(profiles)}")
        prof = profiles[profile]
        for k, v in prof.items():
            if k == "checkpoint_interval":
                merged["checkpointing_interval"] = v
            elif k == "seeds":
                continue
            elif k in {f.name for f in fields(TrainingConfig)}:
                merged[k] = v
        merged["profile"] = profile
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
    merged.pop("_cpu_threads_fraction", None)
    if not merged.get("profile"):
        merged["profile"] = profile or "custom"
    return TrainingConfig.from_dict(merged)


def _forward_logits(model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    accepts_mask = getattr(model, "forward_accepts_attention_mask", True)
    if accepts_mask:
        out = model(input_ids, attention_mask=attention_mask)
    else:
        out = model(input_ids)
    if isinstance(out, dict):
        out = out["logits"]
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Model forward returned {type(out).__name__}, expected Tensor or dict with 'logits'")
    return out


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Exact token-weighted masked cross-entropy and perplexity over fixed batches."""
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    n_tokens = 0
    n_correct = 0
    n_batches = 0
    started = time.perf_counter()
    use = batches if max_batches is None else batches[: int(max_batches)]
    for batch in use:
        b = {k: v.to(device) for k, v in batch.items()}
        logits = _forward_logits(model, b)
        loss, stats = masked_cross_entropy(logits, b["targets"], b.get("loss_mask"), reduction="sum")
        val = float(loss.detach().cpu().item())
        if not math.isfinite(val):
            val = float("inf")
        loss_sum += val
        n_tokens += int(stats["n_tokens"].item())
        mask = b.get("loss_mask")
        pred = logits.argmax(dim=-1)
        valid = b["targets"] != -100
        if mask is not None:
            valid = valid & mask.bool()
        n_correct += int(((pred == b["targets"]) & valid).sum().item())
        n_batches += 1
    if was_training:
        model.train()
    loss = loss_sum / max(1, n_tokens) if n_tokens else float("inf")
    return {
        "loss": float(loss),
        "perplexity": perplexity_from_loss(loss) if math.isfinite(loss) else float("inf"),
        "tokens": int(n_tokens),
        "batches": int(n_batches),
        "accuracy": (n_correct / n_tokens) if n_tokens else 0.0,
        "seconds": round(time.perf_counter() - started, 4),
    }


class Trainer:
    """Single-optimizer, single-loss trainer with evaluation, checkpoint and resume."""

    def __init__(
        self,
        model: nn.Module,
        source: Any,
        config: TrainingConfig,
        tokenizer: Any = None,
        model_config: Any = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[WarmupCosineScheduler] = None,
        rng: Optional[np.random.Generator] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config
        self.model = model
        self.source = source
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.verbose = verbose
        self.device = resolve_device(config.device)
        frac = float(load_yaml("configs/training.yaml").get("cpu_threads_fraction", 0.5))
        default_threads = max(1, int(round((os.cpu_count() or 2) * frac)))
        self.threads = configure_cpu_threads(config.threads if config.threads is not None else default_threads)
        set_seed(int(config.seed))
        self.model.to(self.device)
        self.model.train()
        self.optimizer = optimizer or build_optimizer(
            self.model,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
        self.scheduler = scheduler or WarmupCosineScheduler(
            base_lr=config.lr,
            minimum_lr=config.minimum_lr,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
        )
        self.rng = rng if rng is not None else np.random.default_rng(int(config.seed) * 1000003 + 17)
        self.start_step = 0
        self.best_val_loss: Optional[float] = None
        self.evals_without_improvement = 0
        self.logger = TrainingLogger(
            config.run_id,
            log_dir=config.log_dir,
            csv_dir=Path(config.results_dir),
            tensorboard=config.tensorboard,
        )
        self.ckpt_dir = Path(config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._interrupt_requested = False
        self._old_sigint = None
        self.resumed = False
        if config.resume_from:
            self._resume(config.resume_from)

    # ------------------------------------------------------------------
    def _resume(self, path: str) -> None:
        ckpt = load_checkpoint(path, map_location="cpu")
        if ckpt.get("model_name") and ckpt["model_name"] != self.config.model_name:
            raise ValueError(
                f"Checkpoint model_name {ckpt['model_name']!r} != current {self.config.model_name!r}"
            )
        self.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.start_step = int(ckpt.get("step", 0))
        self.best_val_loss = ckpt.get("best_val_loss")
        restore_rng_state(ckpt.get("rng_state", {}), self.rng)
        # Re-apply current scheduler settings for the (possibly extended) budget.
        self.scheduler = WarmupCosineScheduler(
            base_lr=self.config.lr,
            minimum_lr=self.config.minimum_lr,
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
        )
        self.resumed = True
        self.logger.log(
            "resumed",
            step=self.start_step,
            checkpoint=str(path),
            best_val_loss=self.best_val_loss,
        )

    def _handle_sigint(self, signum, frame) -> None:  # pragma: no cover - signal path
        self._interrupt_requested = True
        if self.verbose:
            print("\n[ULTRON] Interrupt received; finishing current step and saving checkpoint...", flush=True)

    def _eval_batches(self) -> List[Dict[str, torch.Tensor]]:
        if hasattr(self.source, "fixed_eval_batches"):
            return self.source.fixed_eval_batches(self.config.eval_batch_size, self.config.max_eval_batches)
        if hasattr(self.source, "eval_batches"):
            return self.source.eval_batches(self.config.eval_batch_size, self.config.max_eval_batches)
        raise TypeError("Data source does not expose fixed_eval_batches() or eval_batches()")

    def _save(self, tag: str, step: int, extra: Optional[Dict[str, Any]] = None) -> str:
        path = self.ckpt_dir / f"{self.config.run_id}_{tag}.pt"
        payload_extra = {
            "dataset": self.config.dataset,
            "seed": self.config.seed,
            "profile": self.config.profile,
            "run_id": self.config.run_id,
            **(extra or {}),
        }
        save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=step,
            model_name=self.config.model_name,
            model_config=self.model_config,
            training_config=self.config,
            tokenizer_dict=self.tokenizer.to_dict() if hasattr(self.tokenizer, "to_dict") else None,
            rng=self.rng,
            best_val_loss=self.best_val_loss,
            extra=payload_extra,
        )
        return str(path)

    # ------------------------------------------------------------------
    def train(self) -> Dict[str, Any]:
        cfg = self.config
        self._old_sigint = signal.getsignal(signal.SIGINT)
        try:
            signal.signal(signal.SIGINT, self._handle_sigint)
        except Exception:
            self._old_sigint = None
        model_params = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        self.logger.log(
            "start",
            run_id=cfg.run_id,
            model_name=cfg.model_name,
            dataset=cfg.dataset,
            seed=cfg.seed,
            profile=cfg.profile,
            max_steps=cfg.max_steps,
            start_step=self.start_step,
            batch_size=cfg.batch_size,
            context_length=cfg.context_length,
            trainable_parameters=model_params,
            device=str(self.device),
            threads=self.threads,
            optimizer=optimizer_summary(self.optimizer, self.model),
            resumed=self.resumed,
        )
        if self.verbose:
            print(
                f"[{cfg.run_id}] start {cfg.model_name} on {cfg.dataset} seed={cfg.seed} "
                f"steps={self.start_step}->{cfg.max_steps} params={model_params} device={self.device}",
                flush=True,
            )

        val_batches = self._eval_batches()
        best_val = self.best_val_loss if self.best_val_loss is not None else float("inf")
        best_ckpt: Optional[str] = None
        if best_val < float("inf") and (self.ckpt_dir / f"{cfg.run_id}_best.pt").exists():
            best_ckpt = str(self.ckpt_dir / f"{cfg.run_id}_best.pt")

        step_losses: List[float] = []
        interval_loss_sum = 0.0
        interval_loss_n = 0
        interval_grad_sum = 0.0
        interval_grad_n = 0
        interval_started = time.perf_counter()
        train_started = time.perf_counter()
        tokens_seen = 0
        supervised_tokens = 0
        nonfinite_events = 0
        oom_halvings = 0
        status = "completed"
        completed_step = self.start_step
        last_eval: Optional[Dict[str, Any]] = None
        final_train_loss: Optional[float] = None
        self.model.train()

        for step in range(self.start_step, int(cfg.max_steps)):
            if self._interrupt_requested:
                status = "interrupted"
                break
            lr = self.scheduler.configure_optimizer(self.optimizer, step)
            # In case of OOM the batch is halved and the same step retried.
            cur_bs = int(cfg.batch_size)
            batch = None
            nonfinite_loss = False
            while cur_bs >= 1:
                batch = self.source.sample_batch(cur_bs, self.rng)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                try:
                    logits = _forward_logits(self.model, batch)
                    loss, stats = masked_cross_entropy(logits, batch["targets"], batch.get("loss_mask"))
                    if not torch.isfinite(loss):
                        # Non-finite loss: discard this update and continue with
                        # the next step rather than corrupting weights.
                        self.optimizer.zero_grad(set_to_none=True)
                        nonfinite_loss = True
                        break
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    break
                except torch.cuda.OutOfMemoryError:  # pragma: no cover - CPU environment
                    oom_halvings += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_bs //= 2
                    batch = None
                except RuntimeError as exc:  # pragma: no cover - OOM text path
                    if "out of memory" in str(exc).lower():
                        oom_halvings += 1
                        self.optimizer.zero_grad(set_to_none=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        cur_bs //= 2
                        batch = None
                    else:
                        raise
            if nonfinite_loss:
                nonfinite_events += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.logger.log("skip", step=step, lr=lr, reason="nonfinite_loss")
                continue
            if batch is None:
                nonfinite_events += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.logger.log("skip", step=step, reason="unrecoverable_oom")
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg.gradient_clipping))
            gnorm_val = float(grad_norm.detach().cpu().item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
            if not math.isfinite(gnorm_val):
                nonfinite_events += 1
                self.optimizer.zero_grad(set_to_none=True)
                self.logger.log("skip", step=step, lr=lr, reason="nonfinite_grad", loss=float(loss.detach().cpu().item()))
                step_losses.append(float(loss.detach().cpu().item()))
                continue
            self.optimizer.step()
            loss_val = float(loss.detach().cpu().item())
            step_losses.append(loss_val)
            interval_loss_sum += loss_val * max(1, int(stats["n_tokens"].item()))
            interval_loss_n += max(1, int(stats["n_tokens"].item()))
            interval_grad_sum += gnorm_val
            interval_grad_n += 1
            seqs = int(batch["input_ids"].shape[0])
            tokens = seqs * int(batch["input_ids"].shape[1])
            tokens_seen += tokens
            supervised_tokens += int(stats["n_tokens"].item())
            completed_step = step + 1

            # Periodic progress log.
            if cfg.logging_interval > 0 and completed_step % cfg.logging_interval == 0:
                elapsed = time.perf_counter() - interval_started
                mean_loss = interval_loss_sum / max(1, interval_loss_n)
                mean_grad = interval_grad_sum / max(1, interval_grad_n)
                tps = tokens / max(elapsed, 1e-9) * max(1, cfg.logging_interval)
                rec = self.logger.log(
                    "train",
                    step=completed_step,
                    train_loss=mean_loss,
                    train_perplexity=perplexity_from_loss(mean_loss),
                    lr=float(lr),
                    grad_norm=mean_grad,
                    tokens_per_second=float(tps),
                    elapsed_seconds=round(time.perf_counter() - train_started, 3),
                )
                if self.verbose:
                    print(
                        f"[{cfg.run_id}] step {completed_step}/{cfg.max_steps} loss={mean_loss:.4f} "
                        f"ppl={rec['train_perplexity']:.2f} lr={lr:.6f} grad={mean_grad:.3f} tok/s={tps:.0f}",
                        flush=True,
                    )
                interval_loss_sum = 0.0
                interval_loss_n = 0
                interval_grad_sum = 0.0
                interval_grad_n = 0
                interval_started = time.perf_counter()

            # Periodic validation.
            do_eval = cfg.evaluation_interval > 0 and completed_step % cfg.evaluation_interval == 0
            if completed_step == int(cfg.max_steps):
                do_eval = True
            if do_eval:
                ev = evaluate_loss(self.model, val_batches, self.device)
                last_eval = {"step": completed_step, **ev}
                improved = ev["loss"] < best_val - 1e-12
                if improved:
                    best_val = ev["loss"]
                    self.best_val_loss = best_val
                    self.evals_without_improvement = 0
                else:
                    self.evals_without_improvement += 1
                rec = self.logger.log(
                    "eval",
                    step=completed_step,
                    val_loss=ev["loss"],
                    val_perplexity=ev["perplexity"],
                    val_accuracy=ev["accuracy"],
                    val_tokens=ev["tokens"],
                    eval_seconds=ev["seconds"],
                    best_val_loss=best_val,
                    improved=improved,
                    elapsed_seconds=round(time.perf_counter() - train_started, 3),
                )
                if self.verbose:
                    print(
                        f"[{cfg.run_id}] eval step {completed_step} val_loss={ev['loss']:.4f} "
                        f"val_ppl={ev['perplexity']:.2f} acc={ev['accuracy']:.3f} best={best_val:.4f}",
                        flush=True,
                    )
                if improved and cfg.save_checkpoints:
                    best_ckpt = self._save("best", completed_step, extra={"best_val_loss": best_val})
                if (
                    cfg.early_stopping_patience is not None
                    and self.evals_without_improvement >= int(cfg.early_stopping_patience)
                    and completed_step < int(cfg.max_steps)
                ):
                    status = "early_stopped"
                    self.logger.log("early_stop", step=completed_step, patience=cfg.early_stopping_patience)
                    break

            # Periodic checkpoint.
            if cfg.save_checkpoints and cfg.checkpointing_interval > 0 and completed_step % cfg.checkpointing_interval == 0:
                p = self._save("latest", completed_step)
                self._save(f"step{completed_step}", completed_step)
                self.logger.log("checkpoint", step=completed_step, path=p, kind="periodic")

            if cfg.max_wall_time_seconds is not None and (time.perf_counter() - train_started) > float(cfg.max_wall_time_seconds):
                status = "time_budget"
                break

        wall_time = time.perf_counter() - train_started
        if step_losses:
            final_train_loss = float(np.mean(step_losses[-min(len(step_losses), max(1, cfg.logging_interval)) :]))

        # Save final/interrupt checkpoint.
        latest_ckpt: Optional[str] = None
        if cfg.save_checkpoints:
            final_tag = "latest" if status == "completed" else "interrupted"
            latest_ckpt = self._save(
                final_tag,
                completed_step,
                extra={"status": status, "final_train_loss": final_train_loss, "best_val_loss": best_val if math.isfinite(best_val) else None},
            )
            if status == "completed":
                self._save(f"step{completed_step}", completed_step)
            self.logger.log("checkpoint", step=completed_step, path=latest_ckpt, kind=status)

        if last_eval is None and completed_step > 0:
            # Interrupted/time-budgeted run without reaching an eval boundary.
            ev = evaluate_loss(self.model, val_batches, self.device)
            last_eval = {"step": completed_step, **ev}
            self.logger.log("eval", step=completed_step, val_loss=ev["loss"], val_perplexity=ev["perplexity"], val_accuracy=ev["accuracy"], val_tokens=ev["tokens"], eval_seconds=ev["seconds"])

        if status == "interrupted":
            self.logger.log("interrupt", step=completed_step, checkpoint=latest_ckpt)

        avg_tps = tokens_seen / max(wall_time, 1e-9) if tokens_seen else 0.0
        summary: Dict[str, Any] = {
            "schema": "ultron-training-summary-v1",
            "run_id": cfg.run_id,
            "model_name": cfg.model_name,
            "dataset": cfg.dataset,
            "seed": cfg.seed,
            "profile": cfg.profile,
            "status": status,
            "requested_steps": int(cfg.max_steps),
            "start_step": int(self.start_step),
            "steps_completed": int(completed_step),
            "trained_steps_this_run": int(completed_step - self.start_step),
            "trainable_parameters": model_params,
            "batch_size": int(cfg.batch_size),
            "context_length": int(cfg.context_length),
            "wall_time_seconds": round(wall_time, 4),
            "ms_per_step": round(1000.0 * wall_time / max(1, completed_step - self.start_step), 4),
            "tokens_seen": int(tokens_seen),
            "supervised_tokens": int(supervised_tokens),
            "tokens_per_second": round(float(avg_tps), 2),
            "final_train_loss": final_train_loss,
            "best_val_loss": float(best_val) if math.isfinite(best_val) else None,
            "best_val_perplexity": perplexity_from_loss(best_val) if math.isfinite(best_val) else None,
            "last_eval": last_eval,
            "nonfinite_events": nonfinite_events,
            "oom_batch_halvings": oom_halvings,
            "hardware": hardware_info(),
            "training_config": cfg.to_dict(),
            "model_config": self.model_config.to_dict() if hasattr(self.model_config, "to_dict") else self.model_config,
            "optimizer": optimizer_summary(self.optimizer, self.model),
            "scheduler": self.scheduler.state_dict(),
            "checkpoints": {"best": best_ckpt, "latest": latest_ckpt},
            "log_jsonl": str(self.logger.jsonl_path),
            "history_csv": str(self.logger.csv_path),
            "resumed": self.resumed,
            "resumed_from": cfg.resume_from,
        }
        self.logger.log("end", step=completed_step, status=status, best_val_loss=summary["best_val_loss"], wall_time_seconds=summary["wall_time_seconds"])
        self.logger.close()
        atomic_write_json(self.results_dir / f"{cfg.run_id}_summary.json", summary)
        if self._old_sigint is not None:
            try:
                signal.signal(signal.SIGINT, self._old_sigint)
            except Exception:
                pass
        if self.verbose:
            print(
                f"[{cfg.run_id}] {status}: steps={completed_step} best_val_loss={summary['best_val_loss']} "
                f"val_ppl={summary['best_val_perplexity']} time={summary['wall_time_seconds']}s "
                f"tok/s={summary['tokens_per_second']}",
                flush=True,
            )
        return summary
