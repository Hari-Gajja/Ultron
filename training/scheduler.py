"""Deterministic warmup + cosine-decay learning-rate schedule (step-based)."""
from __future__ import annotations

import math
from typing import Any, Dict


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay to ``minimum_lr``.

    ``lr_at(step)`` uses zero-based optimizer steps.  During the first
    ``warmup_steps`` updates the learning rate rises linearly to ``base_lr``;
    afterwards it follows a half-cosine down to ``minimum_lr`` at
    ``max_steps - 1``.  No scheduler optimizers or hidden state are involved
    beyond the integer step, which is stored in checkpoints.
    """

    def __init__(
        self,
        base_lr: float = 1e-3,
        minimum_lr: float = 1e-4,
        warmup_steps: int = 100,
        max_steps: int = 5000,
    ) -> None:
        self.base_lr = float(base_lr)
        self.minimum_lr = float(minimum_lr)
        self.warmup_steps = max(0, int(warmup_steps))
        self.max_steps = max(1, int(max_steps))
        if self.minimum_lr > self.base_lr:
            raise ValueError("minimum_lr must not exceed base_lr")

    def lr_at(self, step: int) -> float:
        s = int(step)
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.base_lr * float(s + 1) / float(self.warmup_steps)
        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, float(s - self.warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.minimum_lr + (self.base_lr - self.minimum_lr) * cosine

    def configure_optimizer(self, optimizer, step: int) -> float:
        lr = self.lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        return lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_lr": self.base_lr,
            "minimum_lr": self.minimum_lr,
            "warmup_steps": self.warmup_steps,
            "max_steps": self.max_steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.base_lr = float(state["base_lr"])
        self.minimum_lr = float(state["minimum_lr"])
        self.warmup_steps = int(state["warmup_steps"])
        self.max_steps = int(state["max_steps"])
