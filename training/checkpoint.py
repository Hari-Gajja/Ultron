"""Atomic checkpoints containing full training state for exact resume."""
from __future__ import annotations

import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from ultron.utils import atomic_write_json


def capture_rng_state(rng: Optional[np.random.Generator] = None) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if rng is not None:
        state["sampler_rng"] = rng.bit_generator.state
    return state


def restore_rng_state(state: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(_to_python_state(state["python"]))
    if "numpy_global" in state:
        np.random.set_state(_to_numpy_state(state["numpy_global"]))
    if "torch" in state:
        torch.set_rng_state(_to_torch_state(state["torch"]))
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_to_torch_state(s) for s in state["cuda"]])
    if rng is not None and "sampler_rng" in state:
        rng.bit_generator.state = state["sampler_rng"]


def _to_torch_state(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, (list, tuple)):
        return torch.tensor(obj, dtype=torch.uint8)
    return obj


def _to_python_state(obj: Any) -> Any:
    # random.getstate() returns (version, tuple_of_ints, gauss_next)
    if isinstance(obj, list):
        return (obj[0], tuple(obj[1]), obj[2])
    if isinstance(obj, tuple):
        return (obj[0], tuple(obj[1]), obj[2])
    return obj


def _to_numpy_state(obj: Any) -> Any:
    # np.random.set_state expects (str, ndarray uint32, int, int, float)
    if isinstance(obj, (list, tuple)) and len(obj) == 5:
        return (obj[0], np.asarray(obj[1], dtype=np.uint32), int(obj[2]), int(obj[3]), float(obj[4]))
    return obj


def atomic_torch_save(obj: Dict[str, Any], path: str | os.PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def save_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Any,
    step: int,
    model_name: str,
    model_config: Any,
    training_config: Any,
    tokenizer_dict: Optional[Dict[str, Any]],
    rng: Optional[np.random.Generator],
    best_val_loss: Optional[float],
    extra: Optional[Dict[str, Any]] = None,
    include_rng: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema": "ultron-checkpoint-v1",
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "step": int(step),
        "model_name": model_name,
        "model_config": model_config.to_dict() if hasattr(model_config, "to_dict") else model_config,
        "training_config": training_config.to_dict() if hasattr(training_config, "to_dict") else training_config,
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
        "tokenizer": tokenizer_dict,
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "num_trainable_parameters": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "extra": dict(extra or {}),
    }
    if include_rng:
        payload["rng_state"] = capture_rng_state(rng)
    atomic_torch_save(payload, path)
    # tiny human/machine-readable sidecar
    try:
        atomic_write_json(
            str(path) + ".json",
            {
                k: payload[k]
                for k in ("schema", "saved_at", "step", "model_name", "model_config", "num_trainable_parameters", "best_val_loss", "extra")
            },
        )
    except Exception:
        pass
    return payload


def load_checkpoint(path: str | os.PathLike, map_location: str = "cpu") -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    payload = torch.load(p, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema") != "ultron-checkpoint-v1":
        raise ValueError(f"Unsupported or corrupt checkpoint: {p}")
    return payload


def find_latest_checkpoint(checkpoint_dir: str | os.PathLike, prefix: str = "") -> Optional[Path]:
    d = Path(checkpoint_dir)
    if not d.exists():
        return None
    candidates = sorted(d.glob(f"{prefix}*.pt"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None
