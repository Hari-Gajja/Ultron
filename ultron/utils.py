"""Shared utilities for ULTRON: paths, reproducibility, hardware and JSON IO."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project_path(*parts: str) -> Path:
    """Return an absolute path inside the ULTRON project directory."""
    return PROJECT_ROOT.joinpath(*parts)


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = project_path(str(path))
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_json(path: str | os.PathLike, default: Any = None) -> Any:
    p = Path(path)
    if not p.is_absolute():
        p = project_path(str(path))
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    """Write text atomically (same-directory temp file + fsync + os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False, default=_json_default))


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def sha256_file(path: str | os.PathLike, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def default_cpu_threads() -> int:
    """Half of the logical CPUs, at least one (the project default)."""
    return max(1, (os.cpu_count() or 2) // 2)


def configure_cpu_threads(threads: Optional[int] = None) -> int:
    """Configure PyTorch intra-op CPU threads without modifying the OS."""
    import torch

    if threads is None:
        env_val = os.environ.get("ULTRON_CPU_THREADS")
        threads = int(env_val) if env_val else default_cpu_threads()
    threads = max(1, int(threads))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except RuntimeError:
        # Inter-op thread count can only be set once per process.
        pass
    return threads


def resolve_device(requested: str = "auto") -> "torch.device":
    import torch

    if requested and requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git_commit(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def hardware_info() -> Dict[str, Any]:
    """Collect hardware, OS and package metadata for reproducibility."""
    import psutil
    import torch

    vm = psutil.virtual_memory()
    info: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "logical_cpu_count": os.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_used": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_num_threads": int(torch.get_num_threads()),
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "project_root": str(PROJECT_ROOT),
        "nanoGPT_commit": _git_commit(project_path("external", "nanoGPT")),
    }
    try:
        import numpy, scipy, pandas, matplotlib, seaborn, yaml as _yaml, requests, tqdm, datasets, psutil as _ps, pytest, tensorboard

        info["package_versions"] = {
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "PyYAML": _yaml.__version__,
            "requests": requests.__version__,
            "tqdm": tqdm.__version__,
            "datasets": datasets.__version__,
            "psutil": _ps.__version__,
            "pytest": pytest.__version__,
            "tensorboard": tensorboard.__version__,
        }
    except Exception as exc:  # pragma: no cover - diagnostic path
        info["package_version_error"] = repr(exc)
    return info


def peak_rss_mb() -> float:
    """Peak resident set size of the current process in MiB (Linux/macOS)."""
    try:
        import resource

        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value / 1024.0 if platform.system() != "Darwin" else value / (1024.0 * 1024.0)
    except Exception:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def current_rss_mb() -> float:
    import psutil

    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def rng_state_to_json(rng: np.random.Generator) -> Dict[str, Any]:
    state = rng.bit_generator.state
    # JSON keys must be strings; integer state values are preserved.
    return json.loads(json.dumps(state, default=lambda x: int(x) if isinstance(x, np.integer) else str(x)))


def rng_state_from_json(state: Dict[str, Any]) -> np.random.Generator:
    def _convert(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        if isinstance(obj, str) and obj.isdigit():
            return int(obj)
        return obj

    rng = np.random.Generator(np.random.PCG64(0))
    rng.bit_generator.state = _convert(state)
    return rng
