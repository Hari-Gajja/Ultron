"""Training loggers: JSONL event log, CSV metric history, TensorBoard summaries."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ultron.utils import atomic_write_json, atomic_write_text


class TrainingLogger:
    def __init__(
        self,
        run_id: str,
        log_dir: str | Path = "logs",
        csv_dir:str | Path = "results/training",
        tensorboard: bool = True,
    ) -> None:
        self.run_id = run_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_dir = Path(csv_dir)
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / f"{run_id}.jsonl"
        self.csv_path = self.csv_dir / f"{run_id}_history.csv"
        self._events: List[Dict[str, Any]] = []
        self._tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_dir = self.log_dir / "tensorboard" / run_id
                tb_dir.mkdir(parents=True, exist_ok=True)
                self._tb = SummaryWriter(log_dir=str(tb_dir))
            except Exception:
                self._tb = None

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        rec: Dict[str, Any] = {"time": time.time(), "event": event, **fields}
        self._events.append(rec)
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        if self._tb is not None:
            step = int(fields.get("step", 0) or 0)
            for key in ("train_loss", "val_loss", "val_perplexity", "lr", "grad_norm", "tokens_per_second"):
                if key in fields and isinstance(fields[key], (int, float)):
                    self._tb.add_scalar(key, float(fields[key]), step)
        return rec

    def write_csv(self) -> None:
        rows = [e for e in self._events if e.get("event") in ("train", "eval", "step")]
        if not rows:
            return
        keys: List[str] = []
        for e in rows:
            for k in e:
                if k not in keys and k != "time":
                    keys.append(k)
        path = self.csv_path
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for e in rows:
                w.writerow({k: e.get(k, "") for k in keys})

    def close(self) -> None:
        self.write_csv()
        if self._tb is not None:
            self._tb.flush()
            self._tb.close()
            self._tb = None

    @property
    def events(self) -> List[Dict[str, Any]]:
        return list(self._events)
