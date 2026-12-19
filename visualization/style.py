"""Shared plotting helpers for the sixteen ULTRON-CDFN research figures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ultron.utils import atomic_write_json, project_path  # noqa: E402

PALETTE = {
    "ultron": "#1f77b4",
    "nanogpt": "#d62728",
    "lstm": "#2ca02c",
    "gru": "#ff7f0e",
    "rnn": "#9467bd",
    "accent": "#17becf",
    "train": "#1f77b4",
    "validation": "#ff7f0e",
    "test": "#2ca02c",
    "ood": "#d62728",
}
SPLIT_COLORS = {"train": "#4c78a8", "validation": "#f58518", "test": "#54a24b", "ood": "#e45756"}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(
    fig: Figure,
    name: str,
    manifest: Dict[str, Any],
    sources: Optional[list[str]] = None,
    description: str = "",
) -> Dict[str, str]:
    out_dir = project_path("results", "charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    svg = out_dir / f"{name}.svg"
    fig.tight_layout()
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    entry = {
        "name": name,
        "png": str(png.relative_to(project_path())),
        "svg": str(svg.relative_to(project_path())),
        "description": description,
        "sources": sources or [],
    }
    manifest.setdefault("charts", []).append(entry)
    return entry


def placeholder_figure(title: str, message: str) -> Figure:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, color="#666666", fontsize=10)
    return fig


def write_manifest(manifest: Dict[str, Any]) -> None:
    atomic_write_json("results/charts_manifest.json", manifest)
