#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Allow direct invocation from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from analysis_integrity import (
    validate_analysis_provenance,
    validate_derived_table,
    validate_summary_table,
    write_plot_provenance,
)

EXPERIMENT_ID = "35_occupancy_modeling"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
TABLES_DIR = ROOT / "results" / "tables"
CHARTS_DIR = ROOT / "results" / "charts"


def _load(path: str) -> pd.DataFrame:
    validate_derived_table(TABLES_DIR / path)
    frame = pd.read_csv(TABLES_DIR / path)
    validate_summary_table(frame, TABLES_DIR / path)
    if frame.empty:
        raise ValueError(f"Input table is empty: {path}")
    return frame


def _plot(frame: pd.DataFrame, metric: str, title: str, ylabel: str, filename: str, *, baseline: bool = False) -> Path:
    placements = {"host_visible_direct": "Direct host-visible", "device_local_staged": "Staged device-local"}
    groups = list(frame.groupby("placement", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 5), squeeze=False)
    fig.suptitle(f"Experiment 35: {title}")
    for ax, (placement, group) in zip(axes[0], groups):
        for variant, data in group.groupby("variant"):
            data = data.sort_values("problem_size")
            label = variant.removesuffix("_staged").replace("_", " ")
            ax.plot(data["problem_size"], data[metric], marker="o", linewidth=2.0, label=label)
        if baseline:
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(placements[placement])
        ax.set_xlabel("Problem size (elements)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    output = CHARTS_DIR / filename
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main() -> None:
    validate_analysis_provenance(TABLES_DIR, EXPERIMENT_ID)
    summary = _load("occupancy_modeling_summary.csv")
    relative = _load("occupancy_modeling_relative.csv")
    stability = _load("occupancy_modeling_stability.csv")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    generated_charts = [
        _plot(summary, "gpu_ms_median", "Dispatch time by declared shared memory",
              "Median GPU ms", "occupancy_modeling_gpu_ms.png"),
        _plot(summary, "gbps_median", "Kernel payload bandwidth",
              "Median GB/s", "occupancy_modeling_gbps.png"),
        _plot(relative, "slowdown_vs_low_smem", "Time relative to the 1 KiB variant within each placement",
              "Time ratio", "occupancy_modeling_slowdown.png", baseline=True),
        _plot(stability, "p95_to_median_gpu_ms", "Timing stability",
              "P95 / median GPU ms", "occupancy_modeling_stability.png", baseline=True),
    ]
    print(f"[ok] Wrote Experiment 35 charts to {CHARTS_DIR}.")
    write_plot_provenance(TABLES_DIR, EXPERIMENT_ID, generated_charts, plot_tools=[Path(__file__)])


if __name__ == "__main__":
    main()
