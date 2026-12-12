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

EXPERIMENT_ID = "44_gpu_driven_pipeline_blocks"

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


def main() -> None:
    generated_charts: list[Path | None] = []
    validate_analysis_provenance(TABLES_DIR, EXPERIMENT_ID)
    summary = _load("gpu_driven_pipeline_blocks_summary.csv")
    relative = _load("gpu_driven_pipeline_blocks_relative.csv")
    stability = _load("gpu_driven_pipeline_blocks_stability.csv")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for variant in summary["variant"].unique():
        subset = summary[summary["variant"] == variant].sort_values("problem_size")
        ax.plot(subset["problem_size"], subset["gpu_ms_median"], marker="o", linewidth=2.0, label=variant)
    ax.set_title("Experiment 44: GPU Time by Element Count")
    ax.set_xlabel("problem size (elements)")
    ax.set_ylabel("GPU ms (median)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "gpu_driven_pipeline_blocks_ms.png", dpi=150)
    generated_charts.append(CHARTS_DIR / "gpu_driven_pipeline_blocks_ms.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in (
        (axes[0], "useful_payload_gbps_median", "Useful input and final output"),
        (axes[1], "estimated_request_gbps_median", "Estimated storage-buffer requests"),
    ):
        for variant, group in summary.groupby("variant"):
            subset = group.sort_values("problem_size")
            ax.plot(subset["problem_size"], subset[metric], marker="o", linewidth=2.0, label=variant)
        ax.set_title(title)
        ax.set_xlabel("problem size (elements)")
        ax.set_ylabel("median GB/s")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Experiment 44 · Pipeline throughput")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "gpu_driven_pipeline_blocks_throughput.png", dpi=150)
    generated_charts.append(CHARTS_DIR / "gpu_driven_pipeline_blocks_throughput.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for variant in relative["variant"].unique():
        subset = relative[relative["variant"] == variant].sort_values("problem_size")
        ax.plot(subset["problem_size"], subset["slowdown_vs_staged"], marker="o", linewidth=2.0, label=variant)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Experiment 44: Slowdown vs staged_three_dispatch")
    ax.set_xlabel("problem size (elements)")
    ax.set_ylabel("slowdown ratio")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "gpu_driven_pipeline_blocks_relative.png", dpi=150)
    generated_charts.append(CHARTS_DIR / "gpu_driven_pipeline_blocks_relative.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for variant in stability["variant"].unique():
        subset = stability[stability["variant"] == variant].sort_values("problem_size")
        ax.plot(subset["problem_size"], subset["p95_to_median_gpu_ms"], marker="o", linewidth=2.0, label=variant)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Experiment 44: Stability by Element Count")
    ax.set_xlabel("problem size (elements)")
    ax.set_ylabel("p95 / median GPU ms")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "gpu_driven_pipeline_blocks_stability.png", dpi=150)
    generated_charts.append(CHARTS_DIR / "gpu_driven_pipeline_blocks_stability.png")
    plt.close(fig)

    print(f"[ok] Wrote Experiment 44 charts to {CHARTS_DIR}.")
    write_plot_provenance(TABLES_DIR, EXPERIMENT_ID, generated_charts, plot_tools=[Path(__file__)])


if __name__ == "__main__":
    main()
