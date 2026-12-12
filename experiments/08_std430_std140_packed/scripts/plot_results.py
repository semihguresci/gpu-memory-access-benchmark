#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow direct invocation from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from analysis_integrity import (
    validate_analysis_provenance,
    validate_derived_table,
    validate_summary_table,
    write_plot_provenance,
)

ROOT = Path(__file__).resolve().parent.parent
INPUT_JSON = ROOT / "results" / "tables" / "benchmark_results.json"
OUTPUT_PNG = ROOT / "results" / "charts" / "benchmark_summary.png"
EXPERIMENT_ID = "08_std430_std140_packed"


def _format_problem_size_ticks(values: np.ndarray) -> list[str]:
    labels: list[str] = []
    for value in values:
        count = int(value)
        if count > 0 and count & (count - 1) == 0:
            labels.append(f"2^{count.bit_length() - 1}")
        else:
            labels.append(f"{count:,}")
    return labels


def _plot_std430_std140_packed_summary() -> bool:
    source = INPUT_JSON.parent / "std430_std140_packed_summary.csv"
    validate_derived_table(source)
    summary = pd.read_csv(source)
    validate_summary_table(summary, source)

    dispatch_counts = sorted(summary["dispatch_count"].unique().tolist())
    if not dispatch_counts:
        return False

    representative_dispatch = dispatch_counts[0]
    summary = summary[summary["dispatch_count"] == representative_dispatch].copy()

    variants = sorted(summary["variant"].unique().tolist())
    problem_sizes = np.array(sorted(summary["problem_size"].unique().tolist()), dtype=float)
    if len(problem_sizes) == 0:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)

    for variant in variants:
        curve = summary[summary["variant"] == variant].sort_values("problem_size")
        axes[0].plot(curve["problem_size"], curve["gpu_ms_median"], marker="o", label=variant)
        axes[1].plot(curve["problem_size"], curve["gbps_median"], marker="o", label=variant)

    axes[0].set_title(f"Median GPU time for {representative_dispatch} dispatch")
    axes[0].set_ylabel("GPU time (ms)")
    axes[1].set_title("Median useful payload throughput")
    axes[1].set_ylabel("GB/s of logical payload read and written")

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Particle count")
        ax.set_xticks(problem_sizes)
        ax.set_xticklabels(_format_problem_size_ticks(problem_sizes), rotation=30)

    axes[1].legend(title="variant")
    fig.suptitle("Experiment 08 std430 vs std140 vs Packed", fontsize=14)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    validate_analysis_provenance(INPUT_JSON.parent, "08_std430_std140_packed", required_source=INPUT_JSON)
    if not _plot_std430_std140_packed_summary():
        raise FileNotFoundError(
            "No Experiment 08 rows found in benchmark_results.json. "
            "Run the benchmark first with --experiment 08_std430_std140_packed."
        )
    write_plot_provenance(INPUT_JSON.parent, "08_std430_std140_packed", [OUTPUT_PNG], plot_tools=[Path(__file__)])


if __name__ == "__main__":
    main()
