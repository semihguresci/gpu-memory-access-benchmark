"""Collection, matched timing tables and plots shared by experiments 49–55."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from analysis_integrity import latest_compatible_run, write_analysis_provenance
from analyze_algorithm_track import summarize, write_csv
from refresh_experiment_reports import load_export


def collect(root: Path) -> None:
    parser = argparse.ArgumentParser(description="Archive raw measurements before analysis.")
    parser.add_argument("--input", type=Path, default=root / "results/tables/benchmark_results.json")
    parser.add_argument("--runs-dir", type=Path, default=root / "runs")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    data = args.input.read_bytes()
    payload = json.loads(data)
    if not any(row.get("experiment_id") == root.name for row in payload.get("rows", [])):
        raise ValueError(f"No {root.name} rows in {args.input}")
    metadata = payload["metadata"]
    gpu = re.sub("[^a-z0-9]+", "_", metadata["gpu_name"].lower()).strip("_") or "gpu"
    directory = args.runs_dir / gpu
    directory.mkdir(parents=True, exist_ok=True)
    label = re.sub("[^a-z0-9]+", "_", args.label.lower()).strip("_")
    stem = datetime.fromisoformat(metadata["exported_at_utc"].replace("Z", "+00:00")).strftime("%Y%m%d_%H%M%SZ")
    if label:
        stem += "_" + label
    index = 1
    while True:
        archive = directory / (f"{stem}.json" if index == 1 else f"{stem}_{index}.json")
        try:
            with archive.open("xb") as handle:
                handle.write(data)
            break
        except FileExistsError:
            index += 1
    print(f"Collected run at {archive.resolve()}")


def plot_timings(rows: list[dict], path: Path, gpu: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    sizes = sorted({row["problem_size"] for row in rows})
    cases = len(rows) // len(sizes)
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.6 * len(sizes) + 2.5, 2.5 + 0.53 * cases),
                             sharey=True, squeeze=False)
    for axis, size in zip(axes[0], sizes):
        group = [row for row in rows if row["problem_size"] == size]
        values = [row["median_gpu_ms"] * 1000 for row in group]
        colors = ["#53687d" if row["variant"] == row["baseline"] else "#008478" for row in group]
        bars = axis.barh(range(cases), values, height=0.56, color=colors)
        axis.bar_label(bars, labels=[f"{v:,.1f}" if v >= 100 else f"{v:.2f}" for v in values], padding=4, fontsize=9)
        axis.set_yticks(range(cases), [row["variant"] for row in group])
        axis.set_title(f"N = {size:,}", loc="left", fontsize=11, pad=10)
        axis.set_xlim(0, max(values) * 1.4)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dce4ec")
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, labelsize=9)
    axes[0, 0].invert_yaxis()
    name = rows[0]["experiment_id"][3:].replace("_", " ").capitalize()
    if name == "Saxpy":
        name = "SAXPY"
    fig.suptitle(f"{name}  ·  Median GPU time (µs)",
                 x=0.03, ha="left", weight="bold", fontsize=13)
    fig.text(0.03, 0.035, gpu, fontsize=9, color="#53687d")
    fig.legend(handles=[Patch(color="#53687d", label="Reference"), Patch(color="#008478", label="Variant")],
               loc="lower right", frameon=False, ncol=2, fontsize=9)
    fig.tight_layout(rect=(0.01, 0.07, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(root: Path) -> None:
    parser = argparse.ArgumentParser(description="Compare one complete run at each matched problem size.")
    parser.add_argument("--skip-current", action="store_true", help="Use the newest compatible archive only")
    args = parser.parse_args()
    tables = root / "results/tables"
    source = tables / "benchmark_results.json"
    if args.skip_current or not source.is_file():
        source = latest_compatible_run((root / "runs").rglob("*.json"))
        if source is None:
            raise ValueError(f"No usable archives for {root.name}")
    payload = load_export(source, root.name)
    rows = summarize(payload, root.name)
    summary = tables / "algorithm_summary.csv"
    chart = root / "results/charts/gpu_time.png"
    write_csv(summary, rows)
    plot_timings(rows, chart, payload["metadata"]["gpu_name"])
    write_analysis_provenance(
        tables, [source], root.name, derived_tables=[summary], derived_charts=[chart],
        analysis_tools=[Path(sys.argv[0]), Path(__file__), Path(__file__).with_name("analyze_algorithm_track.py"),
                        Path(__file__).with_name("refresh_experiment_reports.py")],
    )
