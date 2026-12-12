#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Allow direct invocation from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from analysis_integrity import (
    latest_compatible_run,
    select_compatible_runs,
    validated_rows,
    write_analysis_provenance,
)

EXPERIMENT_ID = "40_persistent_threads_work_queues"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "results" / "tables"
CURRENT_JSON = TABLES_DIR / "benchmark_results.json"


def _latest_run_path() -> Path | None:
    candidates = sorted(path for path in RUNS_DIR.rglob("*.json") if path.is_file()) if RUNS_DIR.exists() else []
    return latest_compatible_run(candidates)


def _load_frame(path: Path) -> tuple[pd.DataFrame, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(validated_rows(payload, EXPERIMENT_ID, path))
    if frame.empty:
        raise ValueError("Input benchmark JSON has no rows[].")
    frame = frame[frame["experiment_id"] == EXPERIMENT_ID].copy()
    if frame.empty:
        raise ValueError(f"Input benchmark JSON has no {EXPERIMENT_ID} rows.")
    for column in ["problem_size", "iteration", "gpu_ms", "end_to_end_ms", "throughput", "gbps"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["correctness_pass"] = frame["correctness_pass"].astype(str).str.lower().isin(["1", "true", "yes"])
    return frame, payload.get("metadata", {})


def _load_source_frame(skip_current: bool) -> tuple[pd.DataFrame, dict, Path]:
    if not skip_current and CURRENT_JSON.exists():
        frame, metadata = _load_frame(CURRENT_JSON)
        return frame, metadata, CURRENT_JSON
    latest = _latest_run_path()
    if latest is None:
        raise FileNotFoundError(f"No benchmark_results.json or archived run JSON found for {EXPERIMENT_ID}.")
    frame, metadata = _load_frame(latest)
    return frame, metadata, latest


def _quantile_95(series: pd.Series) -> float:
    return float(series.quantile(0.95))


def _distribution_from_variant(variant: str) -> str:
    if variant.endswith("_uniform_cost"):
        return "uniform_cost"
    if variant.endswith("_skewed_tail"):
        return "skewed_tail"
    return "unknown"


def _build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["distribution"] = frame["variant"].map(_distribution_from_variant)
    fields = ["input_digest", "total_task_iterations"]
    for field in fields:
        # Preserve digest precision even when a different row lacks this field.
        frame[field] = frame["notes"].str.extract(rf"(?:^|;){field}=([0-9]+)(?:;|$)", expand=False)
    if frame[fields + ["iteration", "problem_size"]].isna().any().any():
        raise ValueError(f"{EXPERIMENT_ID}: missing input or work metadata for a paired comparison.")
    for key, group in frame.groupby(["problem_size", "distribution"]):
        size, distribution = key
        expected = {f"static_partitioned_{distribution}", f"persistent_queue_{distribution}"}
        if distribution == "unknown" or (group[fields].nunique() != 1).any():
            raise ValueError(f"{EXPERIMENT_ID}: mismatched input or work at {key}.")
        for iteration, pair in group.groupby("iteration"):
            if len(pair) != 2 or set(pair["variant"]) != expected:
                raise ValueError(f"{EXPERIMENT_ID}: incomplete strategy pair at {size}, {distribution}, {iteration}.")
    summary = (
        frame.groupby(["variant", "problem_size"], as_index=False)
        .agg(
            sample_count=("gpu_ms", "count"),
            correctness_pass_rate=("correctness_pass", "mean"),
            input_digest=("input_digest", "first"),
            total_task_iterations=("total_task_iterations", "first"),
            gpu_ms_median=("gpu_ms", "median"),
            gpu_ms_p95=("gpu_ms", _quantile_95),
            throughput_median=("throughput", "median"),
            gbps_median=("gbps", "median"),
        )
        .sort_values(["problem_size", "variant"])
        .reset_index(drop=True)
    )
    summary["distribution"] = summary["variant"].map(_distribution_from_variant)
    return summary


def _build_relative(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary[summary["variant"].str.startswith("static_partitioned_")][
        ["problem_size", "distribution", "gpu_ms_median", "throughput_median", "gbps_median"]
    ].rename(
        columns={
            "gpu_ms_median": "baseline_gpu_ms_median",
            "throughput_median": "baseline_throughput_median",
            "gbps_median": "baseline_gbps_median",
        }
    )
    relative = summary.merge(baseline, on=["problem_size", "distribution"], validate="many_to_one")
    relative["slowdown_vs_static_partitioned"] = relative["gpu_ms_median"] / relative["baseline_gpu_ms_median"]
    relative["throughput_ratio_vs_static_partitioned"] = (
        relative["throughput_median"] / relative["baseline_throughput_median"]
    )
    relative["gbps_ratio_vs_static_partitioned"] = relative["gbps_median"] / relative["baseline_gbps_median"]
    return relative[
        [
            "variant",
            "distribution",
            "problem_size",
            "input_digest",
            "gpu_ms_median",
            "slowdown_vs_static_partitioned",
            "throughput_median",
            "throughput_ratio_vs_static_partitioned",
            "gbps_median",
            "gbps_ratio_vs_static_partitioned",
        ]
    ]


def _build_stability(summary: pd.DataFrame) -> pd.DataFrame:
    stability = summary[["variant", "distribution", "problem_size", "gpu_ms_median", "gpu_ms_p95"]].copy()
    stability["p95_to_median_gpu_ms"] = stability["gpu_ms_p95"] / stability["gpu_ms_median"]
    return stability


def _write_table(frame: pd.DataFrame, name: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES_DIR / name, index=False, float_format="%.6f")
    return TABLES_DIR / name


def main() -> None:
    generated_tables: list[Path] = []
    generated_charts: list[Path | None] = []
    parser = argparse.ArgumentParser(description=f"Analyze {EXPERIMENT_ID} data.")
    parser.add_argument("--skip-current", action="store_true")
    args = parser.parse_args()

    frame, metadata, source_path = _load_source_frame(skip_current=args.skip_current)
    summary = _build_summary(frame)
    relative = _build_relative(summary)
    stability = _build_stability(summary)
    generated_tables.append(_write_table(summary, "persistent_threads_work_queues_summary.csv"))
    generated_tables.append(_write_table(relative, "persistent_threads_work_queues_relative.csv"))
    generated_tables.append(_write_table(stability, "persistent_threads_work_queues_stability.csv"))
    write_analysis_provenance(TABLES_DIR, [source_path], EXPERIMENT_ID, derived_tables=generated_tables, derived_charts=generated_charts, analysis_tools=[Path(__file__)])
    print(
        f"[ok] Wrote {EXPERIMENT_ID} analysis tables from {source_path.name} on "
        f"{metadata.get('gpu_name', 'unknown_gpu')}."
    )


if __name__ == "__main__":
    main()
