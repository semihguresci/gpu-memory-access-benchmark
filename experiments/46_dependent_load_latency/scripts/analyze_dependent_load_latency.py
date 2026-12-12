#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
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

EXPERIMENT_ID = "46_dependent_load_latency"
BASELINE_VARIANT = "chain_1"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "results" / "tables"
CURRENT_JSON = TABLES_DIR / "benchmark_results.json"


def _latest_run_path() -> Path | None:
    candidates = sorted(path for path in RUNS_DIR.rglob("*.json") if path.is_file()) if RUNS_DIR.exists() else []
    return latest_compatible_run(candidates)


def _extract_note_int(notes: str, key: str) -> int | None:
    match = re.search(rf"{key}=(\d+)", notes or "")
    if match is None:
        return None
    return int(match.group(1))


def _extract_checksum(notes: str) -> int | None:
    return _extract_note_int(notes, "result_checksum")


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
    for field in ("walk_total_loads", "chain_count", "chain_steps", "initial_loads_per_invocation",
                  "dependent_loads_per_invocation"):
        frame[field] = pd.to_numeric(frame["notes"].str.extract(rf"(?:^|;){field}=([0-9]+)(?:;|$)", expand=False))
    frame["result_checksum"] = frame["notes"].astype(str).map(_extract_checksum)
    counts = frame["chain_count"]
    valid = (
        counts.isin([1, 2, 4, 8, 16])
        & (frame["variant"] == "chain_" + counts.astype("Int64").astype(str))
        & (frame["walk_total_loads"] == 64)
        & (frame["chain_steps"] * counts == 64)
        & (frame["initial_loads_per_invocation"] == counts)
        & (frame["dependent_loads_per_invocation"] == 64 - counts)
        & frame["notes"].str.contains(r"(?:^|;)chain_start_mapping=bijective_lane_block_permutation(?:;|$)")
    )
    if not valid.all():
        raise ValueError("Inconsistent load counts or missing bijective starting-ID permutation.")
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


def _build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["variant", "problem_size"], as_index=False)
        .agg(
            sample_count=("gpu_ms", "count"),
            correctness_pass_rate=("correctness_pass", "mean"),
            walk_total_loads=("walk_total_loads", "first"),
            initial_loads_per_invocation=("initial_loads_per_invocation", "first"),
            dependent_loads_per_invocation=("dependent_loads_per_invocation", "first"),
            gpu_ms_median=("gpu_ms", "median"),
            gpu_ms_p95=("gpu_ms", _quantile_95),
            throughput_median=("throughput", "median"),
            gbps_median=("gbps", "median"),
        )
        .sort_values(["problem_size", "variant"])
        .reset_index(drop=True)
    )


def _build_latency(summary: pd.DataFrame) -> pd.DataFrame:
    latency = summary.copy()
    # The first request of each chain uses a computed address, not a loaded pointer.
    latency["total_loads"] = latency["problem_size"] * latency["walk_total_loads"]
    latency["loads_per_second_median"] = latency["total_loads"] / (latency["gpu_ms_median"] / 1000.0)
    latency["ns_per_requested_load_median"] = (
        latency["gpu_ms_median"] * 1.0e6 / latency["total_loads"]
    )
    return latency[
        [
            "variant",
            "problem_size",
            "walk_total_loads",
            "initial_loads_per_invocation",
            "dependent_loads_per_invocation",
            "total_loads",
            "gpu_ms_median",
            "loads_per_second_median",
            "ns_per_requested_load_median",
        ]
    ]


def _build_relative(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary[summary["variant"] == BASELINE_VARIANT][
        ["problem_size", "gpu_ms_median", "throughput_median", "gbps_median"]
    ].rename(
        columns={
            "gpu_ms_median": "baseline_gpu_ms_median",
            "throughput_median": "baseline_throughput_median",
            "gbps_median": "baseline_gbps_median",
        }
    )
    relative = summary.merge(baseline, on="problem_size", how="inner")
    relative["slowdown_vs_single_chain"] = relative["gpu_ms_median"] / relative["baseline_gpu_ms_median"]
    relative["throughput_ratio_vs_single_chain"] = (
        relative["throughput_median"] / relative["baseline_throughput_median"]
    )
    relative["gbps_ratio_vs_single_chain"] = relative["gbps_median"] / relative["baseline_gbps_median"]
    return relative[
        [
            "variant",
            "problem_size",
            "gpu_ms_median",
            "slowdown_vs_single_chain",
            "throughput_median",
            "throughput_ratio_vs_single_chain",
            "gbps_median",
            "gbps_ratio_vs_single_chain",
        ]
    ]


def _build_checksums(frame: pd.DataFrame) -> pd.DataFrame:
    checksums = (
        frame.groupby(["variant", "problem_size"], as_index=False)
        .agg(
            checksum_unique=("result_checksum", "nunique"),
            first_checksum=("result_checksum", "first"),
        )
        .sort_values(["problem_size", "variant"])
        .reset_index(drop=True)
    )
    checksums["checksum_stable"] = checksums["checksum_unique"] == 1
    return checksums


def _build_stability(summary: pd.DataFrame) -> pd.DataFrame:
    stability = summary[["variant", "problem_size", "gpu_ms_median", "gpu_ms_p95"]].copy()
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
    latency = _build_latency(summary)
    relative = _build_relative(summary)
    checksums = _build_checksums(frame)
    stability = _build_stability(summary)
    generated_tables.append(_write_table(summary, "dependent_load_latency_summary.csv"))
    generated_tables.append(_write_table(latency, "dependent_load_latency_per_load_latency.csv"))
    generated_tables.append(_write_table(relative, "dependent_load_latency_relative.csv"))
    generated_tables.append(_write_table(checksums, "dependent_load_latency_checksums.csv"))
    generated_tables.append(_write_table(stability, "dependent_load_latency_stability.csv"))
    write_analysis_provenance(TABLES_DIR, [source_path], EXPERIMENT_ID, derived_tables=generated_tables, derived_charts=generated_charts, analysis_tools=[Path(__file__)])
    print(
        f"[ok] Wrote {EXPERIMENT_ID} analysis tables from {source_path.name} on "
        f"{metadata.get('gpu_name', 'unknown_gpu')}."
    )


if __name__ == "__main__":
    main()
