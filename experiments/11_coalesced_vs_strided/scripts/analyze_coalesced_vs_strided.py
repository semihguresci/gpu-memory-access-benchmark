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
    validated_rows,
    write_analysis_provenance,
)

EXPERIMENT_ID = "11_coalesced_vs_strided"
REQUIRED_STRIDES = (1, 2, 4, 8, 16, 32, 64)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "results" / "tables"
CURRENT_JSON = TABLES_DIR / "benchmark_results.json"


def _parse_notes_field(notes: str) -> dict[str, str]:
    if not notes:
        return {}

    pairs: dict[str, str] = {}
    for token in notes.split(";"):
        chunk = token.strip()
        if not chunk or "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        pairs[key.strip()] = value.strip()
    return pairs


def _latest_run_path(runs_dir: Path) -> Path | None:
    candidates = sorted(path for path in runs_dir.rglob("*.json") if path.is_file()) if runs_dir.exists() else []
    return latest_compatible_run(candidates)


def _load_payload(input_path: Path) -> dict:
    return json.loads(input_path.read_text(encoding="utf-8"))


def _load_frame(input_path: Path) -> tuple[pd.DataFrame, dict]:
    payload = _load_payload(input_path)
    rows = validated_rows(payload, "11_coalesced_vs_strided", input_path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input benchmark JSON has no rows[] payload.")

    frame = pd.DataFrame(rows)
    if "experiment_id" not in frame.columns:
        raise ValueError("Input benchmark JSON is missing experiment_id rows.")

    frame = frame[frame["experiment_id"] == EXPERIMENT_ID].copy()
    if frame.empty:
        raise ValueError("Input benchmark JSON has rows but no Experiment 11 entries.")

    numeric_columns = ["problem_size", "iteration", "gpu_ms", "end_to_end_ms", "throughput", "gbps"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "dispatch_count" in frame.columns:
        frame["dispatch_count"] = pd.to_numeric(frame["dispatch_count"], errors="coerce")
    else:
        frame["dispatch_count"] = 1

    frame["variant"] = frame["variant"].fillna("unknown_variant").astype(str)
    if "notes" in frame.columns:
        frame["notes"] = frame["notes"].fillna("").astype(str)
    else:
        frame["notes"] = ""

    if "correctness_pass" in frame.columns:
        frame["correctness_pass"] = frame["correctness_pass"].astype(str).str.strip().str.lower().isin(["1", "true", "yes"])
    else:
        frame["correctness_pass"] = False

    note_maps = frame["notes"].apply(_parse_notes_field)
    for field in ("stride", "destination_stride", "logical_elements", "source_span_bytes",
                  "destination_span_bytes", "scratch_size_bytes", "bytes_per_logical_element"):
        values = pd.to_numeric(note_maps.apply(lambda mapping: mapping.get(field)), errors="coerce")
        if not ((values > 0) & (values % 1 == 0)).all():
            raise ValueError(f"{input_path}: invalid or missing {field}. Recollect the source-only stride sweep.")
        frame[field] = values.astype(int)

    metadata = payload.get("metadata", {})
    iterations = int(metadata.get("timed_iterations", 0))
    if iterations <= 0 or len(frame) != iterations * len(REQUIRED_STRIDES):
        raise ValueError(f"{input_path}: incomplete stride sweep.")
    expected = {(stride, iteration) for stride in REQUIRED_STRIDES for iteration in range(iterations)}
    if set(zip(frame["stride"], frame["iteration"])) != expected:
        raise ValueError(f"{input_path}: missing or duplicate stride/iteration pairs.")
    if (frame["problem_size"].nunique() != 1 or frame["scratch_size_bytes"].nunique() != 1
            or not (frame["variant"] == "stride_" + frame["stride"].astype(str)).all()
            or not (frame["logical_elements"] == frame["problem_size"]).all()
            or not (frame["dispatch_count"] == 1).all()
            or not (frame["bytes_per_logical_element"] == 8).all()
            or not (frame["destination_stride"] == 1).all()
            or not (frame["destination_span_bytes"] == frame["logical_elements"] * 4).all()
            or not (frame["source_span_bytes"] == frame["destination_span_bytes"] * frame["stride"]).all()
            or not (frame["source_span_bytes"] <= frame["scratch_size_bytes"] // 2).all()):
        raise ValueError(f"{input_path}: inconsistent source-only stride sweep.")

    frame["access_pattern"] = note_maps.apply(lambda mapping: mapping.get("access_pattern", "unknown"))
    frame["coalesced_baseline"] = frame["stride"] == 1
    return frame, metadata


def _load_source_frame(skip_current: bool) -> tuple[pd.DataFrame, dict, Path]:
    if not skip_current and CURRENT_JSON.exists():
        frame, metadata = _load_frame(CURRENT_JSON)
        return frame, metadata, CURRENT_JSON

    latest_run = _latest_run_path(RUNS_DIR)
    if latest_run is None:
        if CURRENT_JSON.exists():
            frame, metadata = _load_frame(CURRENT_JSON)
            return frame, metadata, CURRENT_JSON
        raise FileNotFoundError(
            "No benchmark_results.json or archived run JSON found for Experiment 11. "
            "Run data collection first."
        )

    frame, metadata = _load_frame(latest_run)
    return frame, metadata, latest_run


def _quantile_95(series: pd.Series) -> float:
    return float(series.quantile(0.95))


def _build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(["variant", "stride"], as_index=False)
        .agg(
            sample_count=("gpu_ms", "count"),
            correctness_pass_rate=("correctness_pass", "mean"),
            gpu_ms_mean=("gpu_ms", "mean"),
            gpu_ms_median=("gpu_ms", "median"),
            gpu_ms_p95=("gpu_ms", _quantile_95),
            gpu_ms_std=("gpu_ms", lambda series: float(series.std(ddof=0))),
            gbps_mean=("gbps", "mean"),
            gbps_median=("gbps", "median"),
            gbps_p95=("gbps", _quantile_95),
            gbps_std=("gbps", lambda series: float(series.std(ddof=0))),
            end_to_end_ms_median=("end_to_end_ms", "median"),
            throughput_median=("throughput", "median"),
            logical_elements=("logical_elements", "median"),
            destination_stride=("destination_stride", "first"),
            source_span_bytes=("source_span_bytes", "first"),
            destination_span_bytes=("destination_span_bytes", "first"),
            scratch_size_bytes=("scratch_size_bytes", "first"),
            bytes_per_logical_element=("bytes_per_logical_element", "median"),
            access_pattern=("access_pattern", "first"),
            coalesced_baseline=("coalesced_baseline", "first"),
        )
        .sort_values(["stride", "variant"])
        .reset_index(drop=True)
    )

    summary["gpu_ms_cv"] = summary["gpu_ms_std"] / summary["gpu_ms_mean"]
    summary["gbps_cv"] = summary["gbps_std"] / summary["gbps_mean"]
    summary["useful_bytes"] = summary["logical_elements"] * summary["bytes_per_logical_element"]
    summary["total_span_bytes"] = summary["source_span_bytes"] + summary["destination_span_bytes"]
    summary["span_multiplier"] = summary["total_span_bytes"] / summary["useful_bytes"]
    summary["unused_span_pct"] = 100.0 * (1.0 - summary["useful_bytes"] / summary["total_span_bytes"])
    summary["p95_to_median_gpu_ms"] = summary["gpu_ms_p95"] / summary["gpu_ms_median"]
    summary["p95_to_median_gbps"] = summary["gbps_p95"] / summary["gbps_median"]

    return summary


def _build_relative(summary: pd.DataFrame) -> pd.DataFrame:
    baseline_rows = summary[summary["stride"] == 1]
    if baseline_rows.empty:
        raise ValueError("Could not find stride_1 baseline in summary data.")

    baseline = baseline_rows.iloc[0]
    relative = summary.copy()
    relative["slowdown_vs_stride_1"] = relative["gpu_ms_median"] / float(baseline["gpu_ms_median"])
    relative["delta_gpu_ms_vs_stride_1_pct"] = (
        (relative["gpu_ms_median"] - float(baseline["gpu_ms_median"])) / float(baseline["gpu_ms_median"])
    ) * 100.0
    relative["bandwidth_ratio_vs_stride_1"] = relative["gbps_median"] / float(baseline["gbps_median"])
    relative["bandwidth_loss_pct"] = (1.0 - relative["bandwidth_ratio_vs_stride_1"]) * 100.0

    columns = [
        "variant",
        "stride",
        "gpu_ms_median",
        "slowdown_vs_stride_1",
        "delta_gpu_ms_vs_stride_1_pct",
        "gbps_median",
        "bandwidth_ratio_vs_stride_1",
        "bandwidth_loss_pct",
    ]
    return relative[columns].sort_values(["stride", "variant"]).reset_index(drop=True)


def _build_stability(summary: pd.DataFrame) -> pd.DataFrame:
    stability = summary[
        [
            "variant",
            "stride",
            "gpu_ms_p95",
            "p95_to_median_gpu_ms",
            "gpu_ms_cv",
            "gbps_p95",
            "p95_to_median_gbps",
            "gbps_cv",
            "sample_count",
            "correctness_pass_rate",
        ]
    ].copy()
    return stability.sort_values(["stride", "variant"]).reset_index(drop=True)


def _build_footprint(summary: pd.DataFrame) -> pd.DataFrame:
    footprint = summary[
        [
            "variant",
            "stride",
            "logical_elements",
            "destination_stride",
            "source_span_bytes",
            "destination_span_bytes",
            "scratch_size_bytes",
            "useful_bytes",
            "total_span_bytes",
            "span_multiplier",
            "unused_span_pct",
            "bytes_per_logical_element",
            "access_pattern",
            "coalesced_baseline",
        ]
    ].copy()
    return footprint.sort_values(["stride", "variant"]).reset_index(drop=True)


def _write_table(frame: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, float_format="%.6f")
    return output_path


def main() -> None:
    generated_tables: list[Path] = []
    generated_charts: list[Path | None] = []
    parser = argparse.ArgumentParser(description="Analyze Experiment 11 coalesced vs strided access data.")
    parser.add_argument(
        "--skip-current",
        action="store_true",
        help="Prefer the latest archived run under runs/ instead of results/tables/benchmark_results.json.",
    )
    args = parser.parse_args()

    frame, metadata, source_path = _load_source_frame(skip_current=args.skip_current)

    summary = _build_summary(frame)
    relative = _build_relative(summary)
    stability = _build_stability(summary)
    footprint = _build_footprint(summary)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    generated_tables.append(_write_table(summary, TABLES_DIR / "coalesced_vs_strided_summary.csv"))
    generated_tables.append(_write_table(relative, TABLES_DIR / "coalesced_vs_strided_relative.csv"))
    generated_tables.append(_write_table(stability, TABLES_DIR / "coalesced_vs_strided_stability.csv"))
    generated_tables.append(_write_table(footprint, TABLES_DIR / "coalesced_vs_strided_footprint.csv"))

    rows = int(frame.shape[0])
    variants = int(summary.shape[0])
    source_label = source_path.resolve().relative_to(ROOT.resolve()).as_posix()
    gpu_name = str(metadata.get("gpu_name", "unknown_gpu"))
    write_analysis_provenance(TABLES_DIR, [source_path], EXPERIMENT_ID, derived_tables=generated_tables, derived_charts=generated_charts, analysis_tools=[Path(__file__)])
    print(f"[ok] Wrote Experiment 11 analysis tables from {source_label} ({rows} rows, {variants} variants on {gpu_name}).")


if __name__ == "__main__":
    main()
