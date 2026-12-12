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

EXPERIMENT_ID = "35_occupancy_modeling"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "results" / "tables"
CURRENT_JSON = TABLES_DIR / "benchmark_results.json"

ALLOCATION_FIELDS = (
    "smem_bytes_per_workgroup", "scratch_size_bytes", "live_buffer_count", "live_payload_bytes",
    "input_memory_type_index", "input_heap_index", "input_memory_property_flags",
    "output_memory_type_index", "output_heap_index", "output_memory_property_flags",
)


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
    notes = frame["notes"].fillna("").map(
        lambda text: dict(item.split("=", 1) for item in text.split(";") if "=" in item)
    )
    frame["placement"] = notes.map(lambda row: row.get("placement"))
    if frame["placement"].isna().all() and not frame["variant"].str.endswith("_staged").any():
        # Historic direct-only runs did not report actual heap or memory type.
        frame["placement"] = "host_visible_direct"
    for field in ALLOCATION_FIELDS:
        frame[field] = pd.to_numeric(notes.map(lambda row: row.get(field))).astype("Int64")
    expected = frame["variant"].str.endswith("_staged").map({True: "device_local_staged", False: "host_visible_direct"})
    if not frame["placement"].eq(expected).all():
        raise ValueError("Occupancy variant and placement labels disagree.")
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
        frame.groupby(["variant", "placement", "problem_size"], as_index=False)
        .agg(
            sample_count=("gpu_ms", "count"),
            correctness_pass_rate=("correctness_pass", "mean"),
            gpu_ms_median=("gpu_ms", "median"),
            gpu_ms_p95=("gpu_ms", _quantile_95),
            throughput_median=("throughput", "median"),
            gbps_median=("gbps", "median"),
            **{field: (field, "first") for field in ALLOCATION_FIELDS},
        )
        .sort_values(["problem_size", "variant"])
        .reset_index(drop=True)
    )


def _build_relative(summary: pd.DataFrame) -> pd.DataFrame:
    keys = ["problem_size", "placement"]
    baseline = summary[summary["variant"].isin(["low_smem", "low_smem_staged"])][
        [*keys, "variant", "gpu_ms_median", "gbps_median"]
    ].rename(columns={"variant": "baseline_variant", "gpu_ms_median": "baseline_gpu_ms_median",
                      "gbps_median": "baseline_gbps_median"})
    relative = summary.merge(baseline, on=keys, how="left", validate="many_to_one")
    if relative["baseline_variant"].isna().any():
        raise ValueError("Missing low_smem baseline for the same placement and problem size.")
    relative["slowdown_vs_low_smem"] = relative["gpu_ms_median"] / relative["baseline_gpu_ms_median"]
    relative["gbps_ratio_vs_low_smem"] = relative["gbps_median"] / relative["baseline_gbps_median"]
    return relative[
        [
            "variant",
            "baseline_variant",
            "placement",
            "problem_size",
            "gpu_ms_median",
            "slowdown_vs_low_smem",
            "gbps_median",
            "gbps_ratio_vs_low_smem",
        ]
    ]


def _build_stability(summary: pd.DataFrame) -> pd.DataFrame:
    stability = summary[["variant", "placement", "problem_size", "gpu_ms_median", "gpu_ms_p95"]].copy()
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
    generated_tables.append(_write_table(summary, "occupancy_modeling_summary.csv"))
    generated_tables.append(_write_table(relative, "occupancy_modeling_relative.csv"))
    generated_tables.append(_write_table(stability, "occupancy_modeling_stability.csv"))
    write_analysis_provenance(TABLES_DIR, [source_path], EXPERIMENT_ID, derived_tables=generated_tables, derived_charts=generated_charts, analysis_tools=[Path(__file__)])
    print(
        f"[ok] Wrote {EXPERIMENT_ID} analysis tables from {source_path.name} on "
        f"{metadata.get('gpu_name', 'unknown_gpu')}."
    )


if __name__ == "__main__":
    main()
