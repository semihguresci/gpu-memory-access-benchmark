#!/usr/bin/env python3
"""Compare matched GPU timings and idealized streaming rates for the twelve exercises."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

from experiment_manifest import ROOT
from experiment_workflow import load_enabled_experiment_configs


# The first entry in each tuple is the baseline. Copy is a reference only.
GROUPS = {
    "49": [("scalar", "vec4")],
    "50": [(f"scalar_r{depth}", f"vec4_r{depth}") for depth in (1, 4, 16)],
    "33": [("row_major_copy",), ("naive_transpose", "tiled_transpose", "tiled_transpose_padded")],
    "51": [("direct", "tile_a", "tile_b", "tile_both")],
    "21": [("global_atomic", "shared_tree")],
    "22": [tuple(f"items_per_thread_{width}" for width in (1, 2, 4, 8))],
    "23": [(f"global_atomics_{skew}", f"privatized_shared_{skew}")
           for skew in ("uniform", "hot_bin_90", "mixed_hotset_75")],
    "52": [("direct", "tile_interior", "tile_halo")],
    "34": [("4bit_8pass", "8bit_4pass")],
    "53": [("scattered_rows", "blocked_rows", "local_rows")],
    "54": [("scattered_particles", "grouped_cells", "spatial_order")],
    "55": [("fp32_split", "fp32_fused", "fp16_split"), ("fp16_split", "fp16_fused")],
}

MATCHED_CONTROLS = {
    "23": ("distribution", "seed", "bin_count"),
    "50": ("steps", "alpha"),
    "51": ("m", "n", "k"),
    "52": ("width", "height", "kernel", "boundary"),
    "53": ("rows", "columns", "nnz"),
    "54": ("grid_side", "cell_ranges", "candidates", "accepted"),
    "55": ("batch", "input_width", "hidden_width", "logits", "seed"),
}


def ideal_reuse_bytes(number: str, n: int, fields: dict[str, str]) -> int:
    """Cold logical inputs read once, final outputs written once, all temporaries retained on chip."""
    if number in {"49", "50"}:
        return 12 * n
    if number in {"22", "33", "34", "52"}:
        return 8 * n
    if number == "21":
        return 4 * (n + 1)
    if number == "23":
        return 4 * (n + int(fields["bin_count"]))
    if number == "51":
        return 4 * (n + int(fields["k"]) * (int(fields["m"]) + int(fields["n"])))
    if number == "53":
        return 4 * (int(fields["rows"]) + 1 + 2 * int(fields["nnz"]) + 2 * n)
    if number == "54":
        return 4 * (9 * n + int(fields["grid_side"]) ** 2 + 1)
    if number == "55":
        features, hidden, logits = (int(fields[key]) for key in ("input_width", "hidden_width", "logits"))
        weight_bytes = {"fp16": 2, "fp32": 4}[fields["weights"]]
        return (features + logits) * (4 * n + weight_bytes * hidden)
    raise ValueError(f"No ideal reuse model for experiment {number}")


def work_model(number: str, row: dict, baseline: str, fields: dict[str, str]) -> tuple[int, int]:
    """Return estimated global request bytes and useful FP32 operations per complete sample."""
    n = row["problem_size"]
    variant = row["variant"]
    if number == "21":
        # The original GB/s field counts logical input/output only. Model the
        # timed reset and both sides of each 32-bit atomic read-modify-write.
        atomics = n if variant == "global_atomic" else int(fields["group_count_x"])
        return 4 * n + 4 + 8 * atomics, 0
    if number == "33":
        return n * int(fields["payload_bytes_per_element"]), 0
    if number == "34":
        return int(fields["estimated_global_bytes_per_sort"]), 0
    traffic = int(fields["estimated_global_total_bytes"])
    if number in {"22", "23"}:
        return traffic, 0
    flops = int(fields["useful_flops"])
    if (fields["baseline"] != baseline or flops <= 0 or traffic <= 0
            or not 0 < int(fields["live_payload_bytes"]) <= int(fields["scratch_size_bytes"])
            or fields["gbps_basis"] != "estimated_source_level_storage_buffer_bytes"):
        raise ValueError(f"{variant}: inconsistent baseline, work or budget")
    return traffic, flops


def summarize(payload: dict, experiment_id: str) -> list[dict]:
    from refresh_experiment_reports import validate_export

    validate_export(payload, experiment_id)
    if payload["metadata"].get("timed_iterations") is None:
        raise ValueError(f"{experiment_id}: missing timed_iterations")
    number = experiment_id[:2]
    # Preserve the first parent for the split FP16 case while using it as
    # the reference for FP16 fusion.
    baselines = {}
    for group in GROUPS[number]:
        for member in group:
            baselines.setdefault(member, group[0])

    sizes = defaultdict(dict)
    samples = defaultdict(list)
    for row in payload["rows"]:
        n, variant, ms = row["problem_size"], row["variant"], row["gpu_ms"]
        if variant not in baselines or ms <= 0:
            raise ValueError(f"{experiment_id}: unknown variant or nonpositive time for {variant}")
        try:
            fields = dict(item.split("=", 1) for item in row["notes"].split(";") if "=" in item)
            work = work_model(number, row, baselines[variant], fields)
            footprint = ideal_reuse_bytes(number, n, fields)
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f"{variant}: missing or malformed work model") from error
        signature = (*work, footprint, row["dispatch_count"], row["notes"], fields)
        if sizes[n].setdefault(variant, signature) != signature:
            raise ValueError(f"{variant}: configuration changed within one case")
        if number not in {"21", "22", "23", "33", "34"}:
            budget = payload["metadata"].get("scratch_bytes_by_experiment", {}).get(experiment_id)
            if budget != int(fields["scratch_size_bytes"]):
                raise ValueError(f"{variant}: row disagrees with scratch budget")
            if not math.isclose(row["gbps"] * ms * 1e6, work[0]) or not math.isclose(row["throughput"] * ms / 1e3, n):
                raise ValueError(f"{variant}: rate disagrees with exported work")
        samples[n, variant].append(ms)

    rows = []
    for n, cases in sorted(sizes.items()):
        if cases.keys() != baselines.keys():
            raise ValueError(f"{experiment_id}: incomplete comparison for size {n}")
        for variant, baseline in baselines.items():
            traffic, flops, footprint, dispatches, notes, fields = cases[variant]
            if not 0 < footprint <= traffic or flops != cases[baseline][1]:
                raise ValueError(f"{variant}: invalid traffic or unmatched arithmetic")
            for key in MATCHED_CONTROLS.get(number, ()):
                if key not in fields or fields[key] != cases[baseline][-1].get(key):
                    raise ValueError(f"{variant}: missing or unmatched {key}")
            times = sorted(samples[n, variant])
            base = statistics.median(samples[n, baseline])
            median = statistics.median(times)
            p95 = statistics.quantiles(times, n=100, method="inclusive")[94] if len(times) > 1 else median
            rows.append(dict(experiment_id=experiment_id, problem_size=n, variant=variant, baseline=baseline,
                             dispatch_count=dispatches, samples=len(times), median_gpu_ms=median, p95_gpu_ms=p95,
                             speedup=base / median, estimated_request_bytes=traffic, ideal_reuse_bytes=footprint,
                             useful_flops=flops,
                             flops_per_requested_byte=flops / traffic, measured_gitems_s=n / (1e6 * median),
                             useful_gflops=flops / (1e6 * median), estimated_request_gbps=traffic / (1e6 * median),
                             notes=notes))
    return rows


def add_ceiling(row: dict, peak_gbps: float, peak_gflops: float) -> dict:
    if not all(math.isfinite(x) and x > 0 for x in (peak_gbps, peak_gflops)):
        raise ValueError("Both model peaks must be finite and positive")
    # Assume each modeled request reaches memory. Reuse can beat this estimate.
    # An add-only stream receives half the supplied two-operations-per-FMA peak.
    arithmetic_peak = peak_gflops / 2 if row["experiment_id"].startswith("49_") else peak_gflops
    arithmetic_ms = row["useful_flops"] / arithmetic_peak / 1e6
    time_ms = max(row["estimated_request_bytes"] / peak_gbps / 1e6, arithmetic_ms)
    reuse_ms = max(row["ideal_reuse_bytes"] / peak_gbps / 1e6, arithmetic_ms)
    return dict(row, peak_gbps=peak_gbps, peak_fp32_gflops=peak_gflops, streaming_model_ms=time_ms,
                streaming_ceiling_gitems_s=row["problem_size"] / (time_ms * 1e6),
                ideal_reuse_model_ms=reuse_ms, ideal_reuse_ceiling_gitems_s=row["problem_size"] / (reuse_ms * 1e6),
                measured_over_streaming_model=time_ms / row["median_gpu_ms"])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    from refresh_experiment_reports import load_export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak-gbps", required=True, type=float, help="Assumed decimal memory bandwidth in GB/s")
    parser.add_argument("--peak-gflops", required=True, type=float, help="Assumed FP32 FMA peak in GFLOP/s")
    parser.add_argument("--output", type=Path, default=ROOT / "results/tables/algorithm_track.csv")
    parser.add_argument("--exercise", choices=GROUPS, help="Restrict to a single experiment number, e.g. 51")
    args = parser.parse_args()
    configs = {item.id[:2]: item for item in load_enabled_experiment_configs().values()}
    output = []
    device = None
    for number in [args.exercise] if args.exercise else GROUPS:
        config = configs[number]
        payload = load_export(config.output_path, config.id)
        metadata = payload["metadata"]
        identity = (metadata["gpu_name"], metadata.get("gpu_device_uuid"), metadata["driver_version"])
        if device is not None and device != identity:
            raise ValueError("Different devices or drivers in the selected exports. Use --exercise for separate models.")
        device = identity
        digest = hashlib.sha256(config.output_path.read_bytes()).hexdigest()
        for row in summarize(payload, config.id):
            output.append(dict(add_ceiling(row, args.peak_gbps, args.peak_gflops), gpu_name=identity[0],
                               gpu_device_uuid=identity[1], driver_version=identity[2],
                               measurement_revision=metadata.get("measurement_revision"),
                               exported_at_utc=metadata["exported_at_utc"], raw_sha256=digest))
    write_csv(args.output, output)
    print(f"Wrote {len(output)} cases to {args.output}")


if __name__ == "__main__":
    main()
