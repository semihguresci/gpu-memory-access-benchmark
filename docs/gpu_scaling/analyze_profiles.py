"""Verify the paired launches and regenerate the profile tables without GPU access."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from run_algorithm_profiles import BUDGETS, DEFAULT_OUT, PHASES, comparisons, notes, plan, validate


SENSORS = ("graphics_mhz", "memory_mhz", "temperature_c", "power_w", "gpu_util_pct", "memory_util_pct")
DURATIONS = (*PHASES, "full_wall", "upload_gpu", "prepare_gpu", "readback_gpu", "layout_once")
BOUNDARIES = ("gpu", "dispatch_io_wall", "full_wall")


def save(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


def telemetry(data):
    samples = data["telemetry"]
    start, end = samples[0], samples[-1]
    result = {"samples": len(samples), "start_ns": start["time_ns"], "end_ns": end["time_ns"],
              "window_s": (end["time_ns"] - start["time_ns"]) / 1e9,
              "poll_cost_ms": median(s["read_duration_ns"] for s in samples) / 1e6}
    for key in SENSORS:
        series = [s[key] for s in samples]
        for op in (min, median, max):
            result[f"{key}_{op.__name__}"] = op(series)
    result["board_energy_j"] = None
    result["power_integral_j"] = math.fsum(
        (b["time_ns"] - a["time_ns"]) * (b["power_w"] + a["power_w"]) / 2e9
        for a, b in zip(samples, samples[1:]))
    if start["energy_mj"] is not None and end["energy_mj"] is not None:
        if end["energy_mj"] < start["energy_mj"]:
            raise ValueError("Board energy counter reset")
        result["board_energy_j"] = (end["energy_mj"] - start["energy_mj"]) / 1000
    return result


def launch(rows):
    """One observation per variant per process. Compute sums before medians."""
    ns = [notes(r) for r in rows]
    first = ns[0]
    number = rows[0]["experiment_id"][:2]
    items = rows[0]["problem_size"]
    gpu_ms = median(row["gpu_ms"] for row in rows)
    # Keep logical payload and estimated shader requests separate from physical traffic.
    if number == "21":
        requested = int(first["logical_bytes_touched"])
    elif number == "33":
        requested = items * int(first["payload_bytes_per_element"])
    elif number == "34":
        requested = int(first["estimated_global_bytes_per_sort"])
    else:
        requested = int(first["estimated_global_total_bytes"])
    for row in rows:
        if not math.isclose(requested / (row["gpu_ms"] * 1e6), row["gbps"], rel_tol=1e-6):
            raise ValueError("Source byte count does not reproduce the reported effective rate")
    result = {"items": items, "timings": len(rows), "gpu_ms": gpu_ms,
              "million_items_s": items / (gpu_ms * 1000),
              "byte_basis": "logical_payload" if number in ("21", "33") else "estimated_requests",
              "model_bytes": requested, "model_gbps": requested / (gpu_ms * 1e6),
              "upload_bytes": first.get("upload_bytes", first.get("input_bytes") if number == "21" else None),
              "readback_bytes": first.get("readback_bytes", first.get("output_bytes") if number == "21" else None)}
    for phase in DURATIONS:
        key = phase + "_ns"
        result[phase + "_ms"] = median(int(n[key]) for n in ns) / 1e6 if key in first else None
    result["dispatch_io_wall_ms"] = median(
        int(n.get("upload_wall_ns", 0)) + int(n["dispatch_wall_ns"]) + int(n.get("readback_wall_ns", 0))
        for n in ns) / 1e6
    result["gpu_share_pct"] = median(
        r["gpu_ms"] * 1e8 / int(n["full_wall_ns"]) for r, n in zip(rows, ns))
    return result


def read_launches(source, table):
    observations, sensors = {}, []
    builds = set()
    for number in BUDGETS:
        cases = [c for c in table if c["experiment_id"][:2] == number]
        last_end = 0
        for run, size, budget in plan(number):
            path = source / f"{number}-{size}-{run:02d}.json"
            raw = path.read_bytes()
            data = json.loads(raw)
            validate(data, cases, run, size)
            meta = data["metadata"]
            provenance = meta["provenance"]
            expected = int(budget[:-1]) * 2**20 if budget.endswith("M") else int(budget)
            experiment = cases[0]["experiment_id"]
            if meta["scratch_bytes_by_experiment"] != {experiment: expected}:
                raise ValueError(f"{path} has an unexpected scratch budget")
            builds.add((meta["gpu_device_uuid"], meta["driver_version"], meta["vulkan_api_version"],
                        meta["nvml_interval_ms"], provenance["binary_sha256"], provenance["source_tree_sha256"],
                        provenance["shader_bundle_sha256"]))
            config = {"experiment_id": experiment, "size": size, "run": run,
                      "order": "forward" if run % 2 else "reverse"}
            report = telemetry(data)
            if report["start_ns"] < last_end:
                raise ValueError(f"{path} is out of the planned launch order")
            last_end = report["end_ns"]
            sensors.append({**config, **report, "gpu_name": meta["gpu_name"], "driver": meta["driver_version"],
                            "vulkan": meta["vulkan_api_version"], "interval_ms": meta["nvml_interval_ms"],
                            "binary_sha256": provenance["binary_sha256"],
                            "source_tree_sha256": provenance["source_tree_sha256"],
                            "shader_bundle_sha256": provenance["shader_bundle_sha256"],
                            "raw_sha256": hashlib.sha256(raw).hexdigest()})
            for case in cases:
                variant = case["variant"]
                rows = [r for r in data["rows"] if r["variant"] == variant]
                observations[experiment, variant, size, run] = {**config, "variant": variant,
                                                               "baseline": case["baseline"], **launch(rows)}
    if len(builds) != 1:
        raise ValueError("Mixed hardware, software or telemetry configuration")
    return observations, sensors


def first_win(cost_ms, saved_ms):
    """First positive integer k for which k * saved_ms exceeds cost_ms."""
    # Medians of paired medians can fall on quarter nanoseconds. Compare
    # integer picoseconds so rounding cannot turn an exact tie into a win.
    gain_ps = round(saved_ms * 1e9)
    if gain_ps <= 0:
        return None
    return round(cost_ms * 1e9) // gain_ps + 1


def summarize(case, size, observations):
    experiment, variant, baseline = (case[k] for k in ("experiment_id", "variant", "baseline"))
    runs = [i for i, label, _ in plan(experiment[:2]) if label == size]
    targets = [observations[experiment, variant, size, i] for i in runs]
    bases = [observations[experiment, baseline, size, i] for i in runs]
    result = {"experiment_id": experiment, "variant": variant, "baseline": baseline, "size": size,
              "unit": case["unit"], "launches": len(runs), "timings": sum(t["timings"] for t in targets)}
    for key in ("items", "byte_basis", "model_bytes", "upload_bytes", "readback_bytes"):
        if len({t[key] for t in targets}) != 1:
            raise ValueError(f"Inconsistent {key} for {variant}")
        result[key] = targets[0][key]
    for key in ("gpu_ms", "dispatch_io_wall_ms", "gpu_share_pct", "million_items_s", "model_gbps",
                *(p + "_ms" for p in DURATIONS)):
        values = [t[key] for t in targets]
        result[key] = None if all(v is None for v in values) else median(values)
    result["gpu_min_ms"] = min(t["gpu_ms"] for t in targets)
    result["gpu_max_ms"] = max(t["gpu_ms"] for t in targets)
    costs = [(t["layout_once_ms"] or 0) - (b["layout_once_ms"] or 0) for t, b in zip(targets, bases)]
    result["extra_layout_ms"] = median(costs)
    for boundary in BOUNDARIES:
        key = boundary + "_ms"
        ratios = [b[key] / t[key] for t, b in zip(targets, bases)]
        gains = [b[key] - t[key] for t, b in zip(targets, bases)]
        result[boundary + "_speedup"] = median(ratios)
        result[boundary + "_wins"] = sum(delta > 0 for delta in gains)
        result[boundary + "_saved_ms"] = median(gains)
        result[boundary + "_first_win"] = first_win(median(costs), median(gains)) if baseline != variant else None
        result[boundary + "_one_use_speedup"] = median(
            (b[key] + (b["layout_once_ms"] or 0)) / (t[key] + (t["layout_once_ms"] or 0))
            for t, b in zip(targets, bases))
        if boundary == "gpu":
            result["forward_speedup"] = median(ratios[::2])
            result["reverse_speedup"] = median(ratios[1::2])
            result["min_speedup"], result["max_speedup"] = min(ratios), max(ratios)
            wins = [first_win(c, g) for c, g in zip(costs, gains) if g > 0]
            result["min_winning_reuses"] = min(wins, default=None)
            result["max_winning_reuses"] = max(wins, default=None)
    if size == "large":
        scale = int(case["large_items"]) / int(case["small_items"])
        changes = [100 * (scale * observations[experiment, variant, "small", i]["gpu_ms"] / t["gpu_ms"] - 1)
                   for i, t in zip(runs, targets)]
        result.update(previous_rate_change_pct=float(case["matched_rate_change_pct"]),
                      rate_change_pct=median(changes), min_rate_change_pct=min(changes),
                      max_rate_change_pct=max(changes))
    else:
        result.update(previous_rate_change_pct=None, rate_change_pct=None, min_rate_change_pct=None,
                      max_rate_change_pct=None)
    return result


def analyze(source, output):
    table = comparisons()
    observations, sensors = read_launches(source, table)
    summary = [summarize(c, label, observations) for c in table for label in ("small", "large")]
    output.mkdir(parents=True, exist_ok=True)
    save(output / "profile_runs.csv", list(observations.values()))
    save(output / "profile_telemetry.csv", sensors)
    save(output / "profile_summary.csv", summary)
    print(f"{len(sensors)} launches, {len(observations)} variant observations, "
          f"{sum(x['timings'] for x in summary)} timed iterations, {sum(x['samples'] for x in sensors)} polls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    analyze(args.source, args.output)
