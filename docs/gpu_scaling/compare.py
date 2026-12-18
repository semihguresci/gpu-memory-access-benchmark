"""Reproduce the two endpoint comparisons in the GPU scaling article. Python 3.10+."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
UNITS = {"49": "sums", "50": "outputs", "33": "entries", "51": "outputs",
         "21": "inputs", "22": "prefixes", "23": "values", "52": "pixels",
         "34": "keys", "53": "scalar outputs", "54": "particles", "55": "examples"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def p95(times):
    return quantiles(times, n=100, method="inclusive")[94]


def groups(data, eid, count, warmups, reference):
    meta = data["metadata"]
    for field in ("gpu_device_uuid", "driver_version", "vulkan_api_version"):
        require(meta[field] == reference[field], f"{eid} changed {field}")
    require(meta["timed_iterations"] == count and meta["warmup_iterations"] == warmups
            and not meta["validation_enabled"] and meta["gpu_timestamps_supported"], eid)
    runs = defaultdict(list)
    for row in data["rows"]:
        require(row["experiment_id"] == eid and row["correctness_pass"]
                and math.isfinite(row["gpu_ms"]) and row["gpu_ms"] > 0, f"{eid} invalid sample")
        runs[row["problem_size"], row["variant"]].append(row)
    for key, rows in runs.items():
        require(sorted(r["iteration"] for r in rows) == list(range(count)), f"{eid} incomplete {key}")
        require(len({r["dispatch_count"] for r in rows}) == 1, f"{eid} mixed operations")
    return {k: [r["gpu_ms"] for r in rows] for k, rows in runs.items()}


def same_build(meta, reference):
    for field in ("binary_sha256", "shader_bundle_sha256", "source_tree_sha256"):
        require(meta["provenance"][field] == reference["provenance"][field], field)


def read_track(archive, previous, reference):
    prefix = "previous/" if previous else "results/tables/"
    indexed = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(archive.read(prefix + "algorithm_track.csv").decode())):
        eid, key = row["experiment_id"], (int(row["problem_size"]), row["variant"])
        require(key not in indexed[eid], f"{eid} duplicate {key}")
        indexed[eid][key] = row
    require({eid[:2] for eid in indexed} == set(UNITS) and len(indexed) == 12, "track coverage")
    track = {}
    for eid, rows in indexed.items():
        path = (f"previous/{eid}/" if previous else f"experiments/{eid}/results/tables/")
        raw = archive.read(path + "benchmark_results.json")
        data = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        count, warmups = ((10, 3) if int(eid[:2]) >= 49 else (5, 2)) if previous else (20, 3)
        if not previous:
            same_build(data["metadata"], reference)
        times = groups(data, eid, count, warmups, reference)
        require(rows.keys() == times.keys(), f"{eid} mismatched cases")
        for (n, v), r in rows.items():
            t = times[n, v]
            require(r["raw_sha256"] == digest and int(r["samples"]) == count, eid)
            for field, measured in (("median_gpu_ms", median(t)), ("p95_gpu_ms", p95(t)),
                                    ("speedup", median(times[n, r["baseline"]]) / median(t))):
                require(math.isclose(float(r[field]), measured), f"{eid} {v} {field}")
        track[eid] = (rows, times)
    return track


def control_runs(folder, eid, n0, n1, variants, reference):
    runs = []
    for i, size in enumerate((n0, n1, n1, n0), 1):
        data = json.loads((folder / f"{eid[:2]}-{i}.json").read_bytes())
        same_build(data["metadata"], reference)
        run = groups(data, eid, 5, 2, reference)
        require(set(run) == {(size, v) for v in variants}, f"{eid} unexpected control cases")
        runs.append({v: run[size, v] for v in variants})
    return runs


def change(small, large, ratio):
    return 100 * (ratio * median(small) / median(large) - 1)


def compare(archive_path, controls):
    with ZipFile(archive_path) as archive:
        reference = json.loads(archive.read(
            "experiments/49_vector_addition/results/tables/benchmark_results.json"))["metadata"]
        old = read_track(archive, True, reference)
        new = read_track(archive, False, reference)
    for eid, (index, current) in new.items():
        old_index, prior = old[eid]
        n0, n1 = max(n for n, _ in prior), max(n for n, _ in current)
        ratio = n1 / n0
        variants = [v for n, v in current if n == n1]
        require(n1 > n0 and set(variants) == {v for n, v in prior if n == n0}, eid)
        repeat = n0 in {n for n, _ in current}
        if not repeat:
            runs = control_runs(controls, eid, n0, n1, variants, reference)
        for v in variants:
            a, b = prior[n0, v], current[n1, v]
            base = index[n1, v]["baseline"]
            require(base == old_index[n0, v]["baseline"], f"{eid} baseline changed")
            if repeat:
                s, l = current[n0, v], b
                pair1 = pair2 = ""
            else:
                s, l = runs[0][v] + runs[3][v], runs[1][v] + runs[2][v]
                pair1 = change(runs[0][v], runs[1][v], ratio)
                pair2 = change(runs[3][v], runs[2][v], ratio)
            row = dict(experiment_id=eid, variant=v, baseline=base, unit=UNITS[eid[:2]],
                       small_items=n0, large_items=n1, size_ratio=ratio,
                       archived_speedup=median(prior[n0, base])/median(a),
                       expanded_speedup=median(current[n1, base])/median(b),
                       historical_time_ratio=median(b)/median(a),
                       historical_rate_change_pct=change(a, b, ratio),
                       comparison="expanded sweep" if repeat else "separate ABBA",
                       matched_time_ratio=median(l)/median(s),
                       matched_rate_change_pct=change(s, l, ratio),
                       first_pair_rate_change_pct=pair1, second_pair_rate_change_pct=pair2)
            for label, t, n in (("archived", a, n0), ("expanded", b, n1),
                                ("matched_small", s, n0), ("matched_large", l, n1)):
                row[label + "_samples"] = len(t)
                row[label + "_median_us"] = 1000 * median(t)
                row[label + "_p95_us"] = 1000 * p95(t)
                row[label + "_million_items_s"] = n / (1000 * median(t))
            yield {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=RESULTS / "algorithm_experiments_2026-12-18.zip")
    parser.add_argument("--controls", type=Path, default=RESULTS / "scaling-study/controls")
    parser.add_argument("--output", type=Path, default=HERE / "comparison.csv")
    args = parser.parse_args()
    records = list(compare(args.archive, args.controls))
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified and compared {len(records)} variants.")
