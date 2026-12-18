"""Counterbalanced Vulkan follow-up to docs/gpu_scaling_study.md."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

from experiment_manifest import ROOT
from gpu_telemetry import GpuTelemetry
from run_experiment_data_collection import _attach_provenance, _source_provenance


# Scratch budgets reproduce the two specific problem sizes in comparison.csv.
BUDGETS = {
    "53": ("32M", "128M"), "54": ("32M", "64M"), "55": ("32M", "128M"),
    "49": ("128M", "256M"), "50": ("128M", "256M"), "51": ("32M", "256M"),
    "52": ("32M", "256M"), "21": ("32M", "128M"), "22": ("6316036", "64M"),
    "23": ("32M", "64M"), "33": ("32M", "128M"), "34": ("128M", "256M"),
}
DEFAULT_OUT = ROOT / "results" / "algorithm-profiles"
PHASES = ("prepare", "reference", "upload_wall", "dispatch_wall", "readback_wall", "validation")


def comparisons():
    with (ROOT / "docs/gpu_scaling/comparison.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plan(number):
    # Balance size order within BOTH the forward and the reverse launches.
    for run in range(1, 9 if number in ("53", "54", "55") else 5):
        for index in ((0, 1) if run % 4 in (0, 1) else (1, 0)):
            yield run, ("small", "large")[index], BUDGETS[number][index]


def notes(row):
    return dict(part.split("=", 1) for part in row["notes"].split(";") if "=" in part)


def validate(data, cases, run, size):
    meta = data["metadata"]
    number = cases[0]["experiment_id"][:2]
    count = 4 if int(number) >= 49 else 2
    if (meta["measurement_revision"] != "algorithm-phase-profile-v1" or meta["validation_enabled"]
            or meta["timed_iterations"] != count or meta["warmup_iterations"] != 1
            or not meta["gpu_timestamps_supported"] or meta["gpu_device_uuid"] != meta["nvml_uuid"]):
        raise ValueError(f"Unexpected run metadata for {number}")
    expected = [(c["experiment_id"], c["variant"], int(c[size + "_items"]), i)
                for c in (cases if run % 2 else cases[::-1]) for i in range(count)]
    actual = [(r["experiment_id"], r["variant"], r["problem_size"], r["iteration"]) for r in data["rows"]]
    if actual != expected:
        raise ValueError(f"Wrong order, count or problem size for {number} {size}: {actual} vs {expected}")
    samples = data["telemetry"]
    if len(samples) < 2 or any(a["time_ns"] >= b["time_ns"] for a, b in zip(samples, samples[1:])):
        raise ValueError("Missing or non-monotonic telemetry")
    previous = samples[0]["time_ns"]
    costs = {}
    for row in data["rows"]:
        n = notes(row)
        if (row["correctness_pass"] is not True or int(n["profile_run"]) != run
                or not math.isfinite(row["gpu_ms"]) or row["gpu_ms"] <= 0):
            raise ValueError(f"Invalid timing or result for {number}")
        if not previous <= int(n["profile_start_ns"]) < int(n["profile_end_ns"]) <= samples[-1]["time_ns"]:
            raise ValueError(f"Iteration outside telemetry window or out of sequence for {number}")
        previous = int(n["profile_end_ns"])
        required = ["prepare", "dispatch_wall", "validation"]
        if number == "21" or int(number) >= 49:
            required.extend(["upload_wall", "readback_wall", "upload_gpu", "readback_gpu"])
        if number == "21":
            required.append("reference")
        if int(number) >= 49:
            required.extend(["prepare_gpu", "layout_once"])
        if any(int(n[key + "_ns"]) < 0 for key in required):
            raise ValueError(f"Negative phase duration for {number}")
        if sum(int(n.get(p + "_ns", 0)) for p in PHASES) != int(n["full_wall_ns"]):
            raise ValueError(f"Phase accounting failed for {number}")
        cost = int(n.get("layout_once_ns", 0))
        if cost != costs.setdefault(row["variant"], cost):
            raise ValueError("Layout cost changed within a launch")


def collect(binary: Path, out: Path, numbers, device, verbose):
    provenance = _source_provenance(binary)
    table = comparisons()
    out.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        cases = [c for c in table if c["experiment_id"][:2] == number]
        for run, size, budget in plan(number):
            target = out / f"{number}-{size}-{run:02d}.json"
            if target.exists():
                existing = json.loads(target.read_text(encoding="utf-8"))
                validate(existing, cases, run, size)
                recorded = existing["metadata"]["provenance"]
                if any(recorded[k] != provenance[k] for k in ("binary_sha256", "source_tree_sha256")):
                    raise ValueError("Source or binary changed. Use a fresh --out directory.")
                continue
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                path = Path(scratch) / target.name
                command = [str(binary), "--experiment", cases[0]["experiment_id"], "--size", budget,
                           "--warmup", "1", "--iterations", "4" if int(number) >= 49 else "2",
                           "--profile-run", str(run), "--output", str(path)]
                if verbose:
                    print(f"Collecting {target.name} ({budget})", flush=True)
                with GpuTelemetry(device=device) as monitor:
                    subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                _attach_provenance(path, provenance)
                data = json.loads(path.read_text(encoding="utf-8"))
                data["metadata"].update(nvml_uuid=monitor.vulkan_uuid, nvml_interval_ms=monitor.interval_ms)
                data["telemetry"] = monitor.samples
                validate(data, cases, run, size)
                path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                path.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", type=int, default=0, help="NVML device index, checked against Vulkan UUID")
    parser.add_argument("--experiments", nargs="+", choices=BUDGETS, default=list(BUDGETS))
    parser.add_argument("--verbose-progress", action="store_true")
    args = parser.parse_args()
    collect(args.binary.resolve(strict=True), args.out.resolve(), args.experiments, args.device, args.verbose_progress)
