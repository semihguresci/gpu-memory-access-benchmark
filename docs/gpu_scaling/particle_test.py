"""Collect and test the randomized three-size study in particle_design.md."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile

from analyze_profiles import HERE, comparisons, launch, notes, save, telemetry, validate
from experiment_manifest import ROOT
from gpu_telemetry import GpuTelemetry
from run_experiment_data_collection import _attach_provenance, _source_provenance


DESIGN = HERE / "particle_design.md"
DEFAULT = ROOT / "results" / "particle-blocks"
SIZES = {262144: "32M", 1048576: "64M", 4194304: "256M"}
SEED = 8263561168063901050
BLOCKS = 12
EXPERIMENT = "54_particle_simulation"


def schedule():
    rng = random.Random(SEED)
    for block in range(1, BLOCKS + 1):
        order = list(SIZES)
        rng.shuffle(order)
        for position, particles in enumerate(order, 1):
            yield block, position, particles


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_launch(data, block, particles):
    cases = [dict(c, test_items=str(particles)) for c in comparisons() if c["experiment_id"] == EXPERIMENT]
    validate(data, cases, block, "test")
    budget = int(SIZES[particles][:-1]) * 2**20
    if data["metadata"]["scratch_bytes_by_experiment"] != {EXPERIMENT: budget}:
        raise ValueError("Unexpected scratch budget")
    counts = {tuple(int(notes(row)[k]) for k in ("grid_side", "cell_ranges", "candidates", "accepted"))
              for row in data["rows"]}
    if len(counts) != 1 or 4 * next(iter(counts))[0]**2 != particles:
        raise ValueError("Different logical work across layouts")
    return next(iter(counts))


def collect(binary, directory, device, verbose):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use an empty results directory to keep the launch sequence intact")
    provenance = _source_provenance(binary)
    provenance.update(protocol_sha256=digest(DESIGN), study_script_sha256=digest(Path(__file__)))
    for block, position, particles in schedule():
        target = directory / f"{block:02d}-{position}-{particles}.json"
        if verbose:
            print(f"Collecting {target.name}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as work:
            path = Path(work) / target.name
            command = [str(binary), "--experiment", EXPERIMENT, "--size", SIZES[particles],
                       "--warmup", "1", "--iterations", "4", "--profile-run", str(block), "--output", str(path)]
            with GpuTelemetry(device=device) as monitor:
                subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            _attach_provenance(path, provenance)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["metadata"].update(nvml_uuid=monitor.vulkan_uuid, nvml_interval_ms=monitor.interval_ms)
            data["telemetry"] = monitor.samples
            validate_launch(data, block, particles)
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            path.replace(target)


def exact_p(log_ratios):
    """Two-sided test conditional on the remaining size's position in each block."""
    observed = abs(math.fsum(log_ratios))
    extreme = 0
    for signs in product((-1, 1), repeat=len(log_ratios)):
        statistic = abs(math.fsum(s * v for s, v in zip(signs, log_ratios)))
        if statistic >= observed or math.isclose(statistic, observed, rel_tol=1e-13, abs_tol=1e-15):
            extreme += 1
    return extreme / 2**len(log_ratios)


def holm(p_values):
    adjusted = [0.0] * len(p_values)
    bound = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        bound = max(bound, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, bound)
    return adjusted


def tests(observations):
    results = []
    sizes = list(SIZES)
    for a, b in zip(sizes, sizes[1:]):
        for key in ("scattered_million_s", "spatial_million_s", "spatial_speedup"):
            ratios = [observations[i, b][key] / observations[i, a][key] for i in range(1, BLOCKS + 1)]
            logs = [math.log(x) for x in ratios]
            ratio = math.exp(math.fsum(logs) / len(logs))
            results.append({"smaller": a, "larger": b, "outcome": key, "blocks": len(logs),
                            "geometric_ratio": ratio, "change_pct": (ratio - 1) * 100,
                            "min_ratio": min(ratios), "max_ratio": max(ratios),
                            "blocks_increasing": sum(r > 1 for r in ratios), "p_two_sided": exact_p(logs)})
    for row, adj in zip(results, holm([r["p_two_sided"] for r in results])):
        row["p_holm"] = adj
        row["reject_at_0.05"] = adj <= 0.05
    return results


def analyze(directory, output):
    builds, counts, observations = set(), {}, {}
    previous = 0
    for block, position, particles in schedule():
        path = directory / f"{block:02d}-{position}-{particles}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        work = validate_launch(data, block, particles)
        if work != counts.setdefault(particles, work):
            raise ValueError(f"{path} changed the logical input")
        meta = data["metadata"]
        provenance = meta["provenance"]
        builds.add((meta["gpu_device_uuid"], meta["driver_version"], meta["vulkan_api_version"],
                    meta["nvml_interval_ms"], provenance["binary_sha256"], provenance["source_tree_sha256"],
                    provenance["shader_bundle_sha256"], provenance["protocol_sha256"], provenance["study_script_sha256"]))
        board = telemetry(data)
        if board["start_ns"] < previous:
            raise ValueError(f"{path} is out of the randomized order")
        previous = board["end_ns"]
        metrics = {}
        for variant in ("scattered_particles", "grouped_cells", "spatial_order"):
            rows = [r for r in data["rows"] if r["variant"] == variant]
            metrics[variant] = launch(rows)
        base, grouped, spatial = metrics.values()
        observations[block, particles] = {
            "block": block, "position": position, "particles": particles, "grid_side": work[0],
            "order": "forward" if block % 2 else "reverse",
            "cell_ranges": work[1], "candidates": work[2], "accepted": work[3],
            "scattered_ms": base["gpu_ms"], "grouped_ms": grouped["gpu_ms"], "spatial_ms": spatial["gpu_ms"],
            "scattered_million_s": base["million_items_s"], "spatial_million_s": spatial["million_items_s"],
            "spatial_speedup": base["gpu_ms"] / spatial["gpu_ms"],
            "spatial_layout_ms": spatial["layout_once_ms"], "grouped_layout_ms": grouped["layout_once_ms"],
            "scattered_dispatch_io_wall_ms": base["dispatch_io_wall_ms"],
            "spatial_dispatch_io_wall_ms": spatial["dispatch_io_wall_ms"],
            "scattered_full_wall_ms": base["full_wall_ms"], "spatial_full_wall_ms": spatial["full_wall_ms"],
            **board, **{k: v for k, v in provenance.items() if k.endswith("_sha256")}, "raw_sha256": digest(path)}
    if len(builds) != 1:
        raise ValueError("Mixed hardware, software or protocol")
    output.mkdir(parents=True, exist_ok=True)
    save(output / "particle_blocks.csv", list(observations.values()))
    save(output / "particle_tests.csv", tests(observations))
    for n in SIZES:
        group = [r for (i, cnt), r in observations.items() if cnt == n]
        print(n, "particles, median speedup", round(median(r["spatial_speedup"] for r in group), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="BINARY", help="Run all blocks before analysis")
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--verbose-progress", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect.resolve(strict=True), args.source.resolve(), args.device, args.verbose_progress)
    analyze(args.source.resolve(), args.output)
