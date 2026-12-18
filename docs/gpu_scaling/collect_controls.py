"""Collect the three missing size comparisons without changing the existing exports."""
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_experiment_data_collection import _attach_provenance, _source_provenance
from analyze_algorithm_track import summarize

PAIRS = {
    '22_prefix_sum_scan': ('6316036', '64M'),
    '33_two_dimensional_locality_transpose_study': ('32M', '128M'),
    '23_histogram_atomic_contention': ('32M', '64M'),
}

def main():
    binary = ROOT / 'build-tests-vs/Release/gpu_memory_layout_experiments.exe'
    out = ROOT / 'results/scaling-study/controls'
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT / 'results/algorithm_experiments_2026-12-18.zip') as archive:
        for eid, sizes in PAIRS.items():
            previous = json.loads(archive.read(f'previous/{eid}/benchmark_results.json'))
            current = json.loads(archive.read(f'experiments/{eid}/results/tables/benchmark_results.json'))
            expected = current['metadata']
            for i, index in enumerate((0, 1, 1, 0), 1):
                dest = out / f'{eid[:2]}-{i}.json'
                if dest.exists():
                    raise FileExistsError(dest)
                proven = _source_provenance(binary)
                if proven['binary_sha256'] != expected['provenance']['binary_sha256']:
                    raise ValueError('The binary differs from the expanded run.')
                print(f'{eid} run {i} of 4, size {sizes[index]}', flush=True)
                subprocess.run([str(binary), '--experiment', eid, '--size', sizes[index],
                                '--iterations', '5', '--warmup', '2', '--output', str(dest)],
                               cwd=ROOT, check=True)
                _attach_provenance(dest, proven)
                result = json.loads(dest.read_bytes())
                for key in ('gpu_device_uuid', 'driver_version', 'validation_enabled', 'measurement_revision'):
                    if result['metadata'][key] != expected[key]:
                        raise ValueError(key)
                for key in ('source_tree_sha256', 'shader_bundle_sha256'):
                    if result['metadata']['provenance'][key] != expected['provenance'][key]:
                        raise ValueError(key)
                rows = summarize(result, eid)
                target = (previous, current)[index]
                if {r['problem_size'] for r in rows} != {r['problem_size'] for r in target['rows']}:
                    raise ValueError('Unexpected problem size')
                print(len(rows), 'validated cases', flush=True)

if __name__ == '__main__':
    main()
