# SAXPY

Vary dependent arithmetic per input pair and compare scalar and four-wide access at each depth.

- [Design, controls and validation](plan.md)
- [Measured results](results.md)
- [Algorithm sequence and performance model](../../docs/algorithm_experiments.md)

Run from the repository root after building the Release preset.

```powershell
python scripts/run_experiment_data_collection.py --experiment 50_saxpy --size 256M --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe
python scripts/generate_experiment_artifacts.py --experiment 50_saxpy
python scripts/refresh_experiment_reports.py --experiment 50_saxpy
```
