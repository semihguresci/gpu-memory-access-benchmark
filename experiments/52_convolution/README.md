# Convolution

Compare direct filtering, staging the interior and staging the full halo for a 3×3 convolution.

- [Design, controls and validation](plan.md)
- [Measured results](results.md)
- [Algorithm sequence and performance model](../../docs/algorithm_experiments.md)

Run from the repository root after building the Release preset.

```powershell
python scripts/run_experiment_data_collection.py --experiment 52_convolution --size 256M --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe
python scripts/generate_experiment_artifacts.py --experiment 52_convolution
python scripts/refresh_experiment_reports.py --experiment 52_convolution
```
