# Vector Addition

Compare scalar and four-wide FP32 loads and stores for a fixed sum.

- [Design, controls and validation](plan.md)
- [Measured results](results.md)
- [Algorithm sequence and performance model](../../docs/algorithm_experiments.md)

Run from the repository root after building the Release preset.

```powershell
python scripts/run_experiment_data_collection.py --experiment 49_vector_addition --size 256M --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe
python scripts/generate_experiment_artifacts.py --experiment 49_vector_addition
python scripts/refresh_experiment_reports.py --experiment 49_vector_addition
```
