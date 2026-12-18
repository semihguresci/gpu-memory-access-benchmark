# Matrix Multiplication

Compare direct loads with workgroup tiling of each operand and both operands.

- [Design, controls and validation](plan.md)
- [Measured results](results.md)
- [Algorithm sequence and performance model](../../docs/algorithm_experiments.md)

Run from the repository root after building the Release preset.

```powershell
python scripts/run_experiment_data_collection.py --experiment 51_matrix_multiplication --size 256M --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe
python scripts/generate_experiment_artifacts.py --experiment 51_matrix_multiplication
python scripts/refresh_experiment_reports.py --experiment 51_matrix_multiplication
```
