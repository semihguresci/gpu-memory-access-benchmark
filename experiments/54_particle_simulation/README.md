# Particle Simulation

Compare spatial layouts for a grid neighbor search and particle update.

- [Design, controls and validation](plan.md)
- [Measured results](results.md)
- [Three particle counts in randomized runs](../../docs/gpu_scaling_followup.md)
- [Algorithm sequence and performance model](../../docs/algorithm_experiments.md)

Run from the repository root after building the Release preset.

```powershell
python scripts/run_experiment_data_collection.py --experiment 54_particle_simulation --size 64M --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe
python scripts/generate_experiment_artifacts.py --experiment 54_particle_simulation
python scripts/refresh_experiment_reports.py --experiment 54_particle_simulation
```
