# Particle Simulation results

**240/240 timed samples passed** across 12 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:19:15.974822Z · 3 warmups and 20 timed samples per case · validation layers off
- 67,108,864 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 1,048,576 particles

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `scattered_particles` | `scattered_particles` | 1 | 2309.728 | 2360.422 | 1.000× | 106.66 | 237.75 |
| `grouped_cells` | `scattered_particles` | 1 | 726.864 | 730.467 | 3.178× | 338.94 | 755.50 |
| `spatial_order` | `scattered_particles` | 1 | 370.992 | 371.701 | 6.226× | 664.06 | 1480.21 |

## Reading the comparison

The median time ratio for `scattered_particles` over `spatial_order` was 6.226×. This covers a single step from a fixed snapshot. Building the grid and reordering the particles are outside the timing.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `31cccdfb365ac4704d5f9d5c33457e195f2300ca026ef2b72dcd4b4cdca81193`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
