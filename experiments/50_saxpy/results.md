# SAXPY results

**480/480 timed samples passed** across 24 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:05:45.333858Z · 3 warmups and 20 timed samples per case · validation layers off
- 268,435,456 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 16,776,960 outputs

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `scalar_r1` | `scalar_r1` | 1 | 473.584 | 490.909 | 1.000× | 70.85 | 425.11 |
| `vec4_r1` | `scalar_r1` | 1 | 495.632 | 502.027 | 0.956× | 67.70 | 406.20 |
| `scalar_r4` | `scalar_r4` | 1 | 471.728 | 486.040 | 1.000× | 284.52 | 426.78 |
| `vec4_r4` | `scalar_r4` | 1 | 494.464 | 503.469 | 0.954× | 271.44 | 407.16 |
| `scalar_r16` | `scalar_r16` | 1 | 472.176 | 483.915 | 1.000× | 1137.00 | 426.37 |
| `vec4_r16` | `scalar_r16` | 1 | 494.880 | 504.424 | 0.954× | 1084.83 | 406.81 |

## Reading the comparison

At fixed scalar mapping, 16 updates took 0.997× the time of one update. Only one update computes ordinary SAXPY. The recurrence changes arithmetic and dependency depth together.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `d0fb111743011bd57a875b40640aec92f9ce98b6b47e2017207226c733f2ff38`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
