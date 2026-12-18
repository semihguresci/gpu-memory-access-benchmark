# Convolution results

**360/360 timed samples passed** across 18 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:17:35.915461Z · 3 warmups and 20 timed samples per case · validation layers off
- 268,435,456 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 4096 × 4096 pixels

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `direct` | `direct` | 1 | 414.432 | 414.854 | 1.000× | 728.68 | 1619.30 |
| `tile_interior` | `direct` | 1 | 640.192 | 641.795 | 0.647× | 471.72 | 286.63 |
| `tile_halo` | `direct` | 1 | 661.808 | 662.718 | 0.626× | 456.31 | 229.74 |

## Reading the comparison

The median time ratio for `tile_interior` over `tile_halo` was 0.967×. Both staged paths synchronize once per group. Padding the input tile also changes edge handling and shared storage.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `5e214bdfe127c29a18b3746863f86767a07c84eee6ca782cce1fc6421a129a60`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
