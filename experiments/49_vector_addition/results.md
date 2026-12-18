# Vector Addition results

**160/160 timed samples passed** across 8 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:04:59.999906Z · 3 warmups and 20 timed samples per case · validation layers off
- 268,435,456 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 16,776,960 sums

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `scalar` | `scalar` | 1 | 468.688 | 497.318 | 1.000× | 35.80 | 429.55 |
| `vec4` | `scalar` | 1 | 494.320 | 503.470 | 0.948× | 33.94 | 407.27 |

## Reading the comparison

The median time ratio for `scalar` over `vec4` was 0.948×. Vector width also changes the number of active invocations. The timing cannot identify the machine instruction width.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `996cd28282dedd8ab7d08c1949847a39fa2043b0fae32c8acf580b494481fef5`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
