# Sparse Matrix Multiplication results

**240/240 timed samples passed** across 12 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:19:09.852345Z · 3 warmups and 20 timed samples per case · validation layers off
- 134,217,728 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 4,194,304 output elements

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `scattered_rows` | `scattered_rows` | 1 | 453.584 | 483.912 | 1.000× | 147.95 | 998.68 |
| `blocked_rows` | `scattered_rows` | 1 | 390.256 | 391.274 | 1.162× | 171.96 | 1160.74 |
| `local_rows` | `scattered_rows` | 1 | 378.432 | 379.394 | 1.199× | 177.33 | 1197.00 |

## Reading the comparison

The median time ratio for `scattered_rows` over `local_rows` was 1.199×. All layouts compute the same dot products. The cost of remapping the dense rows and CSR indices is excluded.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `7af3dd0ba90783d104a1aacf7f592c251ba48a576bdb90031b41ab3be47e5d8c`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
