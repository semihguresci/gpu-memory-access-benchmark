# Matrix Multiplication results

**480/480 timed samples passed** across 24 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:10:45.197633Z · 3 warmups and 20 timed samples per case · validation layers off
- 268,435,456 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 4096 × 4096 outputs with K = 128

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `direct` | `direct` | 1 | 5407.008 | 5409.818 | 1.000× | 794.33 | 3189.75 |
| `tile_a` | `direct` | 1 | 3403.664 | 3404.869 | 1.589× | 1261.87 | 2701.18 |
| `tile_b` | `direct` | 1 | 5861.792 | 5863.125 | 0.922× | 732.71 | 1568.45 |
| `tile_both` | `direct` | 1 | 3484.800 | 3485.573 | 1.552× | 1232.49 | 327.38 |

## Reading the comparison

The median time ratio for `direct` over `tile_both` was 1.552×. Staging both operands adds barriers and shared accesses. The two single-operand cases show the incremental effects at this shape.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `d3cbb92df5d7b080b069a57dff0ef660c3aae069d7c389c38498b858a58bf9cf`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
