# Neural Network Inference results

**240/240 timed samples passed** across 12 cases. Each warmup and timed sample included a full bitwise check against the CPU reference.

- NVIDIA GeForce RTX 2080 SUPER · Vulkan 1.4.341 · driver 2559967232
- 2026-12-18T17:19:24.754968Z · 3 warmups and 20 timed samples per case · validation layers off
- 134,217,728 bytes of total scratch · measurement revision `2026-12-12-benchmark-integrity`

## Largest workload · 299,579 samples

| Variant | Baseline | Passes | Median µs | p95 µs | Speedup | Useful GFLOP/s | Estimated GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32_split` | `fp32_split` | 3 | 6962.992 | 7027.416 | 1.000× | 132.17 | 547.96 |
| `fp32_fused` | `fp32_split` | 2 | 6781.040 | 6782.358 | 1.027× | 135.72 | 551.35 |
| `fp16_split` | `fp32_split` | 3 | 3503.728 | 3506.062 | 1.987× | 262.66 | 826.30 |
| `fp16_fused` | `fp16_split` | 2 | 3321.808 | 3323.046 | 1.055× | 277.05 | 848.47 |

## Reading the comparison

With ReLU fused, the FP32/packed FP16 time ratio was 2.041×. The table compares fusion within each weight format. Exactly representable synthetic weights keep arithmetic in FP32 and leave trained-model accuracy untested.

Speedup divides baseline time by variant time. GPU timestamps include dispatch dependencies and exclude transfers and CPU validation. GB/s counts estimated storage-buffer requests. Cache reuse can raise this rate above physical memory bandwidth. Small differences on one device need repeat runs.

## Evidence

- [Experiment plan](plan.md) · [Ceiling model](../../docs/algorithm_experiments.md)
- [benchmark_results.json](./results/tables/benchmark_results.json) · SHA-256 `66094b1da3277ba5c1b9eef87dc5529ac6506c1c29163d1efd64d38febe67c85`
- [gpu_time.png](./results/charts/gpu_time.png)
- [algorithm_summary.csv](./results/tables/algorithm_summary.csv)
