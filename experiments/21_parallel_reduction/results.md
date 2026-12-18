# Experiment 21 Results: Parallel Reduction

## Run status and provenance

- Current export: **240/240 correctness checks passed**, 2 variants, 6 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `13610fd35a5706415f3cd59180a55fb450c0c0d629b99f7918fbf49836fdd708`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "21_parallel_reduction", "--iterations", "20", "--warmup", "3", "--size", "128M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\21_parallel_reduction\\results\\tables\\.collection-nqr1a85g\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-18T17:12:17.146728Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "c4daf6ef5dfa27912c1cf801c2f482a0f81e5925de6c800beb2ee4c6cbaaeec0", "git_revision": "f67a3f397a03eead062d2748bfc684ecca78b74e", "shader_bundle_file_count": 123, "shader_bundle_sha256": "e16262285c020aa35e46fe48ce0ab6ddf6f7f2f34e178864f92eb18849974b8d", "source_tree_sha256": "ae1c5cbe1eccbb0d5019afb1e7fea9b6cccbe3d0421ce29f82f59e784c82f45f", "working_tree_dirty": true}` |
| result_count | `12` |
| row_count | `240` |
| scratch_bytes_by_experiment | `{"21_parallel_reduction": 134217728}` |
| shader_binary_directory | `F:/Projects/gpu-memory-layout-playground/build-tests-vs/shaders` |
| shader_resolution | `build_directory_only` |
| timed_iterations | `20` |
| validation_enabled | `false` |
| vulkan_api_version | `1.4.341` |
| warmup_iterations | `3` |
| schema | `{"name": "gpu_memory_layout_results", "version": "1.2.0"}` |

## Key measurements

All cases share the reported **problem_size=16777215**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| global_atomic | 1 | 16777215 | 20 | 0.570672 | 29399050616.095 | 117.596209 |
| shared_tree | 1 | 16777215 | 20 | 0.551552 | 30418192663.611 | 121.672778 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261218_171217Z_larger.json](./runs/nvidia_geforce_rtx_2080_super/20261218_171217Z_larger.json).
- [parallel_reduction_gbps.png](./results/charts/parallel_reduction_gbps.png)
- [parallel_reduction_median_gpu_ms.png](./results/charts/parallel_reduction_median_gpu_ms.png)
- [parallel_reduction_speedup_vs_global_atomic.png](./results/charts/parallel_reduction_speedup_vs_global_atomic.png)
- [parallel_reduction_stability_ratio.png](./results/charts/parallel_reduction_stability_ratio.png)
- [parallel_reduction_relative.csv](./results/tables/parallel_reduction_relative.csv)
- [parallel_reduction_stability.csv](./results/tables/parallel_reduction_stability.csv)
- [parallel_reduction_status_overview.csv](./results/tables/parallel_reduction_status_overview.csv)
- [parallel_reduction_summary.csv](./results/tables/parallel_reduction_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- The global atomic and shared reduction have different communication structures; this is not a full multi-pass reduction study.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
