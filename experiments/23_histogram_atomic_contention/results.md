# Experiment 23 Results: Histogram and Atomic Contention

## Run status and provenance

- Current export: **120/120 correctness checks passed**, 6 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `e2aac2f7a45ce37fe0b08285e48f5219f4de00cb3516203b88052e536cccf77b`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "23_histogram_atomic_contention", "--iterations", "20", "--warmup", "3", "--size", "64M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\23_histogram_atomic_contention\\results\\tables\\.collection-q90n2cev\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-18T17:17:11.083183Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "c4daf6ef5dfa27912c1cf801c2f482a0f81e5925de6c800beb2ee4c6cbaaeec0", "git_revision": "f67a3f397a03eead062d2748bfc684ecca78b74e", "shader_bundle_file_count": 123, "shader_bundle_sha256": "e16262285c020aa35e46fe48ce0ab6ddf6f7f2f34e178864f92eb18849974b8d", "source_tree_sha256": "ae1c5cbe1eccbb0d5019afb1e7fea9b6cccbe3d0421ce29f82f59e784c82f45f", "working_tree_dirty": true}` |
| result_count | `6` |
| row_count | `120` |
| scratch_bytes_by_experiment | `{"23_histogram_atomic_contention": 67108864}` |
| shader_binary_directory | `F:/Projects/gpu-memory-layout-playground/build-tests-vs/shaders` |
| shader_resolution | `build_directory_only` |
| timed_iterations | `20` |
| validation_enabled | `false` |
| vulkan_api_version | `1.4.341` |
| warmup_iterations | `3` |
| schema | `{"name": "gpu_memory_layout_results", "version": "1.2.0"}` |

Exported configuration and metric definitions (all distinct values):

| Row-note field | Recorded values |
|---|---|
| atomic_rmw_model_bytes | 8 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| histogram_span_bytes | 1024 |
| input_span_bytes | 67107840 |
| scratch_size_bytes | 67108864 |
| seed | 2505432559, 3551032828, 3835118275 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |
| validation_mode | exact_histogram |

## Key measurements

All cases share the reported **problem_size=16776960**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| global_atomics_hot_bin_90 | 1 | 16776960 | 20 | 476.756624 | 35189781.132 | 0.422277 |
| global_atomics_mixed_hotset_75 | 1 | 16776960 | 20 | 239.906480 | 69931250.844 | 0.839175 |
| global_atomics_uniform | 1 | 16776960 | 20 | 204.766768 | 81932109.617 | 0.983185 |
| privatized_shared_hot_bin_90 | 1 | 16776960 | 20 | 18.990240 | 883452689.832 | 4.231955 |
| privatized_shared_mixed_hotset_75 | 1 | 16776960 | 20 | 55.097456 | 304496127.128 | 1.816624 |
| privatized_shared_uniform | 1 | 16776960 | 20 | 113.593728 | 147692662.247 | 1.338237 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261218_171711Z_larger.json](./runs/nvidia_geforce_rtx_2080_super/20261218_171711Z_larger.json).
- [histogram_atomic_contention_estimated_gbps.png](./results/charts/histogram_atomic_contention_estimated_gbps.png)
- [histogram_atomic_contention_median_gpu_ms.png](./results/charts/histogram_atomic_contention_median_gpu_ms.png)
- [histogram_atomic_contention_speedup_vs_global.png](./results/charts/histogram_atomic_contention_speedup_vs_global.png)
- [histogram_atomic_contention_stability_ratio.png](./results/charts/histogram_atomic_contention_stability_ratio.png)
- [histogram_atomic_contention_relative.csv](./results/tables/histogram_atomic_contention_relative.csv)
- [histogram_atomic_contention_stability.csv](./results/tables/histogram_atomic_contention_stability.csv)
- [histogram_atomic_contention_summary.csv](./results/tables/histogram_atomic_contention_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Each global atomic adds eight estimated request bytes. Skew and shared aggregation can change contention. These estimates exclude shared operations and cache behavior.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
