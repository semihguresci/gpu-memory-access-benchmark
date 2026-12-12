# Experiment 23 Results: Histogram and Atomic Contention

## Run status and provenance

- Current export: **30/30 correctness checks passed**, 6 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `0b0e06cafc4b110cdf9f3aff537aa33f23bad7595e4ab76a7355da9afd4d788d`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "23_histogram_atomic_contention", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\23_histogram_atomic_contention\\results\\tables\\.collection-o1ixbdb1\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:57:28.253984Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `6` |
| row_count | `30` |
| scratch_bytes_by_experiment | `{"23_histogram_atomic_contention": 33554432}` |
| shader_binary_directory | `F:/Projects/gpu-memory-layout-playground/build-tests-vs/shaders` |
| shader_resolution | `build_directory_only` |
| timed_iterations | `5` |
| validation_enabled | `false` |
| vulkan_api_version | `1.4.341` |
| warmup_iterations | `2` |
| schema | `{"name": "gpu_memory_layout_results", "version": "1.2.0"}` |

Exported configuration and metric definitions (all distinct values):

| Row-note field | Recorded values |
|---|---|
| atomic_rmw_model_bytes | 8 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| histogram_span_bytes | 1024 |
| input_span_bytes | 33553408 |
| scratch_size_bytes | 33554432 |
| seed | 2505432559, 3551032828, 3835118275 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |
| validation_mode | exact_histogram |

## Key measurements

All cases share the reported **problem_size=8388352**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| global_atomics_hot_bin_90 | 1 | 8388352 | 5 | 237.686432 | 35291673.696 | 0.423500 |
| global_atomics_mixed_hotset_75 | 1 | 8388352 | 5 | 121.512032 | 69033097.891 | 0.828397 |
| global_atomics_uniform | 1 | 8388352 | 5 | 106.233728 | 78961288.076 | 0.947535 |
| privatized_shared_hot_bin_90 | 1 | 8388352 | 5 | 9.622272 | 871764173.783 | 4.176003 |
| privatized_shared_mixed_hotset_75 | 1 | 8388352 | 5 | 28.069184 | 298845595.226 | 1.782737 |
| privatized_shared_uniform | 1 | 8388352 | 5 | 58.059424 | 144478732.686 | 1.309067 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185728Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185728Z_benchmark_integrity.json).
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
