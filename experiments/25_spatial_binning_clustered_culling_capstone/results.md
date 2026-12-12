# Experiment 25 Results: Spatial Binning or Clustered Culling Capstone

## Run status and provenance

- Current export: **30/30 correctness checks passed**, 6 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `41394190146dff8d686f244d2fd8c7592738482f4de972e06a9c3beebded749b`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "25_spatial_binning_clustered_culling_capstone", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\25_spatial_binning_clustered_culling_capstone\\results\\tables\\.collection-cpc6ybdj\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:57:42.823973Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `6` |
| row_count | `30` |
| scratch_bytes_by_experiment | `{"25_spatial_binning_clustered_culling_capstone": 33554432}` |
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
| active_bin_count | 20, 64, 8 |
| atomic_rmw_model_bytes | 8 |
| bin_list_span_bytes | 32505856 |
| counter_span_bytes | 256 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| input_span_bytes | 1015808 |
| mean_active_bin_load | 15872.000000, 1984.000000, 6348.800000 |
| scratch_size_bytes | 33554432 |
| seed | 1476052534, 285682394, 641211877 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |
| validation_mode | per_bin_sorted_entity_ids |

## Key measurements

All cases share the reported **problem_size=126976**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| coherent_append_clustered | 1 | 126976 | 5 | 0.259776 | 488790342.449 | 9.775807 |
| coherent_append_uniform_dense | 1 | 126976 | 5 | 0.229088 | 554267355.776 | 11.085347 |
| coherent_append_uniform_sparse | 1 | 126976 | 5 | 0.232000 | 547310344.828 | 10.946207 |
| global_append_clustered | 1 | 126976 | 5 | 2.352992 | 53963634.385 | 1.079273 |
| global_append_uniform_dense | 1 | 126976 | 5 | 2.109376 | 60196001.092 | 1.203920 |
| global_append_uniform_sparse | 1 | 126976 | 5 | 2.589216 | 49040327.265 | 0.980807 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185742Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185742Z_benchmark_integrity.json).
- [spatial_binning_clustered_culling_capstone_estimated_gbps.png](./results/charts/spatial_binning_clustered_culling_capstone_estimated_gbps.png)
- [spatial_binning_clustered_culling_capstone_median_gpu_ms.png](./results/charts/spatial_binning_clustered_culling_capstone_median_gpu_ms.png)
- [spatial_binning_clustered_culling_capstone_speedup_vs_global.png](./results/charts/spatial_binning_clustered_culling_capstone_speedup_vs_global.png)
- [spatial_binning_clustered_culling_capstone_stability_ratio.png](./results/charts/spatial_binning_clustered_culling_capstone_stability_ratio.png)
- [spatial_binning_clustered_culling_capstone_relative.csv](./results/tables/spatial_binning_clustered_culling_capstone_relative.csv)
- [spatial_binning_clustered_culling_capstone_stability.csv](./results/tables/spatial_binning_clustered_culling_capstone_stability.csv)
- [spatial_binning_clustered_culling_capstone_summary.csv](./results/tables/spatial_binning_clustered_culling_capstone_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Each entity requests eight input bytes, an eight-byte counter update and a four-byte list write. GPU timing excludes CPU sorting.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
