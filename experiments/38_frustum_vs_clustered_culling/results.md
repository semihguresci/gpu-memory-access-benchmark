# Experiment 38 Results: Frustum vs Clustered Culling

## Run status and provenance

- Current export: **60/60 correctness checks passed**, 4 variants, 3 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `f21d49bc079c5d47af2fd68ed38d4c406cb78c0250dbe0724f8e5238a6259481`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "38_frustum_vs_clustered_culling", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\38_frustum_vs_clustered_culling\\results\\tables\\.collection-i4zrjayd\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:56:30.300364Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `12` |
| row_count | `60` |
| scratch_bytes_by_experiment | `{"38_frustum_vs_clustered_culling": 33554432}` |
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
| expected_visible_count | 150734, 262144, 301923, 402678, 524288, 698880 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gbps_mode | estimated_global_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| logical_payload_bytes | 10485760, 12792792, 13977600, 4797240, 5242880, 9596300 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |

## Key measurements

All cases share the reported **problem_size=698880**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| clustered_culling_center_clustered | 1 | 698880 | 5 | 2.215904 | 315392724.595 | 6.475407 |
| clustered_culling_wide_scene | 1 | 698880 | 5 | 2.374624 | 294311857.372 | 5.543645 |
| frustum_direct_center_clustered | 1 | 698880 | 5 | 0.880320 | 793893129.771 | 15.902672 |
| frustum_direct_wide_scene | 1 | 698880 | 5 | 0.875936 | 797866510.795 | 14.629644 |

- center_clustered matched on `input_digest=12517677275860766436, visible_ids_digest=4879896308254490149, expected_visible_count=698880`.
- wide_scene matched on `input_digest=2284115141297590048, visible_ids_digest=13343759100155434181, expected_visible_count=402678`.

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185630Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185630Z_benchmark_integrity.json).
- [frustum_vs_clustered_culling_ms.png](./results/charts/frustum_vs_clustered_culling_ms.png)
- [frustum_vs_clustered_culling_relative.png](./results/charts/frustum_vs_clustered_culling_relative.png)
- [frustum_vs_clustered_culling_stability.png](./results/charts/frustum_vs_clustered_culling_stability.png)
- [frustum_vs_clustered_culling_throughput.png](./results/charts/frustum_vs_clustered_culling_throughput.png)
- [frustum_vs_clustered_culling_relative.csv](./results/tables/frustum_vs_clustered_culling_relative.csv)
- [frustum_vs_clustered_culling_stability.csv](./results/tables/frustum_vs_clustered_culling_stability.csv)
- [frustum_vs_clustered_culling_summary.csv](./results/tables/frustum_vs_clustered_culling_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- The two strategies share ordered input records and validate the same visible ID set. The test stops at visibility and bin counting, before downstream rendering.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
