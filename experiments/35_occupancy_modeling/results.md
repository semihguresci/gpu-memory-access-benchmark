# Experiment 35 Results: Occupancy Modeling

## Run status and provenance

- Current export: **60/60 correctness checks passed**, 6 variants, 2 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `f60b6432c64772f2f52402e0c509457259f9e0a43e57cc3605cda4df34f8dc82`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "35_occupancy_modeling", "--iterations", "5", "--warmup", "2", "--size", "64M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\35_occupancy_modeling\\results\\tables\\.collection-3jodp9bh\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:56:23.285794Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `12` |
| row_count | `60` |
| scratch_bytes_by_experiment | `{"35_occupancy_modeling": 67108864}` |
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
| gbps_basis | kernel_input_and_output_payload |
| gpu_time_scope | kernel_work_and_host_visibility_dependency, kernel_work_and_transfer_visibility_dependency |
| input_heap_index | 0, 1 |
| input_memory_property_flags | 1, 6 |
| input_memory_type_index | 1, 3 |
| live_buffer_count | 4 |
| live_payload_bytes | 41943040 |
| oracle | reference_complement_before_every_dispatch |
| output_heap_index | 0, 1 |
| output_memory_property_flags | 1, 6 |
| output_memory_type_index | 1, 3 |
| placement | device_local_staged, host_visible_direct |
| scratch_size_bytes | 67108864 |
| smem_bytes_per_workgroup | 1024, 32768, 8192 |
| staging_input_heap_index | 1 |
| staging_input_memory_property_flags | 6 |
| staging_input_memory_type_index | 3 |
| staging_output_heap_index | 1 |
| staging_output_memory_property_flags | 6 |
| staging_output_memory_type_index | 3 |
| transfer_copies_in_gpu_timing | false |

## Key measurements

All cases share the reported **problem_size=2621440**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| high_smem | 1 | 2621440 | 5 | 0.934624 | 2804807066.799 | 22.438457 |
| high_smem_staged | 1 | 2621440 | 5 | 0.091968 | 28503827418.232 | 228.030619 |
| low_smem | 1 | 2621440 | 5 | 0.940768 | 2786489336.372 | 22.291915 |
| low_smem_staged | 1 | 2621440 | 5 | 0.055168 | 47517401392.111 | 380.139211 |
| medium_smem | 1 | 2621440 | 5 | 0.940864 | 2786205020.067 | 22.289640 |
| medium_smem_staged | 1 | 2621440 | 5 | 0.055328 | 47379988432.620 | 379.039907 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185623Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185623Z_benchmark_integrity.json).
- [occupancy_modeling_gbps.png](./results/charts/occupancy_modeling_gbps.png)
- [occupancy_modeling_gpu_ms.png](./results/charts/occupancy_modeling_gpu_ms.png)
- [occupancy_modeling_slowdown.png](./results/charts/occupancy_modeling_slowdown.png)
- [occupancy_modeling_stability.png](./results/charts/occupancy_modeling_stability.png)
- [occupancy_modeling_relative.csv](./results/tables/occupancy_modeling_relative.csv)
- [occupancy_modeling_stability.csv](./results/tables/occupancy_modeling_stability.csv)
- [occupancy_modeling_summary.csv](./results/tables/occupancy_modeling_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Compare each shared-memory setting with the low setting at the same placement. Staging transfers are outside GPU time. Heap and type indices describe allocations. Occupancy, spills and physical residency were not measured.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
