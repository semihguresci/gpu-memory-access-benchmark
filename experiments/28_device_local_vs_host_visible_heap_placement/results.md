# Experiment 28 Results: Device-Local vs Host-Visible Heap Placement

## Run status and provenance

- Current export: **50/50 correctness checks passed**, 10 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `62d00c37906ac968a34bbbcc4a4f75ce75da40dd70a2f2be81b63dc2b4513fba`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "28_device_local_vs_host_visible_heap_placement", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\28_device_local_vs_host_visible_heap_placement\\results\\tables\\.collection-yrl8zdcs\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:56:07.546511Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `10` |
| row_count | `50` |
| scratch_bytes_by_experiment | `{"28_device_local_vs_host_visible_heap_placement": 33554432}` |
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
| active_buffer_count | 2, 4 |
| active_payload_bytes | 11184128, 22368256 |
| allocated_memory_bytes | 33552384 |
| buffer_span_bytes | 5592064 |
| device_destination_heap_index | 0 |
| device_destination_memory_property_flags | 1 |
| device_destination_memory_type_index | 1 |
| device_source_heap_index | 0 |
| device_source_memory_property_flags | 1 |
| device_source_memory_type_index | 1 |
| gbps_basis | useful_kernel_payload_over_gpu_path_time |
| gpu_time_scope | dispatch_chain_timestamps, dispatch_timestamps, sum_of_upload_dispatch_chain_readback_timestamps, sum_of_upload_kernel_readback_timestamps |
| host_destination_heap_index | 1 |
| host_destination_memory_property_flags | 6 |
| host_destination_memory_type_index | 3 |
| host_source_heap_index | 1 |
| host_source_memory_property_flags | 6 |
| host_source_memory_type_index | 3 |
| input_epoch | 10, 11, 12, 13, 16, 17, 18, 19, 2, 20, 23, 24, 25, 26, 27, 3, 30, 31, 32, 33, 34, 4, 5, 6, 9 |
| inter_dispatch_dependencies | 1, 15, 3, 63 |
| live_buffer_count | 6 |
| live_payload_bytes | 33552384 |
| oracle | per_iteration_input_epoch |
| payload_bytes_per_element | 8 |
| physical_residency_measured | false |
| placement | device_local_staged, host_visible_direct |
| repeat_contract | identical_chain_with_inter_dispatch_write_barriers |
| scratch_budget_scope | buffer_payload_excludes_allocation_padding |
| scratch_size_bytes | 33554432 |
| staging_destination_heap_index | 1 |
| staging_destination_memory_property_flags | 6 |
| staging_destination_memory_type_index | 3 |
| staging_source_heap_index | 1 |
| staging_source_memory_property_flags | 6 |
| staging_source_memory_type_index | 3 |

## Key measurements

All cases share the reported **problem_size=1398016**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median useful GB/s |
|---|---:|---:|---:|---:|---:|---:|
| device_local_staged | 1 | 1398016 | 5 | 0.884704 | 1580207617.463 | 12.641661 |
| device_local_staged_reuse_k16 | 16 | 1398016 | 5 | 1.321792 | 16922674671.960 | 135.381397 |
| device_local_staged_reuse_k2 | 2 | 1398016 | 5 | 0.918304 | 3044778199.812 | 24.358226 |
| device_local_staged_reuse_k4 | 4 | 1398016 | 5 | 0.976096 | 5729010261.286 | 45.832082 |
| device_local_staged_reuse_k64 | 64 | 1398016 | 5 | 2.708192 | 33037917547.943 | 264.303340 |
| host_visible_direct | 1 | 1398016 | 5 | 0.508032 | 2751826656.589 | 22.014613 |
| host_visible_direct_reuse_k16 | 16 | 1398016 | 5 | 8.041312 | 2781667469.189 | 22.253340 |
| host_visible_direct_reuse_k2 | 2 | 1398016 | 5 | 1.010912 | 2765851033.522 | 22.126808 |
| host_visible_direct_reuse_k4 | 4 | 1398016 | 5 | 2.014784 | 2775515390.235 | 22.204123 |
| host_visible_direct_reuse_k64 | 64 | 1398016 | 5 | 33.032672 | 2708622057.580 | 21.668976 |

- At K=1 the staged/direct median GPU time ratio was 1.741.
- At K=2 the staged/direct median GPU time ratio was 0.908.
- At K=4 the staged/direct median GPU time ratio was 0.484.
- At K=16 the staged/direct median GPU time ratio was 0.164.
- At K=64 the staged/direct median GPU time ratio was 0.082.

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185607Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185607Z_benchmark_integrity.json).
- [heap_placement_gpu_path_gbps.png](./results/charts/heap_placement_gpu_path_gbps.png)
- [heap_placement_gpu_path_ms.png](./results/charts/heap_placement_gpu_path_ms.png)
- [heap_placement_harness_wall_clock_ms.png](./results/charts/heap_placement_harness_wall_clock_ms.png)
- [heap_placement_matched_kernel_count_ratio.png](./results/charts/heap_placement_matched_kernel_count_ratio.png)
- [heap_placement_reuse_amortization.png](./results/charts/heap_placement_reuse_amortization.png)
- [device_local_vs_host_visible_heap_placement_relative.csv](./results/tables/device_local_vs_host_visible_heap_placement_relative.csv)
- [device_local_vs_host_visible_heap_placement_stability.csv](./results/tables/device_local_vs_host_visible_heap_placement_stability.csv)
- [device_local_vs_host_visible_heap_placement_summary.csv](./results/tables/device_local_vs_host_visible_heap_placement_summary.csv)
- [device_local_vs_host_visible_reuse_amortization.csv](./results/tables/device_local_vs_host_visible_reuse_amortization.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Matched inputs change each iteration, catching stale output across chains. Within one chain the writes repeat, so the final value cannot prove every dispatch ran. GPU time sums upload, dispatch and readback where applicable. Host preparation may perturb caches. Six buffers remain live and two or four are active.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
