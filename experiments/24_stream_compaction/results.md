# Experiment 24 Results: Stream Compaction

## Run status and provenance

- Current export: **50/50 correctness checks passed**, 10 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `56c2335c74aee97cb2ba29d5ae15b6e3d342968ab4023f6d42222f731552240c`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "24_stream_compaction", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\24_stream_compaction\\results\\tables\\.collection-l45ib9nu\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:57:41.423091Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `10` |
| row_count | `50` |
| scratch_bytes_by_experiment | `{"24_stream_compaction": 33554432}` |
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
| block_counts_span_bytes | 12288 |
| block_prefix_span_bytes | 12288 |
| counter_span_bytes | 4 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| input_span_bytes | 3145728 |
| local_prefix_span_bytes | 3145728 |
| output_span_bytes | 3145728 |
| pattern_seed | 604768804 |
| scratch_size_bytes | 33554432 |
| throughput_basis | input_elements_per_second |
| traffic_model | survivor_only_input_loads_includes_auxiliary_buffers |
| validation_mode | exact_stable_compaction, exact_unordered_compaction |

## Key measurements

All cases share the reported **problem_size=786432**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| global_atomic_append_ratio_25 | 1 | 786432 | 5 | 1.163616 | 675851827.407 | 2.704246 |
| global_atomic_append_ratio_5 | 1 | 786432 | 5 | 1.083136 | 726069487.119 | 0.580640 |
| global_atomic_append_ratio_50 | 1 | 786432 | 5 | 1.185600 | 663319838.057 | 5.301768 |
| global_atomic_append_ratio_75 | 1 | 786432 | 5 | 1.190272 | 660716206.044 | 7.920354 |
| global_atomic_append_ratio_95 | 1 | 786432 | 5 | 1.202336 | 654086711.202 | 9.938892 |
| three_stage_ratio_25 | 3 | 786432 | 5 | 0.675232 | 1164684138.193 | 9.391717 |
| three_stage_ratio_5 | 3 | 786432 | 5 | 0.442848 | 1775850856.276 | 8.634556 |
| three_stage_ratio_50 | 3 | 786432 | 5 | 0.706368 | 1113346017.940 | 13.421701 |
| three_stage_ratio_75 | 3 | 786432 | 5 | 0.713408 | 1102359379.205 | 17.692905 |
| three_stage_ratio_95 | 3 | 786432 | 5 | 0.720288 | 1091829934.693 | 21.025995 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185741Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185741Z_benchmark_integrity.json).
- [stream_compaction_effective_gbps.png](./results/charts/stream_compaction_effective_gbps.png)
- [stream_compaction_median_gpu_ms.png](./results/charts/stream_compaction_median_gpu_ms.png)
- [stream_compaction_speedup_vs_atomic.png](./results/charts/stream_compaction_speedup_vs_atomic.png)
- [stream_compaction_stability_ratio.png](./results/charts/stream_compaction_stability_ratio.png)
- [stream_compaction_relative.csv](./results/tables/stream_compaction_relative.csv)
- [stream_compaction_stability.csv](./results/tables/stream_compaction_stability.csv)
- [stream_compaction_summary.csv](./results/tables/stream_compaction_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Atomic append is unordered. The staged path preserves input order. For N inputs, V survivors and B blocks, estimated requests are 16V and 4(N+4V+4B+1) bytes respectively, with eight bytes per global atomic.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
