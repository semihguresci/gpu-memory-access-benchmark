# Experiment 40 Results: Persistent Threads and Work Queues

## Run status and provenance

- Current export: **60/60 correctness checks passed**, 4 variants, 3 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `638ada13f4420594b4c579a5362919fd51b2545dd750540c525a0f7808d7240a`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "40_persistent_threads_work_queues", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\40_persistent_threads_work_queues\\results\\tables\\.collection-i7qzyr9f\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:56:43.069395Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `12` |
| row_count | `60` |
| scratch_bytes_by_experiment | `{"40_persistent_threads_work_queues": 33554432}` |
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
| gbps_mode | estimated_global_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| logical_payload_bytes | 2097152, 22368256, 8388608 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |

## Key measurements

All cases share the reported **problem_size=2796032**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| persistent_queue_skewed_tail | 1 | 2796032 | 5 | 1.126048 | 2483048679.985 | 19.942894 |
| persistent_queue_uniform_cost | 1 | 2796032 | 5 | 1.236864 | 2260581599.917 | 18.156124 |
| static_partitioned_skewed_tail | 1 | 2796032 | 5 | 1.003232 | 2787024337.342 | 22.296195 |
| static_partitioned_uniform_cost | 1 | 2796032 | 5 | 1.000928 | 2793439687.970 | 22.347518 |

- skewed_tail matched on `input_digest=17376910997766860345, total_task_iterations=146908415`.
- uniform_cost matched on `input_digest=16150768206701514254, total_task_iterations=356494295`.

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185643Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185643Z_benchmark_integrity.json).
- [persistent_threads_work_queues_ms.png](./results/charts/persistent_threads_work_queues_ms.png)
- [persistent_threads_work_queues_relative.png](./results/charts/persistent_threads_work_queues_relative.png)
- [persistent_threads_work_queues_stability.png](./results/charts/persistent_threads_work_queues_stability.png)
- [persistent_threads_work_queues_throughput.png](./results/charts/persistent_threads_work_queues_throughput.png)
- [persistent_threads_work_queues_relative.csv](./results/tables/persistent_threads_work_queues_relative.csv)
- [persistent_threads_work_queues_stability.csv](./results/tables/persistent_threads_work_queues_stability.csv)
- [persistent_threads_work_queues_summary.csv](./results/tables/persistent_threads_work_queues_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Both schedulers use the same ordered task costs. Persistent workers claim workgroup-sized chunks and synchronize before reusing a claim. Estimated request bytes count eight per global atomic.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
