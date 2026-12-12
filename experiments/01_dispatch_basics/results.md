# Experiment 01 Results: Dispatch Basics

## Run status and provenance

- Current export: **1040/1040 correctness checks passed**, 2 variants, 13 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `fb7018bed953e07b9b4ec1ccb82ec9e457cd11dc8e3331a747987baf0093627a`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "01_dispatch_basics", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\01_dispatch_basics\\results\\tables\\.collection-71lu214x\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T19:01:36.504924Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `208` |
| row_count | `1040` |
| scratch_bytes_by_experiment | `{"01_dispatch_basics": 33554432}` |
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
| gpu_time_scope | matched_dispatches_and_dependencies |
| inter_dispatch_dependencies | 0, 1023, 127, 15, 255, 3, 511, 63 |
| readback_scope | copy_and_host_visibility |

## Key measurements

All cases share the reported **problem_size=2796202**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| contiguous_write | 1 | 2796202 | 5 | 0.028672 | 97523786272.321 | 390.095145 |
| contiguous_write | 4 | 2796202 | 5 | 0.185056 | 60440126232.059 | 241.760505 |
| contiguous_write | 16 | 2796202 | 5 | 0.735264 | 60847847847.848 | 243.391391 |
| contiguous_write | 64 | 2796202 | 5 | 2.933376 | 61007156259.545 | 244.028625 |
| contiguous_write | 128 | 2796202 | 5 | 5.866240 | 61012480907.702 | 244.049924 |
| contiguous_write | 256 | 2796202 | 5 | 11.735264 | 60998006691.626 | 243.992027 |
| contiguous_write | 512 | 2796202 | 5 | 22.170784 | 64573964727.634 | 258.295859 |
| contiguous_write | 1024 | 2796202 | 5 | 36.033280 | 79462953358.673 | 317.851813 |
| noop | 1 | 2796202 | 5 | 0.047072 | 0.000 | 0.000000 |
| noop | 4 | 2796202 | 5 | 0.181696 | 0.000 | 0.000000 |
| noop | 16 | 2796202 | 5 | 0.719808 | 0.000 | 0.000000 |
| noop | 64 | 2796202 | 5 | 2.872928 | 0.000 | 0.000000 |
| noop | 128 | 2796202 | 5 | 5.746080 | 0.000 | 0.000000 |
| noop | 256 | 2796202 | 5 | 11.484224 | 0.000 | 0.000000 |
| noop | 512 | 2796202 | 5 | 22.830304 | 0.000 | 0.000000 |
| noop | 1024 | 2796202 | 5 | 26.775040 | 0.000 | 0.000000 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_190136Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_190136Z_benchmark_integrity.json).
- [benchmark_summary.png](./results/charts/benchmark_summary.png)
- [dispatch_basics_cross_device_comparison.png](./results/charts/dispatch_basics_cross_device_comparison.png)
- [dispatch_basics_nvidia_geforce_rtx_2080_super_2559967232_1_4_341_time_throughput.png](./results/charts/dispatch_basics_nvidia_geforce_rtx_2080_super_2559967232_1_4_341_time_throughput.png)
- [dispatch_basics_operation_ratio_by_device.png](./results/charts/dispatch_basics_operation_ratio_by_device.png)
- [dispatch_basics_peak_throughput.png](./results/charts/dispatch_basics_peak_throughput.png)
- [dispatch_basics_ratio_summary.png](./results/charts/dispatch_basics_ratio_summary.png)
- [dispatch_basics_representative_points.png](./results/charts/dispatch_basics_representative_points.png)
- [dispatch_basics_status_overview.png](./results/charts/dispatch_basics_status_overview.png)
- [dispatch_basics_test_setup.png](./results/charts/dispatch_basics_test_setup.png)
- [dispatch_basics_time_throughput.png](./results/charts/dispatch_basics_time_throughput.png)
- [dispatch_basics_best_dispatch.csv](./results/tables/dispatch_basics_best_dispatch.csv)
- [dispatch_basics_best_dispatch_by_device.csv](./results/tables/dispatch_basics_best_dispatch_by_device.csv)
- [dispatch_basics_device_chart_index.csv](./results/tables/dispatch_basics_device_chart_index.csv)
- [dispatch_basics_device_summary.csv](./results/tables/dispatch_basics_device_summary.csv)
- [dispatch_basics_gpu_ms_pivot.csv](./results/tables/dispatch_basics_gpu_ms_pivot.csv)
- [dispatch_basics_multi_run_summary.csv](./results/tables/dispatch_basics_multi_run_summary.csv)
- [dispatch_basics_operation_ratio_by_device.csv](./results/tables/dispatch_basics_operation_ratio_by_device.csv)
- [dispatch_basics_peak_throughput.csv](./results/tables/dispatch_basics_peak_throughput.csv)
- [dispatch_basics_ratio_summary.csv](./results/tables/dispatch_basics_ratio_summary.csv)
- [dispatch_basics_representative_points.csv](./results/tables/dispatch_basics_representative_points.csv)
- [dispatch_basics_runs_index.csv](./results/tables/dispatch_basics_runs_index.csv)
- [dispatch_basics_status_overview.csv](./results/tables/dispatch_basics_status_overview.csv)
- [dispatch_basics_summary.csv](./results/tables/dispatch_basics_summary.csv)
- [dispatch_basics_test_setup.csv](./results/tables/dispatch_basics_test_setup.csv)
- [dispatch_basics_throughput_pivot.csv](./results/tables/dispatch_basics_throughput_pivot.csv)
- Omitted 1 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Both kernels bind the same resources and issue the same dependencies. The write kernel also creates real memory hazards, so the difference includes their cost.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
