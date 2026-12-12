# Experiment 08 Results: std430 vs std140 vs Packed

## Run status and provenance

- Current export: **75/75 correctness checks passed**, 3 variants, 5 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `ff0cc5cfe25bcc71495271e911943af8482ca66ec9fcfb1cf99ce6c3e4e01bef`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "08_std430_std140_packed", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\08_std430_std140_packed\\results\\tables\\.collection-iig_rl_f\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:55:12.104989Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `15` |
| row_count | `75` |
| scratch_bytes_by_experiment | `{"08_std430_std140_packed": 33554432}` |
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
| gbps_basis | useful_payload |
| gpu_time_scope | dispatch_and_host_visibility |

## Key measurements

All cases share the reported **problem_size=131072**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median useful GB/s |
|---|---:|---:|---:|---:|---:|---:|
| packed | 1 | 131072 | 5 | 7.375584 | 17771067.349 | 2.274697 |
| std140 | 1 | 131072 | 5 | 6.842336 | 19156030.923 | 2.451972 |
| std430 | 1 | 131072 | 5 | 5.719968 | 22914813.509 | 2.933096 |

- packed uses 64 of 64 record bytes (100.00%).
- std140 uses 64 of 112 record bytes (57.14%).
- std430 uses 64 of 80 record bytes (80.00%).

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185512Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185512Z_benchmark_integrity.json).
- [benchmark_summary.png](./results/charts/benchmark_summary.png)
- [std430_std140_packed_gbps_vs_size.png](./results/charts/std430_std140_packed_gbps_vs_size.png)
- [std430_std140_packed_gpu_ms_vs_size.png](./results/charts/std430_std140_packed_gpu_ms_vs_size.png)
- [std430_std140_packed_layout_footprint.png](./results/charts/std430_std140_packed_layout_footprint.png)
- [std430_std140_packed_layout_overview.csv](./results/tables/std430_std140_packed_layout_overview.csv)
- [std430_std140_packed_multi_run_summary.csv](./results/tables/std430_std140_packed_multi_run_summary.csv)
- [std430_std140_packed_relative_to_std430.csv](./results/tables/std430_std140_packed_relative_to_std430.csv)
- [std430_std140_packed_runs_index.csv](./results/tables/std430_std140_packed_runs_index.csv)
- [std430_std140_packed_status_overview.csv](./results/tables/std430_std140_packed_status_overview.csv)
- [std430_std140_packed_summary.csv](./results/tables/std430_std140_packed_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- GB/s counts useful payload. The fractions below describe record layout only. They cannot establish achieved memory bandwidth or transaction efficiency.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
