# Experiment 22 Results: Prefix Sum Scan

## Run status and provenance

- Current export: **80/80 correctness checks passed**, 4 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `9ada6e39a8afc152c35a0027ac0172590ac5345821d6294a3b63af2e42a126f1`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "22_prefix_sum_scan", "--iterations", "20", "--warmup", "3", "--size", "64M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\22_prefix_sum_scan\\results\\tables\\.collection-sggnff14\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-18T17:13:27.974854Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "c4daf6ef5dfa27912c1cf801c2f482a0f81e5925de6c800beb2ee4c6cbaaeec0", "git_revision": "f67a3f397a03eead062d2748bfc684ecca78b74e", "shader_bundle_file_count": 123, "shader_bundle_sha256": "e16262285c020aa35e46fe48ce0ab6ddf6f7f2f34e178864f92eb18849974b8d", "source_tree_sha256": "ae1c5cbe1eccbb0d5019afb1e7fea9b6cccbe3d0421ce29f82f59e784c82f45f", "working_tree_dirty": true}` |
| result_count | `4` |
| row_count | `80` |
| scratch_bytes_by_experiment | `{"22_prefix_sum_scan": 67108864}` |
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
| estimated_traffic_formula | 16N_plus_1036B_minus_1020 |
| gbps_basis | estimated_source_level_storage_buffer_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| live_payload_bytes | 67107844 |
| scratch_size_bytes | 67108864 |
| traffic_model | source_storage_buffer_operations_not_physical_dram |
| validation_mode | exact_uint32_wrapping |

## Key measurements

All cases share the reported **problem_size=8355840**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| items_per_thread_1 | 3 | 8355840 | 20 | 6.158400 | 1356819954.150 | 27.199834 |
| items_per_thread_2 | 3 | 8355840 | 20 | 6.048800 | 1381404577.081 | 24.897490 |
| items_per_thread_4 | 3 | 8355840 | 20 | 6.008832 | 1390593051.807 | 23.656208 |
| items_per_thread_8 | 3 | 8355840 | 20 | 6.026096 | 1386609215.797 | 22.887007 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261218_171327Z_larger.json](./runs/nvidia_geforce_rtx_2080_super/20261218_171327Z_larger.json).
- [prefix_sum_scan_effective_gbps.png](./results/charts/prefix_sum_scan_effective_gbps.png)
- [prefix_sum_scan_median_gpu_ms.png](./results/charts/prefix_sum_scan_median_gpu_ms.png)
- [prefix_sum_scan_speedup_vs_baseline.png](./results/charts/prefix_sum_scan_speedup_vs_baseline.png)
- [prefix_sum_scan_stability_ratio.png](./results/charts/prefix_sum_scan_stability_ratio.png)
- [prefix_sum_scan_relative.csv](./results/tables/prefix_sum_scan_relative.csv)
- [prefix_sum_scan_stability.csv](./results/tables/prefix_sum_scan_stability.csv)
- [prefix_sum_scan_summary.csv](./results/tables/prefix_sum_scan_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Throughput counts one logical input stream across three dispatches. GB/s estimates source-level storage-buffer requests, including per-invocation carry loads: 16N+1036B-1020 bytes for N inputs and B blocks. Cache, broadcast, coalescing, and shared-memory operations are not measured DRAM traffic; the hierarchy remains bounded by the block-prefix implementation.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
