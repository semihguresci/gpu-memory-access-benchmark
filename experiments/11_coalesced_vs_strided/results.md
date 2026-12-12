# Experiment 11 Results: Coalesced vs Strided Access

## Run status and provenance

- Current export: **35/35 correctness checks passed**, 7 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `f2a7c5611c1e511f70aa97dbfc887d67e9cbb791bb59e5f40dc9bd3ed6f6cc60`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "11_coalesced_vs_strided", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\11_coalesced_vs_strided\\results\\tables\\.collection-wey1vr6f\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:55:06.651050Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `7` |
| row_count | `35` |
| scratch_bytes_by_experiment | `{"11_coalesced_vs_strided": 33554432}` |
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
| destination_span_bytes | 262144 |
| destination_stride | 1 |
| gbps_basis | useful_payload |
| gpu_time_scope | dispatch_and_host_visibility |
| per_buffer_budget_bytes | 16777216 |
| scratch_size_bytes | 33554432 |
| source_span_bytes | 1048576, 16777216, 2097152, 262144, 4194304, 524288, 8388608 |
| stride | 1, 16, 2, 32, 4, 64, 8 |
| validation_mode | exact_uint32 |

## Key measurements

All cases share the reported **problem_size=65536**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median useful GB/s |
|---|---:|---:|---:|---:|---:|---:|
| stride_1 | 1 | 65536 | 5 | 0.037376 | 1753424657.534 | 14.027397 |
| stride_16 | 1 | 65536 | 5 | 0.257152 | 254853160.777 | 2.038825 |
| stride_2 | 1 | 65536 | 5 | 0.054528 | 1201877934.272 | 9.615023 |
| stride_32 | 1 | 65536 | 5 | 0.337408 | 194233687.405 | 1.553869 |
| stride_4 | 1 | 65536 | 5 | 0.093344 | 702091189.578 | 5.616730 |
| stride_64 | 1 | 65536 | 5 | 0.339648 | 192952703.976 | 1.543622 |
| stride_8 | 1 | 65536 | 5 | 0.171168 | 382875303.795 | 3.063002 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185506Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185506Z_benchmark_integrity.json).
- [coalesced_vs_strided_median_gbps.png](./results/charts/coalesced_vs_strided_median_gbps.png)
- [coalesced_vs_strided_median_gpu_ms.png](./results/charts/coalesced_vs_strided_median_gpu_ms.png)
- [coalesced_vs_strided_slowdown_vs_stride_1.png](./results/charts/coalesced_vs_strided_slowdown_vs_stride_1.png)
- [coalesced_vs_strided_stability_ratio.png](./results/charts/coalesced_vs_strided_stability_ratio.png)
- [coalesced_vs_strided_footprint.csv](./results/tables/coalesced_vs_strided_footprint.csv)
- [coalesced_vs_strided_relative.csv](./results/tables/coalesced_vs_strided_relative.csv)
- [coalesced_vs_strided_stability.csv](./results/tables/coalesced_vs_strided_stability.csv)
- [coalesced_vs_strided_summary.csv](./results/tables/coalesced_vs_strided_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Only source stride changes. Output stays contiguous and useful bytes stay fixed. A larger source span can change cache behavior as well as coalescing.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
