# Experiment 26 Results: Warp-Level Coalescing Alignment

## Run status and provenance

- Current export: **30/30 correctness checks passed**, 6 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `0343e4968664b12f07bd1d218becdaea2795013edd19d6a13a97db3a79e695d2`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "26_warp_level_coalescing_alignment", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\26_warp_level_coalescing_alignment\\results\\tables\\.collection-57e0xnog\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:58:13.996972Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `6` |
| row_count | `30` |
| scratch_bytes_by_experiment | `{"26_warp_level_coalescing_alignment": 33554432}` |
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
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| output_span_bytes | 16776192 |
| physical_input_span_bytes | 16776256 |
| validation_mode | transform_value_u32 |

## Key measurements

All cases share the reported **problem_size=4194048**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| offset_0b | 1 | 4194048 | 5 | 1.499296 | 2797344887.200 | 22.378759 |
| offset_16b | 1 | 4194048 | 5 | 1.504960 | 2786816925.367 | 22.294535 |
| offset_32b | 1 | 4194048 | 5 | 1.503296 | 2789901656.094 | 22.319213 |
| offset_4b | 1 | 4194048 | 5 | 1.504192 | 2788239799.175 | 22.305918 |
| offset_64b | 1 | 4194048 | 5 | 1.503040 | 2790376836.278 | 22.323015 |
| offset_8b | 1 | 4194048 | 5 | 1.503424 | 2789664126.687 | 22.317313 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185813Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185813Z_benchmark_integrity.json).
- [warp_level_coalescing_alignment_median_gbps.png](./results/charts/warp_level_coalescing_alignment_median_gbps.png)
- [warp_level_coalescing_alignment_median_gpu_ms.png](./results/charts/warp_level_coalescing_alignment_median_gpu_ms.png)
- [warp_level_coalescing_alignment_slowdown_vs_aligned.png](./results/charts/warp_level_coalescing_alignment_slowdown_vs_aligned.png)
- [warp_level_coalescing_alignment_stability_ratio.png](./results/charts/warp_level_coalescing_alignment_stability_ratio.png)
- [warp_level_coalescing_alignment_footprint.csv](./results/tables/warp_level_coalescing_alignment_footprint.csv)
- [warp_level_coalescing_alignment_relative.csv](./results/tables/warp_level_coalescing_alignment_relative.csv)
- [warp_level_coalescing_alignment_stability.csv](./results/tables/warp_level_coalescing_alignment_stability.csv)
- [warp_level_coalescing_alignment_summary.csv](./results/tables/warp_level_coalescing_alignment_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Signed bandwidth change is 100 Ãƒâ€” (offset rate / aligned rate Ã¢Ë†â€™ 1). The sign indicates the direction of change. No transaction counters were collected.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
