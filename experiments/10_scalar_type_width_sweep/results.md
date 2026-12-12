# Experiment 10 Results: Scalar Type Width Sweep

## Run status and provenance

- Current export: **50/50 correctness checks passed**, 5 variants, 2 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `1ec9ef5f2de57714b75a82c6a42570fee491bd2bacf36e5a7e808c0438c3922a`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "10_scalar_type_width_sweep", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\10_scalar_type_width_sweep\\results\\tables\\.collection-h82j47oh\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:55:00.918091Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `10` |
| row_count | `50` |
| scratch_bytes_by_experiment | `{"10_scalar_type_width_sweep": 33554432}` |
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
| gpu_time_scope | dispatch_and_host_visibility |

## Key measurements

All cases share the reported **problem_size=2581110**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| fp16_storage | 1 | 2581110 | 5 | 0.470720 | 5483323419.443 | 21.933294 |
| fp32 | 1 | 2581110 | 5 | 0.926016 | 2787327648.766 | 22.298621 |
| u16 | 1 | 2581110 | 5 | 0.471456 | 5474763286.500 | 21.899053 |
| u32 | 1 | 2581110 | 5 | 0.926272 | 2786557296.345 | 22.292458 |
| u8 | 1 | 2581110 | 5 | 0.243136 | 10615910436.957 | 21.231821 |

- fp16_storage had maximum absolute error 0.000728 and median RMS error 0.000236 versus FP32.
- fp32 had maximum absolute error 0.000000 and median RMS error 0.000000 versus FP32.
- u16 had maximum absolute error 0.000015 and median RMS error 0.000006 versus FP32.
- u32 had maximum absolute error 0.000000 and median RMS error 0.000000 versus FP32.
- u8 had maximum absolute error 0.003879 and median RMS error 0.001587 versus FP32.

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185500Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185500Z_benchmark_integrity.json).
- [scalar_type_width_sweep_error_metrics.png](./results/charts/scalar_type_width_sweep_error_metrics.png)
- [scalar_type_width_sweep_error_vs_fp32.png](./results/charts/scalar_type_width_sweep_error_vs_fp32.png)
- [scalar_type_width_sweep_gpu_ms_per_million_elements.png](./results/charts/scalar_type_width_sweep_gpu_ms_per_million_elements.png)
- [scalar_type_width_sweep_median_gbps.png](./results/charts/scalar_type_width_sweep_median_gbps.png)
- [scalar_type_width_sweep_median_gpu_ms.png](./results/charts/scalar_type_width_sweep_median_gpu_ms.png)
- [scalar_type_width_sweep_p95_to_median_ratio.png](./results/charts/scalar_type_width_sweep_p95_to_median_ratio.png)
- [scalar_type_width_sweep_speedup_vs_fp32.png](./results/charts/scalar_type_width_sweep_speedup_vs_fp32.png)
- [scalar_type_width_sweep_largest_size_comparison.csv](./results/tables/scalar_type_width_sweep_largest_size_comparison.csv)
- [scalar_type_width_sweep_scaling_by_size.csv](./results/tables/scalar_type_width_sweep_scaling_by_size.csv)
- [scalar_type_width_sweep_speedup_crossover.csv](./results/tables/scalar_type_width_sweep_speedup_crossover.csv)
- [scalar_type_width_sweep_speedup_vs_fp32_by_size.csv](./results/tables/scalar_type_width_sweep_speedup_vs_fp32_by_size.csv)
- [scalar_type_width_sweep_stability_overview.csv](./results/tables/scalar_type_width_sweep_stability_overview.csv)
- [scalar_type_width_sweep_status_overview.csv](./results/tables/scalar_type_width_sweep_status_overview.csv)
- [scalar_type_width_sweep_summary.csv](./results/tables/scalar_type_width_sweep_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Binary16 encoding rounds ties to even. The format-specific oracle checks implementation correctness. The common FP32 reference quantifies representation error. Arithmetic remains FP32.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
