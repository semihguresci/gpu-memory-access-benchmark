# Experiment 33 Results: 2D Locality and Transpose Study

## Run status and provenance

- Current export: **80/80 correctness checks passed**, 4 variants, 1 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `0521bc8ed6115f12173fe246ef2acd442e99da2dd5913f385e0b275c86b6c908`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "33_two_dimensional_locality_transpose_study", "--iterations", "20", "--warmup", "3", "--size", "128M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\33_two_dimensional_locality_transpose_study\\results\\tables\\.collection-5smcuxv0\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-18T17:10:18.603789Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "c4daf6ef5dfa27912c1cf801c2f482a0f81e5925de6c800beb2ee4c6cbaaeec0", "git_revision": "f67a3f397a03eead062d2748bfc684ecca78b74e", "shader_bundle_file_count": 123, "shader_bundle_sha256": "e16262285c020aa35e46fe48ce0ab6ddf6f7f2f34e178864f92eb18849974b8d", "source_tree_sha256": "ae1c5cbe1eccbb0d5019afb1e7fea9b6cccbe3d0421ce29f82f59e784c82f45f", "working_tree_dirty": true}` |
| result_count | `4` |
| row_count | `80` |
| scratch_bytes_by_experiment | `{"33_two_dimensional_locality_transpose_study": 134217728}` |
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
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| payload_bytes_per_element | 8 |
| scratch_size_bytes | 134217728 |

## Key measurements

All cases share the reported **problem_size=16777216**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| naive_transpose | 1 | 16777216 | 20 | 13.517376 | 1241159249.712 | 9.929274 |
| row_major_copy | 1 | 16777216 | 20 | 7.341184 | 2285355631.903 | 18.282845 |
| tiled_transpose | 1 | 16777216 | 20 | 7.348112 | 2283200911.730 | 18.265607 |
| tiled_transpose_padded | 1 | 16777216 | 20 | 7.348224 | 2283166109.643 | 18.265329 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261218_171018Z_larger.json](./runs/nvidia_geforce_rtx_2080_super/20261218_171018Z_larger.json).
- [transpose_gpu_ms.png](./results/charts/transpose_gpu_ms.png)
- [transpose_speedup_vs_naive.png](./results/charts/transpose_speedup_vs_naive.png)
- [transpose_stability.png](./results/charts/transpose_stability.png)
- [two_dimensional_locality_transpose_study_relative.csv](./results/tables/two_dimensional_locality_transpose_study_relative.csv)
- [two_dimensional_locality_transpose_study_stability.csv](./results/tables/two_dimensional_locality_transpose_study_stability.csv)
- [two_dimensional_locality_transpose_study_summary.csv](./results/tables/two_dimensional_locality_transpose_study_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Transpose results cover the configured tile and shape; image paths, pitches, and arbitrary tails need separate experiments.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
