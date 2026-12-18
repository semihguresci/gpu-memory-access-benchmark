# Experiment 34 Results: Radix Sort on GPU

## Run status and provenance

- Current export: **240/240 correctness checks passed**, 2 variants, 6 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `6942ae32e20697ae46fcd9f51044d2480fe1c8c893e26988b9eb651ee70ce1a2`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "34_radix_sort_gpu", "--iterations", "20", "--warmup", "3", "--size", "256M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\34_radix_sort_gpu\\results\\tables\\.collection-u87as8lb\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-18T17:19:03.875360Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "c4daf6ef5dfa27912c1cf801c2f482a0f81e5925de6c800beb2ee4c6cbaaeec0", "git_revision": "f67a3f397a03eead062d2748bfc684ecca78b74e", "shader_bundle_file_count": 123, "shader_bundle_sha256": "e16262285c020aa35e46fe48ce0ab6ddf6f7f2f34e178864f92eb18849974b8d", "source_tree_sha256": "ae1c5cbe1eccbb0d5019afb1e7fea9b6cccbe3d0421ce29f82f59e784c82f45f", "working_tree_dirty": true}` |
| result_count | `12` |
| row_count | `240` |
| scratch_bytes_by_experiment | `{"34_radix_sort_gpu": 268435456}` |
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
| gbps_mode | estimated_global_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |

## Key measurements

All cases share the reported **problem_size=8388608**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 4bit_8pass | 24 | 8388608 | 20 | 161.334752 | 51995047.055 | 8.631181 |
| 8bit_4pass | 12 | 8388608 | 20 | 460.662432 | 18209884.991 | 2.330874 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261218_171903Z_larger.json](./runs/nvidia_geforce_rtx_2080_super/20261218_171903Z_larger.json).
- [radix_sort_gpu_ms.png](./results/charts/radix_sort_gpu_ms.png)
- [radix_sort_stability.png](./results/charts/radix_sort_stability.png)
- [radix_sort_throughput.png](./results/charts/radix_sort_throughput.png)
- [radix_sort_gpu_relative.csv](./results/tables/radix_sort_gpu_relative.csv)
- [radix_sort_gpu_stability.csv](./results/tables/radix_sort_gpu_stability.csv)
- [radix_sort_gpu_summary.csv](./results/tables/radix_sort_gpu_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- This is stable key-only radix sorting; radix width changes pass count and auxiliary traffic, with dispatch count recorded per complete sort.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
