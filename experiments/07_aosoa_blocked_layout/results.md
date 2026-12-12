# Experiment 07 Results: AoSoA Blocked Layout

## Run status and provenance

- Current export: **60/60 correctness checks passed**, 6 variants, 2 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `46dc1af0cef7f4cd1838513bd9257840e9cd2d6bf042f91d6c1b15303f1f57f9`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "07_aosoa_blocked_layout", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\07_aosoa_blocked_layout\\results\\tables\\.collection-rn7t_88s\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:55:43.324954Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `12` |
| row_count | `60` |
| scratch_bytes_by_experiment | `{"07_aosoa_blocked_layout": 33554432}` |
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
| first_buffer_payload_bytes | 11184128, 699008 |
| gbps_basis | useful_field_payload |
| gpu_time_scope | dispatch_and_host_visibility |
| memory_heap_index | 1 |
| memory_property_flags | 6 |
| memory_type_index | 3 |

## Key measurements

All cases share the reported **problem_size=174752**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| aos | 1 | 174752 | 5 | 5.776416 | 30252668.783 | 2.420214 |
| aosoa_b16 | 1 | 174752 | 5 | 0.866944 | 201572419.903 | 16.125794 |
| aosoa_b32 | 1 | 174752 | 5 | 0.836416 | 208929527.890 | 16.714362 |
| aosoa_b4 | 1 | 174752 | 5 | 1.964192 | 88968899.171 | 7.117512 |
| aosoa_b8 | 1 | 174752 | 5 | 1.443104 | 121094529.570 | 9.687562 |
| soa | 1 | 174752 | 5 | 0.804416 | 217240830.615 | 17.379266 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185543Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185543Z_benchmark_integrity.json).
- [aosoa_blocked_layout_gbps_vs_size.png](./results/charts/aosoa_blocked_layout_gbps_vs_size.png)
- [aosoa_blocked_layout_gpu_ms_vs_size.png](./results/charts/aosoa_blocked_layout_gpu_ms_vs_size.png)
- [benchmark_summary.png](./results/charts/benchmark_summary.png)
- [aosoa_blocked_layout_multi_run_summary.csv](./results/tables/aosoa_blocked_layout_multi_run_summary.csv)
- [aosoa_blocked_layout_runs_index.csv](./results/tables/aosoa_blocked_layout_runs_index.csv)
- [aosoa_blocked_layout_status_overview.csv](./results/tables/aosoa_blocked_layout_status_overview.csv)
- [aosoa_blocked_layout_summary.csv](./results/tables/aosoa_blocked_layout_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- The mass check allows one ULP. Blocking changes layout and address calculations together.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
