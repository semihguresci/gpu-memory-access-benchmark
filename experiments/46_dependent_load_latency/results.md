# Experiment 46 Results: Dependent Load Latency

## Run status and provenance

- Current export: **100/100 correctness checks passed**, 5 variants, 4 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `7677f009951d06c8e4422c0bc003ba4e03158070f255407f0480cb1cca348043`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "46_dependent_load_latency", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\46_dependent_load_latency\\results\\tables\\.collection-25fgq6ab\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:58:26.054933Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `20` |
| row_count | `100` |
| scratch_bytes_by_experiment | `{"46_dependent_load_latency": 33554432}` |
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
| active_payload_bytes | 1048576, 16777216, 33554432, 4194304 |
| buffer_span_bytes | 1048576, 262144, 4194304, 8388608 |
| chain_count | 1, 16, 2, 4, 8 |
| chain_count_source | pipeline_specialization |
| chain_issue_order | interleaved_steps |
| chain_start_mapping | bijective_lane_block_permutation |
| chain_start_stride | 2654435761 |
| chain_state_storage | explicit_scalars |
| chain_steps | 16, 32, 4, 64, 8 |
| dependent_loads_per_invocation | 48, 56, 60, 62, 63 |
| estimated_request_bytes | 17039360, 272629760, 545259520, 68157440 |
| gbps_mode | estimated_shader_request_bytes |
| initial_loads_per_invocation | 1, 16, 2, 4, 8 |
| live_allocation_bytes | 33554432 |
| live_buffer_count | 4 |
| live_payload_bytes | 33554432 |
| oracle | reference_complement_before_every_dispatch |
| permutation_seed | 2495676398 |
| resident_buffer_span_bytes | 8388608 |
| scratch_size_bytes | 33554432 |
| walk_total_loads | 64 |

## Key measurements

All cases share the reported **problem_size=2097152**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| chain_1 | 1 | 2097152 | 5 | 21.836864 | 96037233.185 | 24.969681 |
| chain_16 | 1 | 2097152 | 5 | 22.878752 | 91663741.099 | 23.832573 |
| chain_2 | 1 | 2097152 | 5 | 22.312704 | 93989146.273 | 24.437178 |
| chain_4 | 1 | 2097152 | 5 | 22.330656 | 93913586.775 | 24.417533 |
| chain_8 | 1 | 2097152 | 5 | 22.208160 | 94431596.314 | 24.552215 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185826Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185826Z_benchmark_integrity.json).
- [dependent_load_latency_ms_vs_size.png](./results/charts/dependent_load_latency_ms_vs_size.png)
- [dependent_load_latency_ns_per_load_vs_size.png](./results/charts/dependent_load_latency_ns_per_load_vs_size.png)
- [dependent_load_latency_relative.png](./results/charts/dependent_load_latency_relative.png)
- [dependent_load_latency_stability.png](./results/charts/dependent_load_latency_stability.png)
- [dependent_load_latency_checksums.csv](./results/tables/dependent_load_latency_checksums.csv)
- [dependent_load_latency_per_load_latency.csv](./results/tables/dependent_load_latency_per_load_latency.csv)
- [dependent_load_latency_relative.csv](./results/tables/dependent_load_latency_relative.csv)
- [dependent_load_latency_stability.csv](./results/tables/dependent_load_latency_stability.csv)
- [dependent_load_latency_summary.csv](./results/tables/dependent_load_latency_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- All variants use a common permutation of starting IDs and request 64 loads. C chains issue C initial loads and 64 Ã¢Ë†â€™ C dependent loads. Aggregate time per request also reflects cache behavior, scheduling and occupancy.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
