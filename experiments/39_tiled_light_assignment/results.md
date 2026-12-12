# Experiment 39 Results: Tiled Light Assignment

## Run status and provenance

- Current export: **90/90 correctness checks passed**, 6 variants, 3 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `45c65db4d96b7bbe6d24c51a4207f08a07d50aa5513b25f71b55ad900f01b1f8`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "39_tiled_light_assignment", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\39_tiled_light_assignment\\results\\tables\\.collection-pkaszgnx\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:56:39.606831Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `18` |
| row_count | `90` |
| scratch_bytes_by_experiment | `{"39_tiled_light_assignment": 33554432}` |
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
| gbps_mode | estimated_global_bytes |
| gpu_time_scope | kernel_work_and_host_visibility_dependency |
| light_heap | 1 |
| light_memory_flags | 6 |
| light_memory_type | 3 |
| logical_payload_bytes | 11183108, 4195332, 8389636 |
| scene_pairing | whole_tile_translations |
| tile_count_heap | 1 |
| tile_count_memory_flags | 6 |
| tile_count_memory_type | 3 |

## Key measurements

All cases share the reported **problem_size=698880**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| light_atomic_center_clustered | 1 | 698880 | 5 | 55.813792 | 12521636.229 | 1.111842 |
| light_atomic_uniform_lights | 1 | 698880 | 5 | 69.950496 | 9991065.682 | 0.887143 |
| tile_parallel_shared_center_clustered | 1 | 698880 | 5 | 1.788736 | 390711653.369 | 1600.355507 |
| tile_parallel_shared_uniform_lights | 1 | 698880 | 5 | 1.785888 | 391334730.957 | 1602.907634 |
| tile_serial_center_clustered | 1 | 698880 | 5 | 151.636992 | 4608901.765 | 18.878068 |
| tile_serial_uniform_lights | 1 | 698880 | 5 | 151.635936 | 4608933.861 | 18.878200 |

- light_atomic matched on `observed_total_overlaps=6359254, candidate_tile_tests=18505429`.
- tile_parallel_shared matched on `observed_total_overlaps=6359254, candidate_tile_tests=178913280`.
- tile_serial matched on `observed_total_overlaps=6359254, candidate_tile_tests=178913280`.

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185639Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185639Z_benchmark_integrity.json).
- [tiled_light_assignment_ms.png](./results/charts/tiled_light_assignment_ms.png)
- [tiled_light_assignment_relative.png](./results/charts/tiled_light_assignment_relative.png)
- [tiled_light_assignment_stability.png](./results/charts/tiled_light_assignment_stability.png)
- [tiled_light_assignment_throughput.png](./results/charts/tiled_light_assignment_throughput.png)
- [tiled_light_assignment_relative.csv](./results/tables/tiled_light_assignment_relative.csv)
- [tiled_light_assignment_stability.csv](./results/tables/tiled_light_assignment_stability.csv)
- [tiled_light_assignment_summary.csv](./results/tables/tiled_light_assignment_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Whole-tile translations preserve overlap totals and candidate counts within each strategy. Placement can still affect locality and contention. Different strategies examine different sets of candidates.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
