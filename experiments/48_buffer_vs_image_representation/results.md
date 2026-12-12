# Experiment 48 Results: Buffer Vs Image Representation

## Run status and provenance

- Current export: **200/200 correctness checks passed**, 8 variants, 5 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `dd20744a7c182d4e35af2106a0a6aebeb8924f00b78740e3a5013f30538d78ed`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "48_buffer_vs_image_representation", "--iterations", "5", "--warmup", "2", "--size", "128M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\48_buffer_vs_image_representation\\results\\tables\\.collection-0aj4ynpk\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T19:00:43.778253Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `40` |
| row_count | `200` |
| scratch_bytes_by_experiment | `{"48_buffer_vs_image_representation": 134217728}` |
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
| allocated_image_bytes | 19398656 |
| buffer_span_bytes | 1048576, 16777216, 19173376, 262144, 4194304 |
| estimated_request_bytes | 1310720, 20971520, 5242880, 83886080, 95866880 |
| gbps_mode | estimated_shader_request_bytes |
| grid_height | 1024, 256, 4096, 4681, 64 |
| grid_width | 1024 |
| image_heap_index | 0 |
| image_memory_type_index | 1 |
| live_buffer_count | 7 |
| oracle | reference_complement_before_every_dispatch |
| output_preparation | transfer_outside_dispatch_timing |
| scratch_size_bytes | 134217728 |

## Key measurements

All cases share the reported **problem_size=4793344**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| column_major_buffer_neighborhood_clamped | 1 | 4793344 | 5 | 0.986112 | 4860851505.711 | 97.217030 |
| column_major_buffer_random_scatter | 1 | 4793344 | 5 | 6.027936 | 795188270.081 | 15.903765 |
| row_major_buffer_neighborhood_clamped | 1 | 4793344 | 5 | 0.156960 | 30538634046.891 | 610.772681 |
| row_major_buffer_random_scatter | 1 | 4793344 | 5 | 6.114592 | 783918861.635 | 15.678377 |
| sampled_image_neighborhood_clamped | 1 | 4793344 | 5 | 0.181760 | 26371830985.915 | 527.436620 |
| sampled_image_random_scatter | 1 | 4793344 | 5 | 6.190048 | 774362977.476 | 15.487260 |
| storage_image_neighborhood_clamped | 1 | 4793344 | 5 | 0.181152 | 26460342695.637 | 529.206854 |
| storage_image_random_scatter | 1 | 4793344 | 5 | 5.934112 | 807760959.011 | 16.155219 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_190043Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_190043Z_benchmark_integrity.json).
- [buffer_vs_image_representation_ms_vs_size.png](./results/charts/buffer_vs_image_representation_ms_vs_size.png)
- [buffer_vs_image_representation_ratios_neighborhood.png](./results/charts/buffer_vs_image_representation_ratios_neighborhood.png)
- [buffer_vs_image_representation_ratios_random.png](./results/charts/buffer_vs_image_representation_ratios_random.png)
- [buffer_vs_image_representation_stability.png](./results/charts/buffer_vs_image_representation_stability.png)
- [buffer_vs_image_representation_checksums.csv](./results/tables/buffer_vs_image_representation_checksums.csv)
- [buffer_vs_image_representation_relative.csv](./results/tables/buffer_vs_image_representation_relative.csv)
- [buffer_vs_image_representation_representation_effects.csv](./results/tables/buffer_vs_image_representation_representation_effects.csv)
- [buffer_vs_image_representation_stability.csv](./results/tables/buffer_vs_image_representation_stability.csv)
- [buffer_vs_image_representation_summary.csv](./results/tables/buffer_vs_image_representation_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- The comparison covers exact R32_UINT fetches at the tested shapes. Requested bytes exclude physical layout and cache effects.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
