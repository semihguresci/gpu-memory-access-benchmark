# Experiment 05 Results: Global ID Mapping Variants

## Run status and provenance

- Current export: **1560/1560 correctness checks passed**, 3 variants, 13 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `29e89b04f614195158e4edcf7b897d983f20ccc4bb4525c1c6730c69b2ce5d52`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "05_global_id_mapping_variants", "--iterations", "5", "--warmup", "2", "--size", "32M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\05_global_id_mapping_variants\\results\\tables\\.collection-2yb4rp98\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T19:02:58.909701Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `312` |
| row_count | `1560` |
| scratch_bytes_by_experiment | `{"05_global_id_mapping_variants": 33554432}` |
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
| fixed_offset | 17 |
| inter_dispatch_dependencies | 0, 1023, 127, 15, 255, 3, 511, 63 |
| readback_scope | copy_and_host_visibility |
| requested_offset | 17 |

## Key measurements

All cases share the reported **problem_size=2796202**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| direct | 1 | 2796202 | 5 | 0.053664 | 52105731961.837 | 416.845856 |
| direct | 4 | 2796202 | 5 | 0.222816 | 50197508257.935 | 401.580066 |
| direct | 16 | 2796202 | 5 | 0.883840 | 50619152787.835 | 404.953222 |
| direct | 64 | 2796202 | 5 | 3.535168 | 50621901985.988 | 404.975216 |
| direct | 128 | 2796202 | 5 | 7.096864 | 50432677870.113 | 403.461423 |
| direct | 256 | 2796202 | 5 | 14.135776 | 50639435146.680 | 405.115481 |
| direct | 512 | 2796202 | 5 | 27.464640 | 52127223367.938 | 417.017787 |
| direct | 1024 | 2796202 | 5 | 54.401824 | 52632625847.251 | 421.061007 |
| grid_stride | 1 | 2796202 | 5 | 0.053568 | 52199111409.797 | 417.592891 |
| grid_stride | 4 | 2796202 | 5 | 0.224352 | 49853836827.842 | 398.830695 |
| grid_stride | 16 | 2796202 | 5 | 0.890848 | 50220949028.342 | 401.767592 |
| grid_stride | 64 | 2796202 | 5 | 3.573408 | 50080183399.153 | 400.641467 |
| grid_stride | 128 | 2796202 | 5 | 7.156000 | 50015910564.561 | 400.127285 |
| grid_stride | 256 | 2796202 | 5 | 14.303072 | 50047130574.467 | 400.377045 |
| grid_stride | 512 | 2796202 | 5 | 27.587680 | 51894737940.994 | 415.157904 |
| grid_stride | 1024 | 2796202 | 5 | 55.544448 | 51549901945.195 | 412.399216 |
| offset | 1 | 2796202 | 5 | 0.054400 | 51400772058.824 | 411.206176 |
| offset | 4 | 2796202 | 5 | 0.226688 | 49340097402.597 | 394.720779 |
| offset | 16 | 2796202 | 5 | 0.909312 | 49201189470.721 | 393.609516 |
| offset | 64 | 2796202 | 5 | 3.613984 | 49517908214.314 | 396.143266 |
| offset | 128 | 2796202 | 5 | 7.204992 | 49675815878.769 | 397.406527 |
| offset | 256 | 2796202 | 5 | 14.802912 | 48357222686.996 | 386.857781 |
| offset | 512 | 2796202 | 5 | 27.725536 | 51636708628.464 | 413.093669 |
| offset | 1024 | 2796202 | 5 | 55.062848 | 52000776421.881 | 416.006211 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_190258Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_190258Z_benchmark_integrity.json).
- [benchmark_summary.png](./results/charts/benchmark_summary.png)
- [global_id_mapping_variants_gbps_vs_size.png](./results/charts/global_id_mapping_variants_gbps_vs_size.png)
- [global_id_mapping_variants_gpu_ms_vs_size.png](./results/charts/global_id_mapping_variants_gpu_ms_vs_size.png)
- [global_id_mapping_variants_multi_run_summary.csv](./results/tables/global_id_mapping_variants_multi_run_summary.csv)
- [global_id_mapping_variants_runs_index.csv](./results/tables/global_id_mapping_variants_runs_index.csv)
- [global_id_mapping_variants_status_overview.csv](./results/tables/global_id_mapping_variants_status_overview.csv)
- [global_id_mapping_variants_summary.csv](./results/tables/global_id_mapping_variants_summary.csv)
- Omitted 0 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- The offset wraps modulo the element count. Grid-stride scheduling and repeated dispatch dependencies also affect timing.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
