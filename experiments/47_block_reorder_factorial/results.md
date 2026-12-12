# Experiment 47 Results: Block Reorder Factorial

## Run status and provenance

- Current export: **560/560 correctness checks passed**, 28 variants, 4 problem sizes.
- Report values below are recomputed directly from the linked current raw rows; no historical ranking or causal conclusion is retained.
- Test status: this report generator validates exported data; build and test results are recorded only if present in the metadata below.
- Raw export SHA-256: `f60f6f6fd570def8014fa0dd8d1fbe0a7ee2c6ce6ecdae5e4efa6bcd4aa765e0`.

| Runtime metadata | Recorded value |
|---|---|
| command_line | `["F:\\Projects\\gpu-memory-layout-playground\\build-tests-vs\\Release\\gpu_memory_layout_experiments.exe", "--experiment", "47_block_reorder_factorial", "--iterations", "5", "--warmup", "2", "--size", "128M", "--output", "F:\\Projects\\gpu-memory-layout-playground\\experiments\\47_block_reorder_factorial\\results\\tables\\.collection-_m9_bz5b\\benchmark_results.json"]` |
| driver_version | `2559967232` |
| exported_at_utc | `2026-12-12T18:59:47.564698Z` |
| generator | `gpu_memory_layout_experiments` |
| gpu_device_uuid | `da7acb583a2f9c0e88f36758750c1468` |
| gpu_name | `NVIDIA GeForce RTX 2080 SUPER` |
| gpu_timestamps_supported | `true` |
| measurement_revision | `2026-12-12-benchmark-integrity` |
| provenance | `{"binary_sha256": "418f9bb612b32387aba3827bf00c46b80d08c60413523ad64e39ed0a879c2672", "git_revision": "ae3621eacc55bb1da92d7bd515a30bba34032962", "shader_bundle_file_count": 107, "shader_bundle_sha256": "ede235ce22a143c18be3f858dc05ac7572adca16730987391847d6c86ff3ce2d", "source_tree_sha256": "4228a0682a802b79faf737a9476761986c63980cc74c12c23da6771f553dd9c3", "working_tree_dirty": false}` |
| result_count | `112` |
| row_count | `560` |
| scratch_bytes_by_experiment | `{"47_block_reorder_factorial": 134217728}` |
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
| block_mode | sequential, shuffled_by_block_perm |
| block_perm_seed | 1205982656 |
| block_perm_span_bytes | 1024, 104832, 13104, 16384, 2048, 209664, 256, 26208, 32768, 4096, 512, 52416, 65536, 8192 |
| block_width | 1024, 128, 256, 512, 64 |
| buffer_span_bytes | 1048576, 13418496, 262144, 4194304 |
| estimated_request_bytes | 12582912, 3145728, 40255488, 786432 |
| eviction_buffer_bytes | 67108864 |
| gbps_mode | estimated_shader_request_bytes |
| live_allocation_bytes | 120992512 |
| live_block_perm_span_bytes | 209664 |
| live_buffer_count | 6 |
| live_payload_bytes | 120992512 |
| oracle | reference_complement_before_every_dispatch |
| output_preparation | transfer_after_residency_setup_outside_dispatch_timing |
| output_preparation_cache_effect | output_copy_may_perturb_cache_state |
| residency | evicted_buffer_sweep, warm |
| scratch_budget_scope | live_buffer_payload |
| scratch_size_bytes | 134217728 |
| source_pattern_seed | 2654435769 |
| source_span_bytes | 1048576, 13418496, 262144, 4194304 |
| subgroup_size | 32 |
| warm_residency_setup | unmeasured_main_dispatch_before_output_poison |
| within_mode | bit_reversal, ordered |
| workload_buffer_span_bytes | 13418496 |

## Key measurements

All cases share the reported **problem_size=3354624**, the largest size common to every variant and dispatch-count case.

Dispatch counts remain separate because averaging different repetition counts would mix different GPU work.

| Variant | Dispatches | Problem size | Samples | Median GPU ms | Median elements/s | Median GB/s |
|---|---:|---:|---:|---:|---:|---:|
| w1024_blocks_seq_within_ordered | 1 | 3354624 | 5 | 0.104288 | 32166922368.825 | 386.003068 |
| w1024_blocks_seq_within_ordered_evicted | 1 | 3354624 | 5 | 0.103744 | 32335595311.536 | 388.027144 |
| w1024_blocks_seq_within_reversed | 1 | 3354624 | 5 | 0.148672 | 22563925957.813 | 270.767111 |
| w1024_blocks_seq_within_reversed_evicted | 1 | 3354624 | 5 | 0.148064 | 22656580937.973 | 271.878971 |
| w1024_blocks_shuffled_within_ordered | 1 | 3354624 | 5 | 0.103488 | 32415584415.584 | 388.987013 |
| w1024_blocks_shuffled_within_ordered_evicted | 1 | 3354624 | 5 | 0.104000 | 32256000000.000 | 387.072000 |
| w1024_blocks_shuffled_within_reversed | 1 | 3354624 | 5 | 0.146592 | 22884086444.008 | 274.609037 |
| w1024_blocks_shuffled_within_reversed_evicted | 1 | 3354624 | 5 | 0.147008 | 22819329560.296 | 273.831955 |
| w128_blocks_seq_within_ordered | 1 | 3354624 | 5 | 0.108416 | 30942148760.331 | 371.305785 |
| w128_blocks_seq_within_reversed | 1 | 3354624 | 5 | 0.109280 | 30697510980.966 | 368.370132 |
| w128_blocks_shuffled_within_ordered | 1 | 3354624 | 5 | 0.109056 | 30760563380.282 | 369.126761 |
| w128_blocks_shuffled_within_reversed | 1 | 3354624 | 5 | 0.109440 | 30652631578.947 | 367.831579 |
| w256_blocks_seq_within_ordered | 1 | 3354624 | 5 | 0.107424 | 31227882037.534 | 374.734584 |
| w256_blocks_seq_within_reversed | 1 | 3354624 | 5 | 0.111936 | 29969125214.408 | 359.629503 |
| w256_blocks_shuffled_within_ordered | 1 | 3354624 | 5 | 0.107968 | 31070539419.087 | 372.846473 |
| w256_blocks_shuffled_within_reversed | 1 | 3354624 | 5 | 0.112224 | 29892215568.862 | 358.706587 |
| w512_blocks_seq_within_ordered | 1 | 3354624 | 5 | 0.106880 | 31386826347.305 | 376.641916 |
| w512_blocks_seq_within_reversed | 1 | 3354624 | 5 | 0.122752 | 27328467153.285 | 327.941606 |
| w512_blocks_shuffled_within_ordered | 1 | 3354624 | 5 | 0.106912 | 31377431906.615 | 376.529183 |
| w512_blocks_shuffled_within_reversed | 1 | 3354624 | 5 | 0.121536 | 27601895734.597 | 331.222749 |
| w64_blocks_seq_within_ordered | 1 | 3354624 | 5 | 0.109504 | 30634716540.035 | 367.616598 |
| w64_blocks_seq_within_ordered_evicted | 1 | 3354624 | 5 | 0.109312 | 30688524590.164 | 368.262295 |
| w64_blocks_seq_within_reversed | 1 | 3354624 | 5 | 0.109920 | 30518777292.576 | 366.225328 |
| w64_blocks_seq_within_reversed_evicted | 1 | 3354624 | 5 | 0.109856 | 30536556947.276 | 366.438683 |
| w64_blocks_shuffled_within_ordered | 1 | 3354624 | 5 | 0.114816 | 29217391304.348 | 350.608696 |
| w64_blocks_shuffled_within_ordered_evicted | 1 | 3354624 | 5 | 0.115232 | 29111913357.401 | 349.342960 |
| w64_blocks_shuffled_within_reversed | 1 | 3354624 | 5 | 0.115552 | 29031293270.562 | 348.375519 |
| w64_blocks_shuffled_within_reversed_evicted | 1 | 3354624 | 5 | 0.115808 | 28967117988.395 | 347.605416 |

## Artifacts

- Current raw data: [benchmark_results.json](./results/tables/benchmark_results.json).
- Archives with exactly matching JSON content: [20261212_185947Z_benchmark_integrity.json](./runs/nvidia_geforce_rtx_2080_super/20261212_185947Z_benchmark_integrity.json).
- [block_reorder_factorial_effects_by_width.png](./results/charts/block_reorder_factorial_effects_by_width.png)
- [block_reorder_factorial_ms_vs_size_smallest_width.png](./results/charts/block_reorder_factorial_ms_vs_size_smallest_width.png)
- [block_reorder_factorial_residency_ratio.png](./results/charts/block_reorder_factorial_residency_ratio.png)
- [block_reorder_factorial_stability.png](./results/charts/block_reorder_factorial_stability.png)
- [block_reorder_factorial_checksums.csv](./results/tables/block_reorder_factorial_checksums.csv)
- [block_reorder_factorial_effects.csv](./results/tables/block_reorder_factorial_effects.csv)
- [block_reorder_factorial_relative.csv](./results/tables/block_reorder_factorial_relative.csv)
- [block_reorder_factorial_residency.csv](./results/tables/block_reorder_factorial_residency.csv)
- [block_reorder_factorial_stability.csv](./results/tables/block_reorder_factorial_stability.csv)
- [block_reorder_factorial_summary.csv](./results/tables/block_reorder_factorial_summary.csv)
- Omitted 1 unbound CSV/chart files. Linked derived outputs are bound by SHA-256 to verified analyzer/plot code and sources including the exact current raw export.

## Interpretation and limitations

- This is an exploratory collection from one GPU/driver with a small timed sample. Timing differences alone do not establish an architectural cause, statistical significance, or a ranking on other devices.
- GB/s follows the exported experiment metric definition. Useful payload, modeled shader accesses, and physical memory traffic are different quantities; cross-experiment GB/s comparisons require matching definitions.
- Allocation padding is separate from the six live payloads. Priming or a 64 MiB sweep precedes a common output reset outside timing. Both steps can affect cache state. Input residency remains unverified.
- Derived table/chart links require verified content provenance, including source and tool hashes; the table above uses raw rows directly.
