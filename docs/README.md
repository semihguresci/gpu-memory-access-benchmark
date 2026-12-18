# Documentation Index

This folder contains the planning, architecture, and research-positioning notes for the Vulkan compute benchmark program.

## Recommended Reading Order
1. [Research Overview](research_overview.md)
2. [Project Architecture](architecture.md)
3. [Development Principles and Plan](development_principles_and_plan.md)
4. [Implementation Plan](implementation_plan.md)
5. [Core Experiment Plans Index](core_experiment_plans_index.md)
6. [Advanced Investigations Roadmap](advanced_investigations_roadmap.md)
7. [Advanced Investigation Plans Index](advanced_investigation_plans_index.md)
8. [Twelve Vulkan compute exercises](algorithm_experiments.md)

## Results-First Documents
- [GPU memory experiments, part 11 — from vector addition to neural network inference](experiment_49_55_blog.md) walks through the shaders, controls and measurements for experiments 49–55.
- [When a 9.9× GPU speedup takes nine uses to pay off](gpu_scaling_study.md) compares all 43 implementations across twelve Vulkan experiments and tests the effect of particle count in randomized runs.
- The [companion report](gpu_scaling_followup.md) details conversion costs, transfers, CPU checks and board telemetry.
- [research_overview.md](research_overview.md): public-facing project brief, methodology, key results, and priority extensions.
- [experiment_06_15_concepts_blog.md](experiment_06_15_concepts_blog.md): blog-style explanation of the layout, access-pattern, locality, and saturation concepts covered by Experiments 06-15.
- [../readme.md](../readme.md): top-level repository overview with headline findings and visuals.

## Program Plans
- [development_principles_and_plan.md](development_principles_and_plan.md): project principles, milestones, and quality gates.
- [implementation_plan.md](implementation_plan.md): concrete execution sequence for platform hardening, shared-library extraction, reporting, and validation.

## Experiment Plans
- Plan index: [core_experiment_plans_index.md](core_experiment_plans_index.md)
- Per-experiment plans: [`../experiments/<id>/plan.md`](../experiments/)
- Active implementation plan: [implementation_plan.md](implementation_plan.md)

## Priority Extensions
- [Experiment 26: Warp-Level Coalescing Alignment](../experiments/26_warp_level_coalescing_alignment/plan.md)
- [Experiment 27: Cache Thrashing, Random vs Sequential](../experiments/27_cache_thrashing_random_vs_sequential/plan.md)
- [Experiment 28: Device-Local vs Host-Visible Heap Placement](../experiments/28_device_local_vs_host_visible_heap_placement/plan.md)
- [Experiment 29: Shared Memory Bank Conflict Study](../experiments/29_shared_memory_bank_conflict_study/plan.md)
- [Experiment 30: Subgroup Reduction Variants](../experiments/30_subgroup_reduction_variants/plan.md)
- [Experiment 31: Subgroup Scan Variants](../experiments/31_subgroup_scan_variants/plan.md)
- [Experiment 32: Subgroup Stream Compaction Variants](../experiments/32_subgroup_stream_compaction_variants/plan.md)
- [Experiment 33: 2D Locality and Transpose Study](../experiments/33_two_dimensional_locality_transpose_study/plan.md)

## Advanced Plans
- Plan index: [advanced_investigation_plans_index.md](advanced_investigation_plans_index.md)
- Per-investigation plans: [`../experiments/<id>/plan.md`](../experiments/)

## Tooling Notes
- [clang_tooling.md](clang_tooling.md)
- [layout_rules.md](layout_rules.md)

## Testing Notes
- [tests/README.md](tests/README.md)
- [tests/test_plan.md](tests/test_plan.md)
- [tests/test_coverage.md](tests/test_coverage.md)

## Feature Notes
- [features/features.md](features/features.md)
- [features/experiment_registry_generation.md](features/experiment_registry_generation.md)
