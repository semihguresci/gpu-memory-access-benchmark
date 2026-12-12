# Experiment 25: Spatial Binning or Clustered Culling Capstone

## 1. Focus
- Measure how input ordering affects an atomic append kernel that assigns each point to one spatial bin.

## 2. Question
- How does grouping points by bin change append time across sparse, dense, and clustered scenes?

## 3. Variants
- `global_append` processes the shuffled scene.
- `coherent_append` processes the same points sorted on the CPU by bin and entity ID.

## 4. Method
- Run the same GPU kernel on both orderings. Validate every bin's count and sorted entity IDs against a CPU reference after each dispatch.
- Model 20 storage-buffer bytes per entity. The input record uses 8 bytes, the counter atomic uses a 4-byte read and a 4-byte write, and the entity ID store uses 4 bytes.

## 5. Outputs
- Median GPU time and entities/s for each ordering and scene.
- Estimated GB/s with `global_atomic_count`, `atomic_rmw_model_bytes`, and `estimated_global_total_bytes` recorded in the export.

## 6. Interpretation
- The measured kernel excludes CPU sorting. A faster append cannot establish whether sorting pays off end to end.
- Estimated source-level requests do not measure physical memory traffic.
