# Twelve Vulkan compute exercises

Follow the exercises in order to move from streaming arrays to algorithms
that coordinate many invocations. The numbers in the links are repository
experiment IDs. Each plan explains the workload and each report records
the device, settings and measured results.

Read [the scaling study](gpu_scaling_study.md) for a comparison of the
previous and expanded datasets, including separate size checks for
transpose, scan and histogram.

## Run the sequence

From the repository root, build the executable and shaders with the
[Release preset](../readme.md#quick-start). This command checks all 12
exercises in order using their small native defaults.

```powershell
$ids = '49_vector_addition,50_saxpy,33_two_dimensional_locality_transpose_study,51_matrix_multiplication,21_parallel_reduction,22_prefix_sum_scan,23_histogram_atomic_contention,52_convolution,34_radix_sort_gpu,53_sparse_matrix_multiplication,54_particle_simulation,55_neural_network_inference'
build-tests-vs/Release/gpu_memory_layout_experiments.exe --experiment $ids --validation --warmup 1 --iterations 2 --output results/tables/algorithm_check.json
```

To reproduce the larger datasets, use the explicit scratch budgets below.
Each budget covers the whole experiment, including working buffers.
The [manifest](../config/experiment_manifest.json) keeps small native
defaults for smoke tests. The loop refreshes the current export, run
archive, tables, plots and report for each ID. To keep existing reports,
select just the IDs you want to refresh.

```powershell
$budgets = @{
    '49' = '256M'; '50' = '256M'; '33' = '128M'; '51' = '256M'
    '21' = '128M'; '22' = '64M';  '23' = '64M';  '52' = '256M'
    '34' = '256M'; '53' = '128M'; '54' = '64M';  '55' = '128M'
}
foreach ($id in $ids.Split(',')) {
    $size = $budgets[$id.Substring(0, 2)]
    python scripts/run_experiment_data_collection.py --experiment $id --size $size --iterations 20 --warmup 3 --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe --label larger
    if ($LASTEXITCODE) { throw "Collection failed for $id" }
    python scripts/generate_experiment_artifacts.py --experiment $id
    if ($LASTEXITCODE) { throw "Analysis failed for $id" }
    python scripts/refresh_experiment_reports.py --experiment $id
    if ($LASTEXITCODE) { throw "Report failed for $id" }
}
```

## Dataset sizes

The larger run increases the maximum number of items in every exercise.
A case is one workload size and variant. The previous exports covered
110 cases with 920 timed samples. The new configuration covers **148
cases with 2,960 timed samples**. The multiplier compares item counts,
which depend on the algorithm's buffer layout and dispatch limits.

| Exercise and unit | Scratch MiB | Previous maximum | New maximum | Growth | New cases |
|---|---:|---:|---:|---:|---:|
| 49 · vector sums | 128 → 256 | 8,388,604 | 16,776,960 | 2.00× | 8 |
| 50 · SAXPY outputs | 128 → 256 | 8,388,604 | 16,776,960 | 2.00× | 24 |
| 33 · matrix entries | 32 → 128 | 4,194,304 | 16,777,216 | 4.00× | 4 |
| 51 · matrix product outputs | 32 → 256 | 1,048,575 | 16,777,216 | 16.00× | 24 |
| 21 · reduction inputs | 32 → 128 | 4,194,303 | 16,777,215 | 4.00× | 12 |
| 22 · prefixes | 32 → 64 | 786,432 | 8,355,840 | 10.625× | 4 |
| 23 · histogram inputs | 32 → 64 | 8,388,352 | 16,776,960 | 2.00× | 6 |
| 52 · image pixels | 32 → 256 | 2,074,439 | 16,777,216 | 8.09× | 18 |
| 34 · keys | 128 → 256 | 4,194,304 | 8,388,608 | 2.00× | 12 |
| 53 · sparse product outputs | 32 → 128 | 1,048,576 | 4,194,304 | 4.00× | 12 |
| 54 · particles | 32 → 64 | 262,144 | 1,048,576 | 4.00× | 12 |
| 55 · inference samples | 32 → 128 | 74,884 | 299,579 | 4.00× | 12 |

Nine sweeps also measure the previous maximum in the new run. Use these
points for size comparisons with the same executable and sample count.
Transpose, scan and histogram each use one size per run. Their archived
counts show the change in scale. The scan implementation also changed
to handle more than 3,072 block totals.

## Calculate the performance ceiling

Use the peak rates for the measured device. For the desktop
[RTX 2080 SUPER](https://www.nvidia.com/content/nvidiaGDC/gb/en_GB/geforce/graphics-cards/rtx-2080-super.html)
the nominal inputs are 496 GB/s and 3,072 cores × 1.815 GHz × 2 FLOPs
per fused multiply-add, or 11,151.36 GFLOP/s. These are assumptions
about clock rate and issue throughput, independent of the run's actual clocks.

```powershell
python scripts/analyze_algorithm_track.py --peak-gbps 496 --peak-gflops 11151.36
```

The [analyzer](../scripts/analyze_algorithm_track.py) reads each
experiment's current raw JSON, checks correctness and complete variant
groups, and writes `results/tables/algorithm_track.csv` locally.
Use `--exercise 51 --output results/tables/matmul.csv` for one experiment.
The CSV keeps the device, revision, export time and raw hash with each
row. Comparisons stay within a single run and size.

For D requested bytes and F useful FP32 operations per sample, assume
every request reaches memory and computation can overlap traffic.
With B in GB/s and P in GFLOP/s, the model time in milliseconds is
`max(D/B, F/P) / 10⁶`. Divide N by this time and by 10⁶ for the
ceiling in billions of logical items per second. The add-only case uses
P/2. Integer and copy exercises use only the bandwidth term, which
omits instruction, synchronization and atomic serialization costs.
As a check, vector addition gives 496/12 = 41.33 billion sums/s.
A measured/model rate above one is possible when requests hit cache.
Treat this as a test of the streaming assumption, never a DRAM utilization counter.

The **ideal reuse** model keeps the same arithmetic term and replaces
D with the cold input and final output footprint. Count each input
once, including indices and weights, and each output once. Assume
intermediate data stays on chip. For example, the matrix product uses
`4(MK + KN + MN)` bytes at ideal reuse. The streaming model instead
counts each repeated operand load. Both models omit dispatch latency,
and the validation copies can affect cache state.

## Measured examples

Each row shows one comparison at the largest shared size. Times are
in microseconds. The two rightmost columns estimate the **candidate's**
time under the assumptions above. Speedup is the ratio of measured
medians, with values below one indicating a slower candidate.

| ID | Items | Baseline → candidate | Baseline µs | Candidate µs | Speedup | Streaming µs | Ideal reuse µs |
|---|---:|---|---:|---:|---:|---:|---:|
| [49](../experiments/49_vector_addition/results.md) | 16,776,960 | `scalar` → `vec4` | 468.69 | 494.32 | 0.948× | 405.89 | 405.89 |
| [50](../experiments/50_saxpy/results.md) | 16,776,960 | `scalar_r1` → `vec4_r1` | 473.58 | 495.63 | 0.956× | 405.89 | 405.89 |
| [33](../experiments/33_two_dimensional_locality_transpose_study/results.md) | 16,777,216 | `naive_transpose` → `tiled_transpose` | 13,517.38 | 7,348.11 | 1.840× | 270.60 | 270.60 |
| [51](../experiments/51_matrix_multiplication/results.md) | 16,777,216 | `direct` → `tile_both` | 5,407.01 | 3,484.80 | 1.552× | 2,300.10 | 385.15 |
| [21](../experiments/21_parallel_reduction/results.md) | 16,777,215 | `global_atomic` → `shared_tree` | 570.67 | 551.55 | 1.035× | 136.36 | 135.30 |
| [22](../experiments/22_prefix_sum_scan/results.md) | 8,355,840 | `items_per_thread_1` → `items_per_thread_8` | 6,158.40 | 6,026.10 | 1.022× | 278.06 | 134.77 |
| [23](../experiments/23_histogram_atomic_contention/results.md) | 16,776,960 | `global_atomics_hot_bin_90` → `privatized_shared_hot_bin_90` | 476,756.62 | 18,990.24 | 25.105× | 162.03 | 135.30 |
| [52](../experiments/52_convolution/results.md) | 16,777,216 | `direct` → `tile_halo` | 414.43 | 661.81 | 0.626× | 306.54 | 270.60 |
| [34](../experiments/34_radix_sort_gpu/results.md) | 8,388,608 | `4bit_8pass` → `8bit_4pass` | 161,334.75 | 460,662.43 | 0.350× | 2,164.81 | 135.30 |
| [53](../experiments/53_sparse_matrix_multiplication/results.md) | 4,194,304 | `scattered_rows` → `local_rows` | 453.58 | 378.43 | 1.199× | 913.28 | 139.53 |
| [54](../experiments/54_particle_simulation/results.md) | 1,048,576 | `scattered_particles` → `spatial_order` | 2,309.73 | 370.99 | 6.226× | 1,107.15 | 78.22 |
| [55](../experiments/55_neural_network_inference/results.md) | 299,579 | `fp16_split` → `fp16_fused` | 3,503.73 | 3,321.81 | 1.055× | 5,682.34 | 115.97 |

On 18 December 2026, all 2,960 timed samples passed correctness checks.
Each case used 3 warmups and 20 timed samples on the same RTX 2080 SUPER
with driver 610.88. The runs used the same Release binary and shader
bundle. Vulkan synchronization validation ran separately. Compare within
rows because memory placement, timing boundaries and units of work vary.
The locally generated `algorithm_track.csv` includes all
148 cases, their p95 times and the models for both sides.

## What changed with scale

These comparisons use the new run at both sizes. Each speedup compares
the same two variants at one size. The earlier exports supply the previous
size limits only.

- **Particle placement mattered more on the larger grid.** At 262,144
  particles, spatial ordering reduced the median from 233.30 to 91.66 µs
  (2.55×). At 1,048,576 particles it reduced the median from 2,309.73 to
  370.99 µs (6.23×). The three layouts visited the same 36,341,310
  candidates at the larger size. Grid construction and reordering are
  outside the timing.
- **Matrix tiling held its advantage.** Staging both operands gained
  1.56× at 1,048,575 outputs and 1.55× at 16,777,216 outputs. At the
  larger size, staging just A was fastest at 3,403.66 µs. Staging just B
  took 5,861.79 µs with identical shared storage and barrier counts.
  The timings alone cannot identify the hardware cause.
- **Direct convolution stayed ahead.** At 1919 × 1081, the full halo
  achieved 0.56× the throughput of direct filtering. At 4096 × 4096
  it reached 0.63×. The halo reduces modeled buffer requests while
  adding staging and synchronization. The shapes also differ in how
  many tiles straddle the image boundary.

Two other results show why the choice of control matters. Shared
histogram counters gave 25.11× speedup with 90% of values going to
one bin and 1.80× with uniform values at the same size. For prefix
scan the four medians were close, from 6.01 to 6.16 ms, even though
the number of chunks varied from 2 to 11. These are single-device
results from one timed run per experiment.

## How to compare the variants

Check correctness first. Match the device, problem shape and input
distribution, then divide median baseline GPU time by median candidate
time. A ratio above one means the candidate finished sooner. Check the
spread across iterations before drawing conclusions from a small difference.
Equal scratch budgets can produce different problem sizes across experiments.

Below, N counts logical items and D estimates requested bytes for a
complete operation. These models count storage-buffer accesses at the
shader level. Caches, broadcasts, compiler optimizations and partially
used memory transactions can change traffic at the memory controller.
Use elapsed time or logical items per second to compare variants when
D changes.

## 1. Vector addition · memory bandwidth

[49 plan](../experiments/49_vector_addition/plan.md) · [Results](../experiments/49_vector_addition/results.md)

Start with `scalar`, then assign four adjacent FP32 sums to each `vec4`
invocation. Both read two vectors and write one, giving `D = 12N` and
one addition per output. Inspect how the speedup changes with size.
The wider mapping launches fewer invocations. A compiler can still
split the vector operation into scalar instructions.

## 2. SAXPY · arithmetic intensity

[50 plan](../experiments/50_saxpy/plan.md) · [Results](../experiments/50_saxpy/results.md)

Begin with `scalar_r1` computing `0.5x + y`. Reuse y for 4 or 16 dependent
multiply-adds per output. At R steps, work grows to `2RN` FLOPs while
`D = 12N`. Plot time against R at fixed width to see when extra arithmetic
becomes costly. Compare scalar with four-wide execution only at the same
R, since longer recurrences produce different answers.

## 3. Matrix transpose · coalescing

[33 plan](../experiments/33_two_dimensional_locality_transpose_study/plan.md) · [Results](../experiments/33_two_dimensional_locality_transpose_study/results.md)

Track the addresses written by adjacent lanes in `naive_transpose`.
Then use `tiled_transpose` to exchange values in a 16 × 16 shared tile
before storing contiguous rows. Compare with `tiled_transpose_padded`
to isolate a pitch change from 16 to 17 words. Each path reads and
writes one four-byte word per element, so `D = 8N`. Use `row_major_copy`
as a streaming reference only. Its output order differs.

## 4. Matrix multiplication · tiling and reuse

[51 plan](../experiments/51_matrix_multiplication/plan.md) · [Results](../experiments/51_matrix_multiplication/results.md)

From `direct`, stage A or B alone, then stage both. Compare `tile_a`
with `tile_b` on complete tiles to hold the request and barrier counts
fixed while changing which operand gets reused. Each of N outputs costs
`2K` FLOPs. The direct path requests `4N(2K + 1)` bytes. Staging both
divides the input term by 16 on complete tiles. Inspect partial tiles
separately.

## 5. Parallel reduction · synchronization

[21 plan](../experiments/21_parallel_reduction/plan.md) · [Results](../experiments/21_parallel_reduction/results.md)

`global_atomic` sends N additions to one counter. `shared_tree` reduces
256 lanes locally in eight levels and sends one atomic per workgroup.
Does the drop in global updates offset the shared work and barriers?
For A global atomics, model `D = 4N + 8A + 4`, allowing one read and
write per atomic and the timed four-byte counter reset. The benchmark's
`gbps` uses the logical input and result size `4N + 4`. Its
`estimated_atomic_bytes` counts four bytes per update. Use timing for
the comparison because both variants can serialize at the same address.

## 6. Inclusive prefix sum · parallel dependencies

[22 plan](../experiments/22_prefix_sum_scan/plan.md) · [Results](../experiments/22_prefix_sum_scan/results.md)

Start with `items_per_thread_1`, then try 2, 4 and 8 items per thread.
For I items, `G = ceil(N / (256I))` blocks produce G totals. Trace the
first element of the second block to see why it needs the preceding
block's inclusive total. The second dispatch scans up to 3,072 totals
at a time in 24 KiB of shared memory. One workgroup carries the last
prefix into each subsequent chunk. At 8,355,840 elements the four
variants need 11, 6, 3 and 2 chunks respectively. Count words across
all three dispatches.

| Dispatch | Requested words |
|---|---:|
| Scan each block and write its total | `2N + G` |
| Scan the totals and write one final sum | `2G + 1` |
| Add carries, including a carry load per lane outside block zero | `2N + 256(G − 1)` |

This yields `D = 16N + 1036G − 1020` bytes. Larger blocks reduce carry
traffic while increasing local scan depth. Check total time and the
full sequence of prefixes, especially at block boundaries.

## 7. Histogram · atomic contention

[23 plan](../experiments/23_histogram_atomic_contention/plan.md) · [Results](../experiments/23_histogram_atomic_contention/results.md)

Compare `global_atomics` with `privatized_shared` separately for uniform
input, a mixed hot set and a single hot bin. The private path clears
256 shared bins, accumulates locally and flushes each occupied bin once
per workgroup. Model `D = 4N + 8A` using the recorded global atomic count
A. Inspect A alongside time. Fewer global updates still leave two barriers
and possible contention in shared memory.

## 8. Convolution · shared memory and halos

[52 plan](../experiments/52_convolution/plan.md) · [Results](../experiments/52_convolution/results.md)

Apply the same asymmetric 3 × 3 filter with `direct`, `tile_interior`
and `tile_halo`. A full 16 × 16 group requests 2,304, 444 or 324 input
words respectively, plus 256 output words. The two tiled variants use
one barrier each. Does fetching the 68 extra halo samples cooperatively
beat reading missing taps on demand? Check clamped edges and partial
groups as well as complete tiles.

## 9. Radix sort · movement across multiple passes

[34 plan](../experiments/34_radix_sort_gpu/plan.md) · [Results](../experiments/34_radix_sort_gpu/results.md)

Compare `4bit_8pass` with `8bit_4pass` on the same 32-bit keys. Each
pass counts digits, scans counts and scatters keys. For G workgroups
and R possible digits, these stages request `N + RG`, `2RG + R` and
`4N` words respectively. Over P passes, `D = 4P(5N + 3RG + R)` bytes.
Doubling digit width halves P and expands R from 16 to 256. Compare
keys per second for the whole sort, including the single-workgroup scan.

For equal digits, block prefixes preserve block order and the scatter
rank counts earlier matching lanes. This preserves the ordering from
less significant digits. The CPU check covers every sorted key. Equal
keys carry no payload that could reveal their original relative order.

## 10. Sparse matrix multiplication · irregular access

[53 plan](../experiments/53_sparse_matrix_multiplication/plan.md) · [Results](../experiments/53_sparse_matrix_multiplication/results.md)

Multiply a sparse matrix in compressed sparse row format by eight dense
columns. Move from `scattered_rows` to `blocked_rows` and `local_rows`.
Remapping the sparse column indices keeps every dot product unchanged.
Each placement averages 16 FLOPs and 108 requested bytes per output.
Inspect how much locality survives with 16-row blocks. The timing
excludes the one-time reordering cost.

## 11. Particle simulation · neighbor search

[54 plan](../experiments/54_particle_simulation/plan.md) · [Results](../experiments/54_particle_simulation/results.md)

Compare `scattered_particles`, `grouped_cells` and `spatial_order` for one
step from the same snapshot. Check that the number of cell visits,
candidate pairs and accepted interactions agrees across layouts. Each
directed candidate requires an index and two coordinates. Neighboring
invocations can reuse positions, so physical placement can matter even
at equal request counts. The timed step excludes rebuilding the grid.

## 12. Neural network inference · precision and fusion

[55 plan](../experiments/55_neural_network_inference/plan.md) · [Results](../experiments/55_neural_network_inference/results.md)

Begin with `fp32_split`. Fuse ReLU into the first dense pass at each
weight precision, saving one dispatch and 256 requested bytes per sample.
Separately, pack the weights into FP16 pairs at each fusion setting,
saving 3,072 requested bytes per sample. Compare all four paths at equal
batch size. The network keeps FP32 accumulation and uses exactly
representable synthetic weights. Test trained-model accuracy separately.

## Going deeper into instruction scheduling

A resident subgroup can still be waiting for an operand. A scheduler
needs ready instructions to issue, and a scoreboard can track which
results are pending. These experiments explore four reasons that
additional resident work may have limited effect.

- [Subgroup operations](../experiments/41_subgroup_operations_study/plan.md)
  compare a shared tree with a subgroup-assisted aggregate. Check the
  reported subgroup size before reasoning about lanes, warps or wavefronts.
- [Register pressure](../experiments/18_register_pressure_proxy/plan.md)
  varies the number of independent arithmetic chains kept live at once.
  Look for a tradeoff between instruction-level parallelism and live state.
- [Occupancy modeling](../experiments/35_occupancy_modeling/plan.md)
  changes declared shared storage at fixed work. Compare within each
  memory placement and check compiled resource allocation.
- [Dependent loads](../experiments/46_dependent_load_latency/plan.md)
  divide 64 requests across independent chains. Compare time per requested
  load as dependency depth falls and memory-level parallelism can increase.

Use compiler output and hardware counters to test explanations involving
register spills, actual residency, cache hits or scoreboard stalls. GPU
timestamps alone cannot distinguish them.

### Can independent work hide a dependency?

Start with the historical RTX 2080 SUPER medians below. Each pair uses
the largest common workload in its own report. The pairs are separate
experiments with different workloads.

| Study | Fixed work | Change | Median GPU time |
|---|---|---|---:|
| [41 · Subgroups](../experiments/41_subgroup_operations_study/results.md) | 4,194,304 elements, 256 lanes per group | Shared tree → subgroup intrinsics at subgroup size 32 | 1,498.75 → 1,500.77 µs |
| [18 · Live arithmetic states](../experiments/18_register_pressure_proxy/results.md) | 4,194,304 elements, 256 updates each | 16 → 32 states per batch | 1,498.24 → 1,793.63 µs |
| [35 · Shared storage](../experiments/35_occupancy_modeling/results.md) | 2,621,440 elements in staged device-local buffers | 1 → 32 KiB per group | 55.17 → 91.97 µs |
| [46 · Load chains](../experiments/46_dependent_load_latency/results.md) | 2,097,152 invocations, 64 table requests each | 1 → 16 chains per invocation | 21,836.86 → 22,878.75 µs |

For the last row, draw a chain of 64 loads, then 16 chains of four.
The second arrangement gives the scheduler 16 independent starting
addresses and leaves 48 loads dependent on earlier results. Despite
that shorter path, the median rose by about 4.8%. Check whether this
persists for smaller tables in the [size sweep](../experiments/46_dependent_load_latency/results.md).

To investigate why, first inspect the compiled loop for simultaneous
live addresses and spills. Then compare active subgroups with those
eligible to issue instructions. Many active subgroups with few eligible
ones would justify looking at dependency stalls. High load traffic
alongside few stalls would instead justify measuring cache and memory
throughput. Keep table size, device, memory placement and total
requests fixed while comparing counters.
