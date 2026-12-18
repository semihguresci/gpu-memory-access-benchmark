# Particle simulation and spatial locality

## Question

How much does placing neighboring particles next to one another help a
grid search? First group particles from the same cell. Then place nearby
cells together. Keep the candidate list and the integration step fixed.

## One simulation step

The [workload generator](../../src/experiments/particle_simulation_experiment.cpp)
places two to six particles in each cell of a square grid of unit cells.
Each pair of consecutive cells holds eight particles. Cell offsets delimit
ranges of logical particle IDs, and a second table maps those IDs to
physical slots in separate position and velocity arrays.

Each invocation of the [shader](../../shaders/54_particle_simulation/54_neighbor_step.comp)
reads a particle, derives its cell from its position, and visits that cell
and its eight neighbors. Edge and corner particles skip cells outside the
grid. A pair within radius one can differ by at most one cell per axis,
so these clipped ranges cover every possible interaction.

For each other particle in those ranges, let `d = position − neighbor`.
When `dot(d,d) < 1`, add `d × (1 − dot(d,d))` to an impulse accumulator.
Update velocity by adding `impulse / 16`, then add the new velocity to
the position. All invocations read the original state and write the new
state in logical order. Each timed dispatch starts from the same snapshot.

## Controlled comparison

| Variant | Physical slots |
|---|---|
| `scattered_particles` | Shuffle individual particles, the baseline. |
| `grouped_cells` | Keep each cell contiguous and shuffle whole cells. |
| `spatial_order` | Keep cells contiguous in row-major grid order. |

All variants perform the index lookup, even for the identity map.
The workgroup size is 128. Logical IDs, per-lane neighbor order, positions,
velocities and outputs stay fixed. Seed 5402 generates the initial state.
Seed 5401 fixes each placement shuffle. Grid construction, reordering and
uploads happen before GPU timing. A moving simulation would have to pay
for rebuilding or updating its index.

## Sizes and correctness

For side S, `C = S²` cells contain `N = 4C` particles. The problem size is N.
Choose the largest power of two S from 8 through 1,024 that fits the total
scratch budget. The ordinary sweep includes each of S = 32, 128, 256 and 512
when it falls below that maximum. With `--profile-run` only the largest grid
runs. A 256 MiB budget admits 4,194,304 particles in 32,768 workgroups.

The state, output and reusable staging buffers each hold `4N` words.
The grid uses `C + 1` offsets and N indices. One unused workspace word
brings the total to `4 × (53C + 2)` bytes. The minimum is 13,576 bytes.
The 4 MiB native default reaches S = 128.

At the 64 MiB collection default, test S = 32, 128, 256 and 512. These grids
contain 4,096, 65,536, 262,144 and 1,048,576 particles respectively.
Run 3 warmups and 20 timed samples per grid and placement for 240 timed
samples in total.

The CPU visits each unordered pair once, applying equal and opposite
impulses in integer arithmetic. The GPU computes the two directions
independently. Positions start on an eighth-unit lattice, so each
velocity increment is a multiple of 1/8,192. Initial velocities use odd
multiples of 1/16,384. At most 53 candidates per particle keep velocity
and impulse sums exactly representable. Initial positions are exact too.
At S = 1,024 an updated position near the far edge can exceed 2²⁴ scaled
units. The reference converts the exact integer sum to FP32 before dividing
by the power-of-two scale, matching the shader's final rounded addition.
Check both coordinates and both velocity components of every particle bit
for bit after each measured dispatch.

## Performance model

Use the exported counts `R = cell_ranges`, `K = candidates` and
`H = accepted`. K excludes self. Both K and H count directed interactions.

| Unit | Storage-buffer words | Useful FP32 operations |
|---|---:|---:|
| Particle | 9 for its index, four state reads and four stores | 6 for integration |
| Visited cell | 2 offsets | 0 |
| Candidate | 3 for the index and position | 5 for displacement and squared distance |
| Accepted interaction | 0 extra | 5 for the weight and vector multiply-add |

This gives `D = 4 × (9N + 2R + 3K)` estimated request bytes and
`F = 6N + 5K + 5H` FLOPs. At S = 8 the deterministic counts are
R = 1,932, K = 7,412 and H = 2,542. That yields 113,616 requested bytes
and 51,306 FLOPs. The streaming rate estimate is `min(P, B × F/D)`
GFLOP/s for peak FP32 rate P in GFLOP/s and bandwidth B in GB/s.
Repeated neighbor loads can hit cache. The estimate omits integer address
work, branches and transaction granularity.

Compare median GPU milliseconds and particles per second at fixed S.
Check that R, K and H agree before interpreting ratios. Does grouping by
cell capture most of the benefit, or does ordering whole cells help as
the working set grows? The timing alone cannot identify cache hit rates,
and this single-step test leaves long-term integration stability open.

[Collection commands](README.md) · [Measured results](results.md)
