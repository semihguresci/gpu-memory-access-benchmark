# 49 · Vector addition and memory bandwidth

## Question

Does assigning four adjacent additions to each invocation increase the rate of a streaming FP32 sum? A wider operation can reduce indexing and scheduling work per element. A small problem can also run out of parallel work sooner when each invocation owns more elements.

## Controlled comparison

For each size `N`, compute `z[i] = x[i] + y[i]` out of place. Both shaders read identical contiguous vectors, write in ascending index order within each invocation and launch 256 invocations per workgroup. Each variant uses one dispatch.

| Variant | GLSL element | Active invocations | Useful work | Estimated storage-buffer traffic |
|---|---|---:|---:|---:|
| `scalar` | `float` | N | N adds | 12N bytes |
| `vec4` | `vec4` | N / 4 | N adds | 12N bytes |

The [kernel](../../shaders/49_vector_addition/49_vector_add.glsl) uses the same expression for both types. The dispatch rounds up to whole workgroups and bounds-checks the final group. The compiler can split vector operations. Verify generated instructions before attributing a speedup to a specific load width.

## Workload and correctness

The [vector generator](../../src/experiments/vector_workload.cpp) reserves two inputs, an output, a reusable staging vector and a four-byte placeholder for the unused workspace. The largest `N` is a multiple of four with `16N + 4 ≤ scratch_bytes`, capped at 65,535 × 256 elements. It includes each smaller case when the largest size is at least 1.5 times that case. The minimum budget is 64 KiB.

At the 256 MiB collection default, test 65,536, 1,048,576, 8,388,604 and 16,776,960 elements. The third case repeats the previous 128 MiB maximum. The last case fills all 65,535 scalar workgroups. Run 3 warmups and 20 timed samples per size and width for 160 timed samples in total.

Both inputs use deterministic multiples of 1/64 in [−1, 1). Every sum is exactly representable. Before each launch, the runner initializes the output with the bitwise complement of the [CPU result](../../src/experiments/vector_addition_experiment.cpp). Each warmup and timed iteration must match every word after readback.

## Ceiling and interpretation

Each scalar output requires two four-byte reads and one four-byte write. The arithmetic intensity is 1/12 FLOP per requested byte. Given a modeled bandwidth of `B` GB/s and a peak FP32 addition rate of `P` billion adds/s, the idealized rate is `min(B / 12, P)` billion elements/s. Use an add rate appropriate to the device when available. A peak that counts two operations per fused multiply-add can overstate the add-only limit.

For GPU time `t` in milliseconds, compute `12N / (t × 10⁶)` GB/s and compare median `scalar` time divided by median `vec4` time at each size. The timing excludes setup, transfers and validation. Cache hits, write behavior and transaction granularity can all change physical traffic. Short dispatches can be dominated by fixed costs. Read the [measured results](results.md) alongside [SAXPY](../50_saxpy/plan.md) to examine additional arithmetic on the same input streams.
