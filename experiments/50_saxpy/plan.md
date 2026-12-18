# 50 · SAXPY and arithmetic intensity

## Question

How much dependent FP32 arithmetic can a kernel add before its time increases substantially at fixed memory demand? Does processing four independent components per invocation change that curve?

## Workload and controls

Begin with the out-of-place single-precision operation `0.5x + y`. For the intensity sweep, initialize `v = x`, repeat `v = fma(0.5, v, y)` for R steps, then store `v` once. The one-step case is SAXPY. The longer cases are deliberately different affine recurrences, with the original `y` retained across steps. Each iteration depends on its predecessor.

| Steps R | Scalar baseline | Four-wide variant | Useful FLOPs per output | FLOPs per requested byte |
|---:|---|---|---:|---:|
| 1 | `scalar_r1` | `vec4_r1` | 2 | 1/6 |
| 4 | `scalar_r4` | `vec4_r4` | 8 | 2/3 |
| 16 | `scalar_r16` | `vec4_r16` | 32 | 8/3 |

Compare widths only at equal R and N. Within each pair, the inputs, result, useful FLOP count, 256-invocation workgroup size and estimated bytes are identical. Each [kernel](../../shaders/50_saxpy/50_saxpy.glsl) reads two input values per scalar output, reuses both operands locally and writes once. Scalar and four-wide launches have N and N/4 active invocations respectively.

The [vector generator](../../src/experiments/vector_workload.cpp) shares the size sweep and values with [vector addition](../49_vector_addition/plan.md). The four live vectors include staging. With a one-word unused workspace, `16N + 4 ≤ scratch_bytes`. Round N down to a multiple of four and cap it at 65,535 × 256 elements. The minimum budget is 64 KiB.

At the 256 MiB collection default, test 65,536, 1,048,576, 8,388,604 and 16,776,960 elements. At each size, run 3 warmups and 20 timed samples for every combination of width and recurrence depth. This gives 24 cases and 480 timed samples.

## Independent check

The [CPU oracle](../../src/experiments/saxpy_experiment.cpp) evaluates the closed form `2y + (x − 2y) × 2⁻ᴿ`. Inputs are multiples of 1/64 with magnitude at most one. For R up to 16 the result has magnitude at most two and is a multiple of 2⁻²², so each recurrence step and the closed form are exactly representable in FP32. Every dispatch starts with complemented expected words in the destination. The runner compares all N words after every warmup and timed iteration.

## Ceiling and interpretation

For N scalar outputs, model `2RN` useful FLOPs and `12N` bytes of storage-buffer requests. For bandwidth `B` GB/s and FP32 peak `P` GFLOP/s, the idealized ceiling is `min(P, B × R/6)` GFLOP/s. Count a multiply-add as two useful operations regardless of instruction selection. GPU timestamps cover the dispatch. Transfers, setup and validation fall outside the interval.

At fixed width and size, inspect time relative to R = 1 alongside useful GFLOP/s and requested GB/s. A flatter time curve indicates that additional operations have modest cost in this measurement. Loop control, the dependency chain, compiler scheduling and cache reuse limit conclusions about the bottleneck. A nominal roofline crossing alone cannot establish compute saturation. At fixed depth and size, compare the [measured](results.md) scalar and four-wide times to isolate the change in mapping.
