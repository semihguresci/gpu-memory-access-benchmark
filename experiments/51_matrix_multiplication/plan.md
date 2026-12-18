# Matrix multiplication and reuse across a workgroup

## Question

Each output is a length-128 dot product. When 16 neighboring lanes need
the same value from A, does explicitly loading it once and sharing it save
enough time to pay for workgroup synchronization? Does the answer change
for B, where adjacent columns address adjacent elements?

## Controlled comparison

Compute `C = A × B` in row-major FP32, with A shaped M × K and B shaped
K × N. Every invocation owns one output and executes the same sequence of
K fused multiply-adds starting at zero. Each 16 × 16 workgroup traverses K
in eight blocks of 16. The four pipelines compile the same
[inner loop](../../shaders/51_matrix_multiplication/51_matmul.glsl) with
independent choices for staging A and B.

| Variant | A reads | B reads | Shared bytes per group | Barriers per group |
|---|---|---|---:|---:|
| `direct` | Per output | Per output | 0 | 0 |
| `tile_a` | Per tile | Per output | 1,024 | 15 |
| `tile_b` | Per output | Per tile | 1,024 | 15 |
| `tile_both` | Per tile | Per tile | 2,048 | 15 |

With staging, all lanes rendezvous after loading the block and again
before overwriting it. The final block needs only the first barrier.
At the right edge, lanes with no output column can still supply A. At the
bottom edge, lanes with no output row can still supply B. They skip only
the multiply-adds and final store.

Use the direct median as the baseline at each shape. Compare `tile_a`
against `tile_both` to measure the incremental cost or benefit of staging
B with the barrier count fixed. Reverse the comparison axis using
`tile_b` against `tile_both`. The two single-operand variants also have
equal shared storage and, on complete tiles, equal request counts.

## Sizes and correctness

The [workload generator](../../src/experiments/matrix_multiplication_experiment.cpp)
selects all shapes that fit the requested total scratch budget. K stays at
128. The two rectangular shapes exercise both partial rows and columns.

| M × N | Minimum scratch in bytes | Useful FLOPs |
|---|---:|---:|
| 64 × 64 | 114,692 | 1,048,576 |
| 255 × 257 | 786,428 | 16,776,960 |
| 512 × 512 | 2,621,444 | 67,108,864 |
| 1023 × 1025 | 9,437,180 | 268,435,200 |
| 2048 × 2048 | 35,651,588 | 1,073,741,824 |
| 4096 × 4096 | 138,412,036 | 4,294,967,296 |

Scratch covers A, B, C, one unused workspace word and a staging buffer
large enough for the largest matrix. The 4 MiB native default covers the
first three shapes. A 32 MiB budget reproduces the first four, and the
256 MiB collection default covers all six. The largest dispatch uses
256 × 256 workgroups and writes a 64 MiB output. The CPU computes the
reference once per shape and reuses it across the four variants.

Separate deterministic streams generate A and B as signed multiples of
1/8 in [−1, 7/8]. Every partial sum is a multiple of 1/64 with scaled
magnitude at most 8,192. The CPU reference accumulates one complete row
at a time using ordinary FP32 multiply-add expressions. Both evaluation
paths remain exact for these inputs. Check every output word against the
reference after each measured dispatch, including partial tiles.

## Performance model

Let `P = M × N`, `Gx = ceil(N/16)` and `Gy = ceil(M/16)`.
Count source-level storage-buffer requests, including all writes.

- Reading A directly costs `P × K` words. Staging A costs `M × K × Gx`.
- Reading B directly costs `P × K` words. Staging B costs `N × K × Gy`.
- The estimated bytes are `D = 4 × (a_reads + b_reads + P)`.
  The useful work is `F = 2 × P × K` FLOPs.

For 512 × 512, the direct path requests 269,484,032 bytes. Staging both
operands reduces that estimate to 17,825,792 bytes, increasing the modeled
intensity from 0.249 to 3.765 FLOPs per requested byte. Given an assumed
bandwidth B in GB/s at the modeled interface and peak FP32 rate R in
GFLOP/s, the corresponding rate estimate is `min(R, B × F/D)`. Compare
with `F / (median_gpu_ms × 10⁶)` GFLOP/s.

At 4096 × 4096, the direct and fully staged paths request an estimated
17,246,978,048 and 1,140,850,688 bytes respectively. Compare 512, 2048
and 4096 per side to study scaling at constant request intensity and
full tile coverage. K remains 128, so doubling both dimensions quadruples
the arithmetic and output size while only doubling the input footprint.

Cache hits, broadcasts and compiler transformations can reduce actual
memory requests. Shared loads, barriers and address calculations also
cost time. A DRAM peak substituted for B gives a streaming scenario
that a cache-resident workload can exceed. Use the same-shape timing
ratios as the evidence for speedup. This study covers scalar FP32 with
one output per lane and a fixed K, without register blocking or tensor
instructions.

[Collection commands](README.md) · [Measured results](results.md)
