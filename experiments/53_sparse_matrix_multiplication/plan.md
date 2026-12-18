# Sparse matrix multiplication and irregular reads

## Question

When consecutive sparse rows use overlapping neighborhoods, how much
does the physical placement of those neighbors matter? Compare the
same product with individual dense rows scattered, blocks of 16 rows
kept together, and all rows in logical order.

## Controlled comparison

The [compute shader](../../shaders/53_sparse_matrix_multiplication/53_csr_spmm.comp)
multiplies a sparse `N × N` matrix A in compressed sparse row (CSR) format
by a dense `N × 8` matrix B. A workgroup of 128 invocations computes
16 complete output rows. Each lane owns one scalar result. It reads two
CSR offsets and traverses the corresponding column and weight pairs.
Eight adjacent lanes consume the same pairs and gather eight FP32 features
from each selected row of B.

The [generator](../../src/experiments/sparse_matrix_multiplication_experiment.cpp)
assigns 2 to 14 distinct nonzeros per row. Consecutive pairs of rows have
16 entries in total. Logical column indices wrap around the diagonal,
using steps of 1, 3, 5 or 7. These overlapping neighborhoods create
opportunities to reuse B. The irregular row lengths also create lane
imbalance, which stays fixed across placements.

| Variant | Physical placement of B |
|---|---|
| `scattered_rows` | Shuffle individual rows, the baseline. |
| `blocked_rows` | Shuffle 16-row blocks, preserving order within each 512-byte block. |
| `local_rows` | Keep all rows in logical order. |

For a placement `p`, the host puts logical row `j` at `B_physical[p(j)]`
and replaces column index `j` in A by `p(j)`. Thus each lookup returns
the same value in the same summation order. All three placements use
the same shader, dispatch shape, CSR offsets, weights and output order.
The host computes the permutation outside GPU timing. Seed 5301 fixes
the placement shuffle and seed 5302 fixes B.

## Sizes and correctness

`problem_size` counts scalar outputs, `P = 8N`. Choose the largest power
of two N from 256 through 524,288 that fits the total scratch budget.
Include each of N = 4,096, 32,768 and 131,072 when it falls below that
maximum. The cap limits CPU reference work and keeps the dispatch
within 32,768 groups.

CSR occupies `17N + 1` words, B and the output each take `8N`, and the
reusable staging buffer matches CSR. With the unused workspace word, the
total is `4 × (50N + 3)` bytes. The minimum is 51,212 bytes.

At the 128 MiB collection default, the four cases produce 32,768,
262,144, 1,048,576 and 4,194,304 scalar outputs. The third case repeats
the previous 32 MiB maximum. Run 3 warmups and 20 timed samples for
each size and placement, giving 240 timed samples in total.

The CPU multiplies the original logical inputs using integer numerators.
Weights are integers 1 through 7 divided by 8. B contains integers 1
through 4,096 divided by 1,024. The largest possible numerator for any
partial sum is `14 × 7 × 4096 = 401408` with denominator 8,192. Every
partial result is exactly representable in FP32. Every measured dispatch
must match all P reference words bit for bit, including wraparound rows.

## Performance model

Let `Z = 8N` be the nonzero count. Compute `F = 2 × 8 × Z` useful FLOPs,
counting a multiply-add as two. Estimate storage-buffer requests as
`D = 4 × (3P + 3 × 8 × Z)` bytes. Each output requests two offsets and
one store. Each multiply-add reads a column, a weight and one feature.
The request intensity is `F/D = 4/27` FLOPs per byte in every variant.

For a peak FP32 rate R in GFLOP/s and bandwidth W in GB/s, the streaming
estimate is `min(R, W × 4/27)` GFLOP/s. Perfect reuse would reduce bytes
to the unique CSR, B and output footprint `4 × (33N + 1)` for a cold
start. Substitute that footprint for D to examine the difference. Cache
hits and broadcasts can reduce physical traffic, while partially used
memory transactions can raise it. Neither estimate measures DRAM bytes.

Compare median GPU times at matching N and compute observed GFLOP/s as
`F / (median_gpu_ms × 10⁶)`. How much of the gain from full ordering does
blocking recover? If a layout saves time, divide its one-time preparation
cost by the per-product saving to estimate the reuse needed to break even.
These results describe a banded synthetic matrix with eight dense features.
Other sparsity patterns can change both locality and load balance.

[Collection commands](README.md) · [Measured results](results.md)
