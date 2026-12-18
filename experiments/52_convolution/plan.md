# Convolution with a shared tile and its halo

## Question

Computing 16 × 16 outputs with a 3 × 3 filter requires an 18 × 18
footprint. The outer ring of 68 samples is the halo. Is it cheaper to
fetch this ring once as a group or to let each boundary lane read its
missing neighbors directly?

## Work and controls

Each lane computes one output of a single-channel, row-major FP32 image.
The [shader](../../shaders/52_convolution/52_convolution.glsl) subtracts
each centered kernel offset from the output coordinate and clamps to the
nearest image edge. The asymmetric kernel has unit sum. Reversing the
direction of the offsets changes its result.

```text
         [  3  -2   5 ]
1 / 16 × [  1   8   4 ]
         [ -3   6  -6 ]
```

Every valid output performs nine fused multiply-adds in the same order
and writes one FP32 value. Workgroups always contain 16 × 16 lanes.

| Variant | Cooperative loads per group | Shared bytes | Remaining reads per complete group |
|---|---:|---:|---:|
| `direct` | 0 | 0 | 2,304 |
| `tile_interior` | 256 | 1,024 | 188 |
| `tile_halo` | 324 | 1,296 | 0 |

The baseline reads all nine taps directly. The interior variant stages
one pixel per lane and falls back to the source buffer whenever an offset
leaves the local tile. With the full halo, 68 lanes load a second pixel.
Both staged paths use one workgroup barrier, then discard lanes outside
the output rectangle. Every tile is fully loaded with clamping, including
partial tiles. No invocation exits before the barrier.

Compare each path with `direct` at fixed dimensions. Compare
`tile_interior` with `tile_halo` to study cooperative halo loading while
holding the barrier count fixed. This change also removes conditional
fallback addressing and increases shared storage by 272 bytes per group.

## Sizes and correctness

The [workload generator](../../src/experiments/convolution_experiment.cpp)
sweeps up to six images. The 511 × 513 and 1919 × 1081 cases test
incomplete groups in both dimensions. The two largest images use full
groups, keeping halo overhead per output fixed as the footprint grows.

| Width × height | Minimum scratch in bytes | Useful FLOPs |
|---|---:|---:|
| 128 × 128 | 196,616 | 294,912 |
| 511 × 513 | 3,145,724 | 4,718,574 |
| 1024 × 1024 | 12,582,920 | 18,874,368 |
| 1919 × 1081 | 24,893,276 | 37,339,902 |
| 3840 × 2160 | 99,532,808 | 149,299,200 |
| 4096 × 4096 | 201,326,600 | 301,989,888 |

Scratch covers input, output, one reusable staging buffer and two unused
single-word bindings. The 4 MiB native default covers the first two
images. A 32 MiB budget reproduces the first four, and the 256 MiB
collection default covers all six. At 4096 × 4096, the input, output
and staging buffer each occupy 64 MiB.

Each deterministic pixel is an integer from 0 to 4,095 divided by 4,096.
The CPU iterates the input neighborhood in raster order and reverses the
coefficient array. All partial sums are exact multiples of 1/65,536 with
scaled magnitude bounded by `38 × 4095`. This allows bitwise comparison
despite the opposite accumulation orders. Check every pixel after each
measured dispatch, including corners, image edges and tile boundaries.

## Accounting for overlapping reads

For width W and height H, define `P = W × H` and
`G = ceil(W/16) × ceil(H/16)`. Let
`L(s) = 3s − ceil(s/16) − floor(s/16)`. In one dimension each coordinate
has three taps. Local coordinate 0 loses one tap to the preceding tile,
and 15 loses one to the next tile. Multiplying the two one-dimensional
counts gives the number of taps served by the interior tile.

| Variant | Estimated source-buffer reads |
|---|---|
| `direct` | `9P` |
| `tile_interior` | `256G + 9P − L(W) × L(H)` |
| `tile_halo` | `324G` |

Add P writes, multiply by four bytes and call this estimate D. It includes
repeated clamped loads and overlapping halos between groups. Coefficients
are shader constants. For 1024 × 1024, D is 41,943,040 bytes for direct
access, 11,468,800 for interior staging and 9,502,720 for the full halo.
At 4096 × 4096, all three estimates scale by 16, giving 671,088,640,
183,500,800 and 152,043,520 bytes respectively. Compare the time per
pixel across these sizes to check whether the same variant leads as the
working set grows.

Given a bandwidth assumption B in GB/s at this interface and FP32 peak
R in GFLOP/s, the modeled pixel rate in billions per second is
`min(B × P/D, R/18)`. Compare with `P / (median_gpu_ms × 10⁶)`.
These counts describe shader requests. Caches can absorb repeated
requests, so inserting peak DRAM bandwidth gives a conditional streaming
estimate. GPU timestamps alone cannot attribute a difference to cache
hits, shared-memory conflicts or occupancy. The results apply to this
kernel, tile shape and boundary rule.

[Collection commands](README.md) · [Measured results](results.md)
