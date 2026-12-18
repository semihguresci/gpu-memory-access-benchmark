# Experiment 22 · Inclusive prefix sum

How does the number of items per thread affect the time to scan the entire array?
Larger blocks leave fewer totals for one workgroup to scan, but each local scan
needs more rounds of shared-memory communication. Compare all four variants
against `items_per_thread_1` on the same input.

## Workload and controls

Use a **64 MiB total scratch budget**, 3 warmups and 20 timed iterations per
variant. Keep the device, driver, build and input fixed. The input is
`x[i] = (17 * i + 23) % 251`. Each output includes the current element,
so `y[i] = sum(x[0..i])` with unsigned 32-bit wrapping.

The [host code](../../src/experiments/prefix_sum_scan_experiment.cpp) chooses the
largest multiple of 2,048 elements that fits both limits below. This gives
every variant whole blocks of `256 × I` elements for `I` items per thread.

- Input and output use `8N` bytes for `N` elements. The totals and prefix
  arrays each reserve `N / 256` words for the one-item case. One final scratch
  word brings the total to `8N + 8(N / 256) + 4` bytes.
- The largest dispatch uses `N / 256` workgroups and must fit both the device's
  X dimension limit and the experiment's cap of 65,535 workgroups.

At 64 MiB, **8,355,840 elements** use 67,107,844 of 67,108,864 budgeted bytes.
The table gives the expected dispatch geometry. Each of the first and last
dispatches uses `B = N / (256 × I)` workgroups.

| Variant | Elements per block | Blocks (B) | Chunks of block totals | Totals in last chunk |
|---|---:|---:|---:|---:|
| `items_per_thread_1` | 256 | 32,640 | 11 | 1,920 |
| `items_per_thread_2` | 512 | 16,320 | 6 | 960 |
| `items_per_thread_4` | 1,024 | 8,160 | 3 | 2,016 |
| `items_per_thread_8` | 2,048 | 4,080 | 2 | 1,008 |

## Three dispatches per iteration

1. **Scan each block.** The [scan shader](../../shaders/22_prefix_sum_scan/22_prefix_sum_scan_scan.comp)
   loads elements at offsets `lane + 256 × item`. Its 256 threads alternate
   between two shared arrays of 3,072 words each (24 KiB total), doubling
   the Hillis–Steele scan distance after each barrier. Each group writes
   local inclusive prefixes and its block total.
2. **Scan the block totals.** One workgroup runs the same shader on all `B`
   totals in order, in chunks of up to 3,072 totals (12 per thread). Each
   thread adds the running carry to its valid prefixes. Before reusing shared memory,
   all threads read the chunk's final local prefix, update their carry and
   synchronize. The group writes all `B` inclusive block prefixes and a single
   final sum to scratch. A partial last chunk uses only valid totals.
3. **Apply the offsets.** The [offset shader](../../shaders/22_prefix_sum_scan/22_prefix_sum_scan_add_offsets.comp)
   adds the preceding block's inclusive prefix to every local result. Block
   zero starts with a carry of zero.

GPU timestamps cover all three dispatches, both compute barriers and the final
host visibility barrier. Before every warmup and timed iteration the host fills
the output, totals and prefix arrays with `0xA5A5A5A5`. After each iteration,
require a finite, positive GPU time and compare every output, all `B` block
totals and all `B` block prefixes to exact CPU references. Host initialization
and validation run outside the GPU interval.

## Reproduce and compare

From the repository root, use a fresh Release build with the matching shaders.

```powershell
python scripts/run_experiment_data_collection.py --experiment 22_prefix_sum_scan --binary build-tests-vs/Release/gpu_memory_layout_experiments.exe --size 64M --iterations 20 --warmup 3
python scripts/generate_experiment_artifacts.py --experiment 22_prefix_sum_scan
python scripts/refresh_experiment_reports.py --experiment 22_prefix_sum_scan
```

Check for 80 passing timed rows in the [report](results.md). Compare
[median GPU time and logical throughput](results/tables/prefix_sum_scan_summary.csv)
(`1000N / gpu_ms` results per second). Divide the baseline median time by
each variant's median for [speedup](results/tables/prefix_sum_scan_relative.csv).
Use the [p95-to-median ratio](results/tables/prefix_sum_scan_stability.csv)
to check how much the slower iterations affect the comparison.

The estimated storage-buffer traffic in bytes is
`4 × [(2N + B) + (2B + 1) + (2N + 256(B − 1))]`, one term per dispatch.
The last term counts one offset load per thread outside block zero. Divide by
`gpu_ms × 10⁶` for estimated GB/s. Caches and broadcast can change physical
traffic. Interpret any speedup as a result for the full scan, since changing
`I` also changes the local scan depth, the number of serial chunks and the
offset traffic.
