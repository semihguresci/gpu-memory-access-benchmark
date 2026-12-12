# Advanced Investigation 13 · Pointer-chase chain scaling

## Question

How much dispatch time does a GPU spend per requested pointer-table load when the same 64 requests are divided among 1, 2, 4, 8 or 16 chains?

## Work and address mapping

The shader specializes the number of chains C at pipeline creation. Each invocation holds C scalar addresses, advances all chains once per loop step and performs 64/C steps. It combines every final address with the invocation ID and writes a single 32-bit result.

| Chains | Steps per chain | Initial requests | Load-dependent requests |
|---:|---:|---:|---:|
| 1 | 64 | 1 | 63 |
| 2 | 32 | 2 | 62 |
| 4 | 16 | 4 | 60 |
| 8 | 8 | 8 | 56 |
| 16 | 4 | 16 | 48 |

Each chain begins at a computed address. Only subsequent requests depend on a loaded pointer. To scatter first requests across consecutive invocations, all variants use the same bijective permutation of starting IDs.

1. Split a logical ID into a block of 256 and its low byte. XOR the low byte with the block index and multiply by the odd constant 73 modulo 256. Both operations permute the low byte within that block.
2. Rotate the block index by an offset derived from the resulting low byte. For each low byte this is a cyclic permutation of the blocks, including when the block count is not a power of two.
3. Translate the permuted ID by the chain offset modulo the table size. Compute the offset using the low 32 bits of the chain number times the recorded stride, then reduce it before adding it to the ID.

Every chain visits every table position once across the dispatch at each step. The device-local table is a seeded Fisher–Yates permutation shared by every variant at a given size. Its cycles may be shorter than a chain. A cycle can therefore revisit positions within one invocation.

## Execution and validation

- At a 32 MiB scratch budget, sweep 64 Ki to 2 Mi table entries. Additional sizes depend on the budget and dispatch limit. The table, result and two staging buffers each use one word per maximum-size invocation.
- Before every dispatch, upload the bitwise complement of each expected output. Abort immediately on failed uploads, refills, dispatches or readbacks.
- Time the dispatch using GPU timestamps. Transfers and CPU validation occur outside that interval. Compare every result after readback to a CPU walk and record a checksum for each measured iteration.
- Record chain count, steps, initial and dependent request counts, address mapping, stride, placement and requested bytes alongside the timing.

## Metrics and limitations

For N invocations, report aggregate nanoseconds per requested table load as `GPU ms × 1e6 / (64 × N)` and requests/s as `64 × N / GPU seconds`. The estimated byte rate counts 64 four-byte requests and one four-byte result per invocation. Neither rate measures physical DRAM traffic.

Chain count changes dependency depth, live addresses, starting-address calculations and final mixing work. Cache reuse, compiler scheduling and occupancy can also change. The timing ratios describe the combined effects. Hardware counters and separate controls would be needed to isolate memory-level parallelism or individual load latency.

## Outputs

The summary, per-load table, chain ratios, stability table, checksums and charts appear under `results/`. The report records hardware, configuration and limitations in [results.md](results.md).
