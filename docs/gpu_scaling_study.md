# When four times the data takes ten times as long

*How 12 Vulkan experiments scaled on an RTX 2080 SUPER*

A simulation step with randomly scattered data took 233.3 microseconds for 262,144 particles. Quadruple the population and a simple prediction gives 933 microseconds. The GPU took **2,310 microseconds**. Moving the same particles into spatial order brought the larger step down to **371 microseconds**.

Were there more neighbors to check? On average, each particle actually had slightly fewer candidates on the larger grid. What changed was how much time the GPU spent processing each one.

### Abstract

We compared archived measurements with a larger run of twelve GPU algorithms, increasing their maximum item counts by roughly 2× to 16×. Nine experiments repeated the previous size in the expanded run. We measured both sizes again for the remaining three. We could then compare both sizes using one executable and shader bundle.

**Throughput changed by less than 5% in 36 of the 43 variants.** These include multiple versions of the same kernel. Scalar vector addition lost 0.54% of its throughput when the input doubled. Tiled matrix multiplication gained 3.09% with 16× the outputs. The scattered particle simulation lost 59.60%, while the spatially ordered version lost 1.17%. **The advantage of spatial order grew because scattered access became more expensive.**

![Two bars per particle layout show the cost per item at 262,144 and 1,048,576 particles. Only the scattered layout exceeds two nanoseconds per particle.](gpu_scaling/particles.svg)

*Figure 1. Median GPU time divided by particle count in the expanded run. This whole-grid average includes the benefit of parallel execution. Both sizes use four particles per cell on average.*

---

## What the two runs measured

Every selected implementation took longer on its larger dataset. The useful question is how much work the GPU finishes in each second of that time. First consider the exact comparison a developer would see after replacing the old benchmark datasets.

**Table 1. Archived and expanded endpoints.** Each row follows one implementation across both runs. Times are medians in microseconds (µs). The last column divides the new time by the old time. Experiment IDs match the repository. The appendix reports every variant, including slower ones.

| ID and implementation | Old items | New items | Old µs | New µs | Time |
|---|---:|---:|---:|---:|---:|
| 49 Vector add, scalar | 8,388,604 | 16,776,960 | 223.15 | 468.69 | 2.10× |
| 50 SAXPY, scalar | 8,388,604 | 16,776,960 | 223.18 | 473.58 | 2.12× |
| 33 Transpose, tiled | 4,194,304 | 16,777,216 | 1,847.81 | 7,348.11 | 3.98× |
| 51 Matmul, both | 1,048,575 | 16,777,216 | 224.34 | 3,484.80 | 15.53× |
| 21 Reduction, tree | 4,194,303 | 16,777,215 | 142.34 | 551.55 | 3.88× |
| 22 Scan, 8 per lane | 786,432 | 8,355,840 | 607.90 | 6,026.10 | 9.91× |
| 23 Hot bin, shared | 8,388,352 | 16,776,960 | 9,622.27 | 18,990.24 | 1.97× |
| 52 Filter, halo | 2,074,439 | 16,777,216 | 76.85 | 661.81 | 8.61× |
| 34 Radix, 4 bits | 4,194,304 | 8,388,608 | 91,081.22 | 161,334.75 | 1.77× |
| 53 Sparse, local | 1,048,576 | 4,194,304 | 87.15 | 378.43 | 4.34× |
| 54 Particles, ordered | 262,144 | 1,048,576 | 91.38 | 370.99 | 4.06× |
| 55 Inference, fused | 74,884 | 299,579 | 812.90 | 3,321.81 | 4.09× |

An item is one output for vector operations and matrix products, one entry for transpose, an input for reduction or histogram, a prefix for scan, a pixel for convolution, a key for sort, a particle for simulation or an example for inference. The SAXPY row uses one update. The fused inference row uses packed FP16 weights. The histogram row uses a nominal 90% hot bin.

### Experimental design

All measurements used the same NVIDIA GeForce RTX 2080 SUPER, driver 610.88 and Vulkan 1.4.341. The archived runs from 8 November, 12 December and 18 December 2026 contained **920 timings across 110 cases**. IDs 49 to 55 used three warmups and ten timed iterations. The other five used two warmups and five timed iterations.

On 18 December the expanded suite used three warmups and twenty timed iterations per case, giving **2,960 timings across 148 cases**. One case is one size and one implementation, including its input distribution or arithmetic depth. Scratch budgets ranged from 64 to 256 MiB in the expanded run. We checked the recorded results against the raw samples. All recorded correctness checks passed.

---

## How to separate size from run history

For a job of **N** items with median GPU time **T**, throughput is **N / T**. If the dataset grows by a factor of four and the time grows by five, throughput becomes 4 / 5 of its former value, a 20% loss. At a fixed size, we calculate speedup separately by dividing baseline time by candidate time.

**Historical** compares the new maximum with the archived maximum. **Matched** measures both sizes with the expanded build. For nine experiments we used the two medians in the same sweep. For transpose, prefix scan and histogram we added four fresh launches per experiment in small, large, large, small order. Each launch had two warmups and five timed iterations per variant. We pooled ten timings per size for these comparisons and kept the 280 extra measurements separate from Table 1.

![Paired markers compare the historical and matched changes in throughput for twelve implementations. For 4-bit radix sort the estimate changes from a 12.91% gain to a 0.66% loss.](gpu_scaling/rates.svg)

*Figure 2. Throughput change from the smaller to the larger size for the paths in Table 1. A point to the right of zero indicates more items per second. The separation between markers shows the sensitivity of the result to the choice of runs.*

### The choice of reference can reverse a result

For 4-bit radix sort, the smaller job took 91.08 ms in the archive and 80.13 ms when repeated. Both calculations use the same 161.33 ms result for twice as many keys. Switching the reference alone turns an apparent **12.91% gain into a 0.66% loss**. The second estimate is more informative about size because it removes the timing difference already present at the same key count.

---

## What happens when access stays regular?

### 49 / Vector addition

Adding two FP32 arrays requires two four-byte reads and one four-byte write per sum. The scalar shader took 223.15 µs in the archive. Repeating that size took 233.07 µs. Doubling the vector length took 468.69 µs. The historical comparison suggests a 4.78% loss in throughput. Using the repeated size shrinks the loss to 0.54%.

The scalar kernel moved 431.9 and 429.5 GB/s of useful payload at the matched sizes. Counting 12 bytes per sum gives these rates. A GPU memory controller can see a different byte count. Assigning four consecutive sums to each invocation took 494.32 µs at the larger size, about 5.5% longer than scalar execution.

### 50 / SAXPY

SAXPY computes a scaled vector plus another vector. The scalar implementation went from 223.18 to 473.58 µs historically. The repeated smaller job took 238.61 µs, so doubling the input **raised throughput by 0.77%** in the expanded sweep.

At the larger size, one, four and sixteen dependent multiply-adds took 473.58, 471.73 and 472.18 µs respectively. Only the first computes ordinary SAXPY. The longer recurrences keep payload constant while changing arithmetic and dependency depth. Their similar timings are consistent with spare arithmetic capacity while data moves. These measurements cannot establish which hardware resource limited execution.

### 33 / Matrix transpose

Doubling each matrix dimension from 2,048 to 4,096 quadrupled the entry count. The naïve kernel went from 3.182 to 13.517 ms. Adjacent invocations read adjacent entries but write one row apart. The distance between their stores grew from 8 to 16 KiB.

A 16 × 16 shared tile lets the group exchange entries before writing consecutive addresses. The tiled path went from 1.848 to 7.348 ms, raising its advantage over naïve transpose from 1.72× to 1.84×. A row-major copy took 7.341 ms at the larger size. Padding the tile from 16 to 17 columns changed its median by just 0.112 µs. The separate size checks gave the tiled path 1.23% more entries per second and the naïve path 2.02% fewer.

---

## The cost of staging data

### 51 / Dense matrix multiplication

The output grew from 1,023 × 1,025 to 4,096 × 4,096. Every dot product still had 128 terms. That gives 256 useful floating-point operations per output, counting a multiply-add as two. The operation count grew by about 16×, just like the output count. Scaling all three matrix dimensions would give a different experiment.

| Operand staged in shared memory | Old µs | Repeated µs | Large µs | Large B/output |
|---|---:|---:|---:|---:|
| Neither | 351.12 | 351.07 | 5,407.01 | 1,028 |
| A only | 222.29 | 222.19 | 3,403.66 | 548 |
| B only | 373.18 | 373.33 | 5,861.79 | 548 |
| Both | 224.34 | 224.53 | 3,484.80 | 68 |

*Table 2. Staging means loading an operand tile once for reuse within a workgroup. The last column counts requested bytes per output in the larger job, excluding shared-memory accesses.*

Staging both operands gained 3.09% in matched output rate. Staging A alone was fastest at both endpoints. The single-operand variants use the same 1 KiB of shared storage and 15 barriers per group. Adjacent columns need the same A value and consecutive B values. Those access patterns give hardware different reuse opportunities. The large timing gap despite equal request counts makes them a useful pair for hardware profiling.

### 52 / Convolution

Direct 3 × 3 filtering beat shared tiles at all six sizes. At 4,096 × 4,096, the full halo loaded a border around each tile and cut estimated requests from 40 to 9.06 bytes per pixel. It took **661.81 µs** against **414.43 µs** for direct filtering. Staging work and synchronization have costs even when a request model predicts savings.

The halo's historical throughput fell 6.09%. Repeating the 1,919 × 1,081 image gave 88.00 µs instead of 76.85 µs, changing the estimate to a 7.54% gain. A cleaner shape comparison uses 1,024 and 4,096 pixels per side, both divisible by 16. The halo then processed 25.50 and 25.35 billion pixels/s, a drop of only 0.59%. Figure 3 shows why we also inspected the timing sequence for the rectangular image.

---

## When many threads need the same answer

### 21 / Parallel reduction

The job sums an array into a single counter. The direct implementation sends every input to one global atomic addition. The tree implementation reduces each group of 256 inputs locally before issuing one update. At 16,777,215 inputs, this reduces global additions to 65,536.

Yet the tree's advantage rose only from 1.032× in the archive to 1.035× at the large size. Quadrupling the input increased throughput by 3.05% for the direct kernel and 3.97% for the tree in the matched sweep. Both still read the entire input. The tree adds eight reduction levels and synchronization. Counting the eliminated atomics alone greatly overstates the achievable time saving.

### 22 / Inclusive prefix sum

Every output depends on all preceding inputs. The earlier implementation could scan up to 3,072 block totals at once. The new implementation carries a running prefix across chunks of that size while retaining 24 KiB of shared memory. The old and new endpoints differ in both scale and implementation.

With eight items per thread, the array grew 10.625× and historical time grew 9.91×. Running the new code at both sizes confirmed a **7.46% throughput gain**. The two size orders gave 7.36% and 7.50%. At the large size the four-item variant led at 6.009 ms, just ahead of eight at 6.026 ms. More items per thread reduce the number of block totals while deepening each local scan.

### 23 / Histogram

For a fixed 256-bin histogram, how often threads target the same counter mattered much more than doubling the input.

| Input distribution | Old speedup | New speedup | Large global ms | Large shared ms |
|---|---:|---:|---:|---:|
| Uniform | 1.83× | 1.80× | 204.77 | 113.59 |
| 75% directed to eight bins | 4.33× | 4.35× | 239.91 | 55.10 |
| 90% directed to one bin | 24.70× | 25.11× | 476.76 | 18.99 |

*Table 3. Speedup divides global-atomic time by shared-histogram time at each size.*

Each group combines repeated values before updating the global bins. The larger hot-bin workload needed about 1.66 million such updates, versus 10.61 million for uniform input. The 25.11× figure compares implementations at one size. The hot-bin shared kernel's rate rose 1.34% historically and 0.54% in the matched checks. All six matched changes were within 0.55% of zero.

---

## The cost of sorting and gathering

### 34 / Radix sort

At 8,388,608 unsigned keys the 4-bit variant completed eight passes in 161.33 ms. The 8-bit variant completed four passes in 460.66 ms. The narrower radix won at both endpoints. The matched throughput changes were small, down 0.66% for 4-bit and up 0.41% for 8-bit.

How can half as many passes take 2.86× as long? Each pass counts digits, scans the counts and scatters keys. The scan assigns one lane per digit to walk the counts for all 32,768 blocks. Moving from 16 to 256 possible digits increases the total number of block counts visited over the whole sort by **8×**, even after halving the pass count. Stage timings would be needed to isolate the contribution of the scan. Validation compared sorted unsigned keys. Equal keys carry no payload, so this test cannot assess stability for key-value pairs.

The five archived 4-bit times for the smaller case ranged from 88.74 to 118.54 ms. Their 95th percentile was 1.28× the median. At the repeated size, the same ratio was 1.006×. The wide range in the older data is a reason to keep the historical estimate separate.

### 53 / Sparse matrix multiplication

The sparse matrix grew from 131,072 to 524,288 rows. Both sizes average eight nonzeros per row and produce eight scalar outputs per row. The experiment changes the physical order of the dense input rows, remapping the sparse column indices so each dot product still reads the same values in the same order.

| Dense row placement | Old µs | Repeated µs | Large µs | Matched rate change |
|---|---:|---:|---:|---:|
| Scattered | 109.42 | 109.68 | 453.58 | -3.28% |
| Groups of 16 | 89.20 | 89.76 | 390.26 | -8.00% |
| Logical order | 87.15 | 87.71 | 378.43 | -7.29% |

*Table 4. The layout conversion precedes timing. Each placement uses the same compute shader.*

Logical order stayed fastest, but its advantage over scattering slipped from 1.25× at the repeated size to 1.20× at the maximum. All three placements lost throughput. A larger matrix gives the kernel more rows to gather from while the arithmetic per output stays fixed. Cache counters would help test whether that larger address range explains the change.

---

## Which gains survive a larger workload?

### 54 / Particle simulation

The grid grew from 256 to 512 cells per side. Each particle visits its own cell and up to eight adjacent cells. The number of candidates checked per particle fell from 35.06 to 34.66, while accepted interactions rose slightly from 11.02 to 11.13. Every layout at the large size examined the same 36,341,310 candidates.

| Layout | Old µs | Repeated µs | Large µs | Matched rate change |
|---|---:|---:|---:|---:|
| Scattered particles | 233.76 | 233.30 | 2,309.73 | -59.60% |
| Grouped within cells | 154.00 | 153.95 | 726.86 | -15.28% |
| Cells in spatial order | 91.38 | 91.66 | 370.99 | -1.17% |

*Table 5. All three paths use the same neighbor search and update one fixed snapshot.*

With spatial order, the large step took 4.05× as long for 4× the particles. With scattering it took 9.90× as long. As a result, the advantage of ordering rose from **2.55× to 6.23×** in the matched sweep. Grouping by cell recovered part of that gain even with the cells still shuffled. This experiment isolates placement at each size. It cannot distinguish cache misses from other costs of gathering scattered data.

The practical limit is easy to calculate. Spatial order saved **1.94 ms per large step** relative to scattering. A system that reorders every frame has that much time to spend on additional preparation before the benefit disappears. Compared with grouping alone, the extra budget falls to **0.36 ms**. The benchmark excludes both preparation costs.

### 55 / Neural network inference

The synthetic network held its 32 inputs, 32 hidden units and 16 outputs constant. Batch size rose from 74,884 to 299,579. With packed FP16 weights and fused activation, throughput slipped from 91.32 to 90.19 million examples/s in the matched sweep. The batch took about four times as long to process.

Packing and fusion are separate changes. Holding the activation separate, packed weights reduced large-batch time from 6.963 to 3.504 ms, a 1.99× speedup. Fusing the activation removed a dispatch and a hidden-buffer read and write, bringing time to 3.322 ms, a further 1.055× speedup. The shader unpacks weights and accumulates in FP32. These results concern storage and execution of a fixed synthetic model. The synthetic weights are exactly representable in both formats. Accuracy with trained weights remains an open question.

---

## Why the order of samples matters

A median can conceal a change during measurement. At 1,919 × 1,081 pixels the convolution variant that stages only the tile interior took about 69 µs in the first eleven timed iterations and 80 µs in the last nine. The median was 69.20 µs and the 95th percentile was 80.80 µs.

![GPU time for the first eleven samples is between 68.45 and 69.22 microseconds. The remaining nine range from 79.94 to 80.80 microseconds.](gpu_scaling/convolution.svg)

*Figure 3. Samples in execution order from the expanded sweep. The change occurred within the interior-tile variant. The trace cannot establish why the separate full-halo timings also differed between runs.*

### Measurement boundaries

The benchmark uses [Vulkan timestamp queries](https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html) around recorded GPU work. IDs 49 to 55 omit host transfers and CPU validation. Reduction includes its counter reset. Transpose, scan, histogram and radix sort use host-visible buffers and include the final visibility dependency. Comparisons across unrelated kernels would mix memory placements and timing boundaries.

The [Roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) relates computational work to the traffic at a chosen memory boundary. Our byte estimates count logical payload or shader requests as specified in each experiment. No hardware counters measured DRAM traffic, cache hits, stalls, clock rates or temperature. Explanations involving them remain hypotheses.

### Conclusion

If a speedup grows, check both timings before crediting the optimization. For particles, the scattered baseline slowed sharply per item. For matrix tiling, shared histograms and activation fusion, the relative gains changed little. Larger inputs made those kernels longer to run without making their optimizations proportionally more valuable.

This is a descriptive study on one GPU. Consecutive timings can be correlated. The reported percentiles describe observed variation and cannot establish statistical significance. A follow-up should alternate layouts across independent runs, record clocks and memory counters, and include the cost of preparing each layout.

---

## Appendix A / Vectors, matrices and sums

**Old and new** are the historical endpoints from Table 1. **Small and large** use one build at both sizes. For IDs 33, 22 and 23 these are separate size checks. Elsewhere the large column repeats the new column by design. **Rate Δ** gives the matched percentage change in items per second. Positive values mean higher throughput. All times are medians.

| ID and variant | Old µs | New µs | Small µs | Large µs | Rate Δ |
|---|---:|---:|---:|---:|---:|
| 49 Scalar | 223.15 | 468.69 | 233.07 | 468.69 | -0.54% |
| 49 Four-wide | 247.78 | 494.32 | 248.80 | 494.32 | +0.66% |
| 50 Scalar, R = 1 | 223.18 | 473.58 | 238.61 | 473.58 | +0.77% |
| 50 Four-wide, R = 1 | 248.91 | 495.63 | 250.06 | 495.63 | +0.91% |
| 50 Scalar, R = 4 | 237.07 | 471.73 | 239.17 | 471.73 | +1.40% |
| 50 Four-wide, R = 4 | 250.16 | 494.46 | 249.71 | 494.46 | +1.00% |
| 50 Scalar, R = 16 | 237.15 | 472.18 | 237.41 | 472.18 | +0.56% |
| 50 Four-wide, R = 16 | 248.62 | 494.88 | 248.74 | 494.88 | +0.52% |
| 33 Row copy | 1,867.78 | 7,341.18 | 1,871.07 | 7,336.42 | +2.02% |
| 33 Naïve transpose | 3,182.14 | 13,517.38 | 3,197.23 | 13,052.06 | -2.02% |
| 33 Tiled transpose | 1,847.81 | 7,348.11 | 1,852.64 | 7,320.83 | +1.23% |
| 33 Tiled, padded | 1,849.82 | 7,348.22 | 1,853.12 | 7,322.67 | +1.23% |
| 51 Direct | 351.12 | 5,407.01 | 351.07 | 5,407.01 | +3.89% |
| 51 Stage A | 222.29 | 3,403.66 | 222.19 | 3,403.66 | +4.45% |
| 51 Stage B | 373.18 | 5,861.79 | 373.33 | 5,861.79 | +1.90% |
| 51 Stage both | 224.34 | 3,484.80 | 224.53 | 3,484.80 | +3.09% |
| 21 Global atomic | 146.85 | 570.67 | 147.02 | 570.67 | +3.05% |
| 21 Shared tree | 142.34 | 551.55 | 143.36 | 551.55 | +3.97% |
| 22 1 per lane | 586.43 | 6,158.40 | 587.20 | 6,162.74 | +1.24% |
| 22 2 per lane | 582.75 | 6,048.80 | 582.18 | 6,052.21 | +2.20% |
| 22 4 per lane | 584.22 | 6,008.83 | 588.61 | 6,008.29 | +4.09% |
| 22 8 per lane | 607.90 | 6,026.10 | 609.47 | 6,025.89 | +7.46% |

*Table A1. Median GPU time per operation, in microseconds. R is the number of dependent updates in SAXPY. The row copy has different semantics from transpose and serves as a timing reference only.*

---

## Appendix B / Histograms through inference

Old and new use the original exports. Small and large are the matched times in microseconds. The histogram rows compare two algorithms on three input distributions. Each row tracks a single implementation as the dataset grows.

| ID and variant | Old µs | New µs | Small µs | Large µs | Rate Δ |
|---|---:|---:|---:|---:|---:|
| 23 Global, uniform | 106,233.73 | 204,766.77 | 98,849.39 | 197,489.17 | +0.11% |
| 23 Shared, uniform | 58,059.42 | 113,593.73 | 55,514.34 | 111,092.26 | -0.06% |
| 23 Global, hot bin | 237,686.43 | 476,756.62 | 230,281.17 | 459,801.90 | +0.17% |
| 23 Shared, hot bin | 9,622.27 | 18,990.24 | 9,536.54 | 18,970.46 | +0.54% |
| 23 Global, hot set | 121,512.03 | 239,906.48 | 119,844.70 | 239,662.53 | +0.01% |
| 23 Shared, hot set | 28,069.18 | 55,097.46 | 27,520.53 | 55,166.37 | -0.23% |
| 52 Direct | 49.25 | 414.43 | 49.28 | 414.43 | -3.83% |
| 52 Tile interior | 68.94 | 640.19 | 69.20 | 640.19 | -12.58% |
| 52 Tile and halo | 76.85 | 661.81 | 88.00 | 661.81 | +7.54% |
| 34 8 bits, 4 passes | 240,314.72 | 460,662.43 | 231,265.82 | 460,662.43 | +0.41% |
| 34 4 bits, 8 passes | 91,081.22 | 161,334.75 | 80,131.14 | 161,334.75 | -0.66% |
| 53 Scattered rows | 109.42 | 453.58 | 109.68 | 453.58 | -3.28% |
| 53 16-row blocks | 89.20 | 390.26 | 89.76 | 390.26 | -8.00% |
| 53 Local rows | 87.15 | 378.43 | 87.71 | 378.43 | -7.29% |
| 54 Scattered particles | 233.76 | 2,309.73 | 233.30 | 2,309.73 | -59.60% |
| 54 Grouped cells | 154.00 | 726.86 | 153.95 | 726.86 | -15.28% |
| 54 Spatial order | 91.38 | 370.99 | 91.66 | 370.99 | -1.17% |
| 55 FP32 separate | 1,714.72 | 6,962.99 | 1,713.25 | 6,962.99 | -1.57% |
| 55 FP32 fused | 1,656.40 | 6,781.04 | 1,669.17 | 6,781.04 | -1.52% |
| 55 FP16 separate | 857.39 | 3,503.73 | 864.14 | 3,503.73 | -1.33% |
| 55 FP16 fused | 812.90 | 3,321.81 | 820.03 | 3,321.81 | -1.24% |

*Table A2. The matched rate compares large with small. Inference times refer to a complete batch.*

### Data and reproducibility

The [dataset guide](algorithm_experiments.md) records the configurations and the [comparison CSV](gpu_scaling/comparison.csv) contains sample counts, median and p95 times, rates, speedups and the two size-order checks. The [analysis script](gpu_scaling/compare.py) verifies the archived exports against their recorded hashes and recomputes the statistics. The [study notes](gpu_scaling/README.md) give the commands and file layout.

The earlier transpose, reduction, scan and sort results used the November measurement revision. The other archives and the expanded run use the December revision. Matching an implementation name across revisions does not guarantee identical machine code.
