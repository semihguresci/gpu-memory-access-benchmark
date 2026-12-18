# When does a faster GPU layout pay for itself?

*Three particle counts, twelve Vulkan experiments and the cost of moving the data*

An ordered particle update ran **9.90× faster** than a scattered one on our largest grid. The GPU saved about 13 milliseconds per step. Preparing the ordered input on the CPU took 110 milliseconds. For a single step, keeping the slower layout would have finished sooner.

Increasing the dataset also changed the answer to a statistical question. In twelve randomized blocks, the advantage of ordering rose each time we quadrupled the particle count. On the last increase, the ordered implementation itself lost throughput. Its advantage grew because the scattered version slowed down even more.

## How much work fits inside the timer?

The [original article](gpu_scaling_study.md) compared useful work per second. It reported a 59.6% throughput loss for scattered particles when the count went from 262,144 to 1,048,576. The same change cost the ordered layout only 1.2% in that sweep. Those figures described what happened during one set of runs. A small change, an uncertain change and evidence of no meaningful change are three different conclusions.

We ran two follow-ups on the same GeForce RTX 2080 SUPER, driver 610.88 and Vulkan 1.4.341. The first repeated both endpoints across all 12 algorithms, varied the execution order and measured preparation, transfer and checking costs. The second started from fresh measurements, added 4,194,304 particles and randomized size order to test the size effect. The two datasets stay separate.

## Does a larger dataset reveal a statistically significant effect?

For this particle simulation, yes. It matters **which performance measure changes**. Quadrupling the count a second time reduced throughput for both layouts. The scattered layout lost more. That increased the speedup of spatial order even though the ordered kernel also became less efficient per particle.

![Time per particle rises from 0.89 to 3.49 ns for scattering, while the spatial layout stays near 0.35 ns. The paired median speedup rises from 2.55 to 6.88 to 9.90 times.](gpu_scaling/particle_blocks.svg)

*Figure 1. Each point is one launch, summarized from four measured iterations. Horizontal bars mark medians over twelve launches per size. The right panel takes the ratio within each process before finding the median. Dividing the two medians in the left panel can give a different answer.*

| Particles | Scattered GPU ms | Grouped GPU ms | Spatial GPU ms | Spatial speedup | Spatial preparation |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.234 | 0.154 | 0.092 | 2.55× | 2.06 ms |
| 1,048,576 | 2.320 | 0.697 | 0.338 | 6.88× | 18.56 ms |
| 4,194,304 | 14.617 | 2.461 | 1.452 | 9.90× | 110.30 ms |

*Table 1. Medians from the randomized particle study. Grouped cells stay internally contiguous with cells shuffled. Spatial order also places nearby cells together. The final column measures one CPU conversion from scattered state into preallocated storage.*

An input four times larger does not give us four times as many independent observations. It changes the workload. To test repeatability, we collected **12 blocks of three fresh processes**, randomly permuting the three sizes in each block. The layout order stayed fixed within each block and reversed in alternate blocks. One warmup preceded four timed steps per layout. All **432 measured steps** passed a bitwise check against the CPU calculation. The statistical unit was the block. Four successive timings gave one process median.

We fixed [six comparisons](gpu_scaling/particle_design.md) before running these blocks. The table shows the geometric mean of the twelve within-block ratios as a percentage change. The interval in parentheses is the observed range of those changes. The final number in each cell is the adjusted *p*-value.

| Increase | Scattered throughput | Spatial throughput | Relative advantage of spatial order |
|---|---:|---:|---:|
| 262,144 → 1,048,576 | **−59.9%** (−61.9 to −59.2), .00293 | **+8.4%** (+7.5 to +8.9), .00293 | **+170.7%** (+165.5 to +184.9), .00293 |
| 1,048,576 → 4,194,304 | **−36.2%** (−39.4 to −33.3), .00293 | **−8.1%** (−22.7 to +3.1), .00635 | **+44.0%** (+17.8 to +65.8), .00293 |

*All six changes met the prespecified 0.05 family threshold. The speedup grew in every block for both increases. Spatial throughput fell in nine of twelve blocks on the second increase. A statistically significant average effect can coexist with individual runs going the other way.*

For each outcome, the null hypothesis was that switching the two sizes within any block would leave that outcome unchanged. We held the third size's position fixed and enumerated [all 4,096 paired assignments](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html). We counted absolute mean log ratios at least as extreme as observed, then applied the [Holm correction](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) to all six two-sided tests. Five contrasts had two extreme assignments out of 4,096. The last spatial throughput comparison had 26. The tests assume that one launch does not affect a later launch's outcome. Device state can persist across processes. This design tests these particular workloads on one machine.

The grid held four particles per cell on average. Candidate checks per particle were 35.06, 34.66 and 35.20. The largest grid performed just 1.6% more candidate checks per particle than the middle one. A change in the neighbor count alone looks insufficient to explain the much larger drop in scattered throughput. The layout comparison at a given size is tighter. All three layouts visit identical neighbors in the same logical order.

**Would we reorder for one step?** At 4,194,304 particles, the median paired GPU saving was 13.114 ms. Preparing spatial order took 110.304 ms. With those medians, it would take **nine uses** to come out ahead. The measured speedup was 9.90× on the GPU, 1.66× including transfers and 1.06× with validation, all before charging conversion. A layout produced in spatial order from the outset has a different cost.

## What the other timers reveal

In the two-size study, a GPU timestamp for one ordered step at 1,048,576 particles was **0.339 ms**. The host spent **5.10 ms** on upload, dispatch and readback. A complete iteration with benchmark safeguards and output checking took **53.95 ms**. Those durations overlap. Adding them would count the dispatch three times.

Compared with scattered particles, spatial order won all eight large-input launches at each timing boundary. The median paired advantage was **6.86×** for the GPU work, **1.39×** including the host-observed transfers and **1.04×** for the checked iteration. The last figure tells us how long this benchmark takes to verify an answer. An application that keeps its output on the device would have a different budget.

### How many uses pay for a layout?

At the same particle count, converting an existing scattered state into spatial order cost a median **18.2835 ms** on the CPU. The paired median saving was **1.98312 ms** per GPU step. If one conversion serves *k* identical uses and nothing overlaps, the estimated net saving is

**k × 1.98312 ms − 18.2835 ms.**

Nine uses would leave a 0.435 ms loss. Ten would save 1.548 ms. The crossover varied from 9 to 15 uses when computed separately in the eight launches. With an upload and readback on every use, the central estimate was also ten. A moving simulation might have to rebuild the index or restore the particle order before then. This is a calculation for reuse of one converted snapshot.

![Estimated first profitable use and observed range for five layout conversions at two sizes. Packed weights pay for themselves immediately, while sparse conversions need hundreds of uses.](gpu_scaling/layout_payback.svg)

*Figure 2. Each marker locates the first strictly profitable use from the median cost and paired GPU saving. Lines span the thresholds calculated separately in each of eight launches. The horizontal axis is logarithmic.*

| Large input and conversion | Prepare once | GPU saving per use | First saving | Observed range | GPU speedup | With transfers |
|---|---:|---:|---:|---:|---:|---:|
| Sparse product, 16-row blocks | 27.849 ms | 0.1133 ms | 246 | 205–265 | 1.33× | 1.005× |
| Sparse product, local rows | 25.805 ms | 0.1214 ms | 213 | 197–233 | 1.37× | 1.022× |
| Particles, grouped cells | 28.717 ms | 1.6250 ms | 18 | 17–23 | 3.33× | 1.31× |
| Particles, spatial order | 18.284 ms | 1.9831 ms | 10 | 9–15 | 6.86× | 1.39× |
| Inference, packed weights | 0.00625 ms | 3.3576 ms | 1 | 1–1 | 1.98× | 1.29× |

*Table 2. The comparison starts with scattered rows, scattered particles or FP32 weights. Both inference paths in this row use a separate activation. All speedups exclude conversion. The first saving and range charge it once against GPU time. The [summary table](gpu_scaling/profile_summary.csv) gives the estimates at both sizes for all three timing boundaries.*

The sparse conversion constructs a permutation, copies dense rows and remaps column indices in the compressed sparse matrix. Particle conversion copies cell offsets, writes the slot map and moves positions and velocities. Both have an existing source map and preallocated destinations. The clocks include temporary permutation work but exclude generating the synthetic data and building the initial grid. Packing 1,536 weights happens once per launch, shared by both FP16 variants. That cost cancels when comparing the two activation methods.

## All twelve experiments

In this rerun **27 of 43 variants** stayed within 5% of their small-input throughput. The earlier study counted 36. Five percent is a descriptive threshold. Crossing it says nothing by itself about statistical significance. Three large-input comparisons switched winners between forward and reverse order, including reduction, four-item scan and FP32 activation fusion.

| Large input and candidate | GPU ms | Dispatch + I/O ms | Checked ms | GPU speedup | Checked speedup | GPU rate change |
|---|---:|---:|---:|---:|---:|---:|
| 49 Vector add, four-wide | 0.446 | 23.995 | 219.63 | 0.997× | 0.997× | +0.4% |
| 50 SAXPY, four-wide, one update | 0.471 | 24.369 | 217.83 | 0.969× | 1.005× | +0.5% |
| 33 Transpose, tiled | 8.161 | 8.450 | 2,892.92 | 1.779× | 0.994× | -9.2% |
| 51 Matrix product, both tiled | 3.443 | 10.209 | 204.04 | 1.587× | 1.032× | +5.2% |
| 21 Reduction, shared tree | 0.545 | 6.089 | 737.02 | 0.864× | 0.994× | -1.3% |
| 22 Scan, eight per lane | 6.050 | 6.324 | 715.25 | 1.048× | 1.010× | +7.4% |
| 23 Histogram, shared, 90% hot | 19.765 | 20.057 | 1,442.69 | 25.515× | 1.336× | +6.6% |
| 52 Convolution, tile with halo | 0.623 | 15.630 | 213.24 | 0.610× | 1.007× | +0.7% |
| 34 Radix sort, eight-bit digits | 459.869 | 460.116 | 1,180.82 | 0.367× | 0.755× | +1.3% |
| 53 Sparse product, local rows | 0.331 | 9.015 | 57.78 | 1.366× | 1.016× | +5.8% |
| 54 Particles, spatial order | 0.339 | 5.097 | 53.95 | 6.858× | 1.044× | +8.3% |
| 55 Inference, FP16 fused | 3.228 | 10.546 | 66.73 | 1.054× | 1.012× | +1.2% |

*Table 3. Each row selects one comparison from the [full results](gpu_scaling/profile_summary.csv). Speedups above one favor the candidate at the larger size. The last column tracks that candidate from small to large. The baselines, in order, are scalar addition, scalar SAXPY, naive transpose, direct multiplication, global atomics, one item per lane, global histogram, direct convolution, four-bit radix, scattered rows, scattered particles and separate FP16 activation. Use the same row for comparisons because memory placement differs across algorithms.*

Three examples show why the choice of timer changes an engineering decision.

- **Vector addition.** The large scalar case uploaded 134,215,680 bytes and returned 67,107,840 bytes. The timestamp intervals for the transfers were 10.46 and 5.09 ms. The corresponding host phases took 18.74 and 5.19 ms, including staging and synchronization. The addition itself took 0.445 ms. A change to the shader alone could recover very little of that round trip.
- **Reduction.** With the global atomic implementation first, the large shared tree's median paired speedup was 0.56×. Reversing the order gave 1.08×. Each direction has only two launches. One tree sample reached 1.057 ms, and the atomic path itself rose from about 0.37 ms when first to 0.57 ms when second. Ranking these strategies from the pooled median alone would hide the reversal. Computing the independent CPU reference also took more than 700 ms in this harness.
- **Histogram.** With 90% of samples aimed at one bin, sharing a histogram within a workgroup gave a 25.51× GPU speedup. With uniform inputs the figure was 1.74×. Checking the large hot-bin inputs and outputs took about 1.4 seconds in either case, reducing the full-loop hot-bin advantage to 1.34×.

## What the hardware reported

We collected **13,654 board readings** bracketing the 120 processes, targeting a poll every 50 ms. Graphics clocks ranged from 1,605 to 2,010 MHz. The reported memory clock stayed at 7,750 MHz. Temperature ranged from 40 to 46 °C and sampled power from 58.7 to 105.3 W. The largest measured memory-activity reading was 4%.

That last number needs care. [NVML's utilization definition](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) counts the fraction of a sampling window during which memory was active. A window can span many polls, CPU checks and multiple dispatches. A 0.339 ms particle step can finish between two polls. A low activity reading cannot show whether that step saturated memory bandwidth.

For that ordered step we counted 549,145,448 bytes of estimated shader requests. Dividing by the median GPU time gives about **1,622 GB/s of requested data**. This calculation counts repeated requests, including those a cache could satisfy. The program also recorded 22,020,100 bytes of explicit input uploads and 16,777,216 bytes of readback. None of these counts measures physical DRAM traffic.

A cross-check also found a discrepancy between the [NVML energy and power readings](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html). Over 674.8 seconds of observation windows, endpoint energy differences summed to 35.72 kJ. Integrating sampled power over those windows gave 45.38 kJ, 27% higher. We retain both in the [telemetry table](gpu_scaling/profile_telemetry.csv) and draw no energy-efficiency conclusion. The readings include loading, CPU work, idle periods and any other activity on the board.

The device did not expose Vulkan performance queries. Both Nsight Systems and Nsight Graphics reported [restricted performance-counter access](https://developer.nvidia.com/ERR_NVGPUCTRPERM). Actual DRAM traffic, cache hit rates and stall counts remain unknown. The measurements establish sensitivity to layout on this machine. They cannot isolate the cache or scheduling mechanism.

## Methods and limits

The descriptive study used **120 fresh processes**. Each size had four launches for IDs 21–23, 33–34 and 49–52, and eight for IDs 53–55 to collect more one-time preparation measurements. Blocks followed small–large, large–small, large–small, small–large, repeating that sequence for eight-launch cases. Odd blocks used the original variant order and even blocks reversed it. Middle variants in odd-length lists stayed in the middle. One warmup preceded two checked iterations per variant in IDs 21–23 and 33–34, and four in IDs 49–55. All **1,408 measured iterations** passed their correctness checks.

IDs 49–55 now upload their inputs on every iteration. The earlier sweep uploaded once per case. The new observations therefore describe a different execution history. Reduction includes its counter reset. Transpose, scan, histogram and radix sort use mapped host-visible memory and include the final visibility dependency in their GPU time. The checked wall timer includes initialization and CPU checks, excluding process startup, pipeline setup and one-time conversion. Vulkan validation layers were enabled for separate checks and disabled during timed collection.

The [reproduction guide](gpu_scaling/profiles.md) defines every timing field and the [launch-level data](gpu_scaling/profile_runs.csv) retain each matched pair. The [summary](gpu_scaling/profile_summary.csv) includes both sizes, speedups by order, one-use estimates and every crossover. The [randomized blocks](gpu_scaling/particle_blocks.csv) and [six test results](gpu_scaling/particle_tests.csv) are separate from that survey.

## Conclusion

More particles exposed a larger penalty for scattering. Repeated, randomized launches made it possible to measure how consistent that change was. The statistical result applies to the planned particle comparisons. The other eleven experiments remain descriptive.

For an implementation decision, start with where the data already lives and how often the next stage can reuse it. Packing weights paid off on the first batch. Ordering a million particles needed about ten uses. Remapping a large sparse product to local rows needed about 213. The largest GPU speedup alone cannot predict those thresholds.
