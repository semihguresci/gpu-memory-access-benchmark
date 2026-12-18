# Reproducing the follow-up

The [article](../gpu_scaling_followup.md) uses two datasets. The first repeats the two endpoints of the [original comparison](comparison.csv) for 43 implementations. The second uses a separate build and a [fixed protocol](particle_design.md) to test three particle counts. Each dataset has one executable hash and one shader bundle hash. Process launches, recorded variants and iterations have distinct identities.

## Read the evidence

- [Profile summary](profile_summary.csv) has one row per variant and size. Each timing column is a median of launch medians. CPU durations come from a monotonic clock. The code measures GPU time with Vulkan timestamps. Units are decimal milliseconds, GB/s and millions of logical items per second. An empty field marks an absent phase or an inapplicable statistic.
- [Launches by variant](profile_runs.csv) preserves the observations before pairing. Each row gives the median of two or four measured iterations. Order refers to the order in the original comparison CSV or its complete reversal. A variant in the middle of an odd-length list retains that position. Name and experiment ID together select a variant.
- [Board observations](profile_telemetry.csv) include a sample count, sensor summaries and two gross energy estimates per launch, plus raw file, binary, code and shader hashes. The cumulative NVML energy difference is `board_energy_j`. Trapezoidal integration of sampled power over the same polling timestamps gives `power_integral_j`. The two disagree on this machine. Each process runs **all** variants at one size. The raw JSON preserves individual sensor readings and timing notes. The device UUID is checked against Vulkan on every launch.
- [Particle blocks](particle_blocks.csv) has three rows per block, one for each size. Each row includes the process medians, work counts and sensor summaries. [Tests](particle_tests.csv) reports all six planned contrasts. Adjusted p-values apply only to this table.

### Compute the comparisons

Take the median over checked iterations of one variant in a process. For layouts B (baseline) and C (candidate), form B/C and B − C **within each process**. Report the median of the paired ratios and the median of the paired differences separately. Their values can differ from a ratio or difference of the displayed medians. The win count uses a strict positive saving. Order-specific speedups use the corresponding half of the launches. Rows with a self-baseline are references. Comparing a variant with itself gives a ratio of one and zero strict wins.

For each matched pair of small and large processes with the same run index, compute `100 × (N_large × T_small / (N_small × T_large) − 1)`. The large row carries the median and range of those changes and the earlier article's matched rate change. The new profiles repeatedly upload device-local inputs. Changes since the earlier study combine launch history, measurement protocol, build and device state.

Let C be the median incremental conversion cost and D the median paired time saved per use. Saving after k uses is `kD − C`. The first strictly beneficial integer is `floor(C / D) + 1` for positive D. An empty first-win field means a self-comparison or no positive median saving. Min and max reuse counts are over winning GPU pairs only. A one-use ratio is calculated within each launch by adding each layout's own preparation time to its duration, then taking the median ratio. One-use and crossover calculations assume serialized work and a reusable converted input. They exclude destination allocation. A real application could overlap stages or need to rebuild a layout every step.

### Timing fields

| Field | What the clock covers |
|---|---|
| `gpu_ms` | Dispatch sequence and recorded dependencies. ID 21 includes the counter reset. IDs 22, 23, 33 and 34 include host visibility. |
| `layout_once_ms` | CPU preparation of a reusable representation, once per launch and target layout. A zero on an existing baseline means the source is ready. Both packed inference rows share one packing observation. |
| `upload_wall_ms`, `readback_wall_ms` | Host-observed upload and return phases, including command submission and waiting. IDs 49–55 include host input staging here. ID 21 prepares its staging buffer earlier. |
| `prepare_ms` | ID 21 fills the staged input. IDs 22, 23 and 33 initialize mapped buffers. ID 34 regenerates keys. IDs 49–55 write a complement sentinel to the output and clear any used workspace. |
| `reference_ms` | Independent CPU sum for ID 21. Other one-time reference generation occurs before the timed loop. |
| `dispatch_wall_ms` | Time on the host from entry into the dispatch phase through completion and timing retrieval. |
| `validation_ms` | CPU check on the measured result. This includes reading mapped memory. |
| `dispatch_io_wall_ms` | Sum of dispatch and any explicit transfer wall times in an iteration. Omits preparation, reference and validation. Equals dispatch wall time for host-visible paths. |
| `full_wall_ms` | Checked iteration covering all recorded host phases. Excludes one-time layout conversion, setup, warmup and reporting. |
| `upload_gpu_ms`, `prepare_gpu_ms`, `readback_gpu_ms` | Timestamp intervals within their host phases. Adding them to the host times would double-count work. |
| `gpu_share_pct` | Median of each iteration's timestamp duration divided by its checked wall time, in percent. This is a timing ratio, independent of NVML utilization. |
| `model_bytes`, `model_gbps` | Logical payload for IDs 21 and 33, estimated storage-buffer requests for the others. The script checks the benchmark's rate against this byte count for every row. Neither metric measures DRAM traffic. |

Phase sums reconcile to the nanosecond for individual rows. Each summary column is separately aggregated, so the sum of its phase medians can differ from the median total. Host-visible kernels have no explicit upload or readback column. They still move data. The older exporter field `end_to_end_ms` has experiment-specific boundaries and is unused here.

### Collect on a Vulkan and NVIDIA NVML machine

Run at repository root with Python 3.10 or later. This collection uses native NVML from the NVIDIA driver. Use a fresh output directory to start a new study. The collector resumes a partial set only with matching source and binary hashes. The analysis additionally checks the full shader bundle, driver, GPU and run sequence. The second experiment requires an empty directory to preserve the randomized schedule.

```powershell
cmake --preset windows-tests-vs
cmake --build --preset tests-vs-release --target gpu_memory_layout_experiments
$binary = "build-tests-vs/Release/gpu_memory_layout_experiments.exe"
python scripts/run_algorithm_profiles.py --binary $binary --out results/new-profiles --verbose-progress
python docs/gpu_scaling/particle_test.py --collect $binary --source results/new-blocks --output results/new-analysis --verbose-progress
python docs/gpu_scaling/analyze_profiles.py --source results/new-profiles --output results/new-analysis
```

The first build used the original 512-cell side limit. The second raises the limit to 1,024 and retains side 512 in ordinary sweeps. Both produce the same two earlier particle counts at 32 and 64 MiB. The first collector verifies the actual logical item counts rather than trusting scratch sizes. In particular, matching the original prefix-scan count requires a 6,316,036-byte scratch budget.

### Recompute the saved results without a GPU

The following commands use the original local exports or the same paths in the extracted evidence package. The CSV commands use the Python standard library. The figure command additionally needs Matplotlib. The JSON files contain local machine paths and device identifiers. Generated outputs under `results/` are ignored by Git.

```powershell
python docs/gpu_scaling/analyze_profiles.py --output results/recomputed
python docs/gpu_scaling/particle_test.py --output results/recomputed
python docs/gpu_scaling/profile_figures.py
```

The figures read the checked CSVs in this directory. The first two commands can write here instead by omitting `--output`. To verify evidence integrity, compare the recomputed CSV files with those checked into the article directory, including each JSON file's SHA-256 digest.
