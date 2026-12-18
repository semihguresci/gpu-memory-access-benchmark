# Reproducing the GPU scaling study

The [follow-up guide](profiles.md) covers the separate phase timings, board telemetry, reuse estimates and randomized particle study.

The [article](../gpu_scaling_study.md) compares twelve algorithms on one RTX 2080 SUPER. The [CSV](comparison.csv) contains one row per implementation, including separate rows for histogram distributions, SAXPY recurrence depths and inference configurations.

## Rebuild the article

The Markdown article supplies the text and tables for both offline editions. Run `python docs/gpu_scaling/render_article_html.py` to embed the figures, data and supporting notes in the HTML. The print edition uses the PNGs from `figures.py` and `profile_figures.py`. After generating those figures, run `python docs/gpu_scaling/render_article_pdf.py` with ReportLab installed. Both editions go under `output/`.

## Read the numbers

- `archived` and `expanded` use the largest problem in each original export. Each rate divides item count by median operation time. Each speedup compares a variant with the named baseline at that same size.
- `matched_small` and `matched_large` compare the same two counts with one build. The expanded sweep supplies both points in nine experiments. The other three use separate measurements of both sizes. All times in the CSV are in microseconds. Rates are millions of logical items per second. A positive change means more items per second.
- For a size ratio G and median times S and L, the rate change is `100 × (G × S / L - 1)`. The 95th percentile uses linear interpolation at position `0.95 × (n - 1)` in sorted zero-based samples. A percentile describes the sample distribution.
- Experiments 22, 23 and 33 use an additional small, large, large, small sequence. Pair 1 compares launches 1 and 2. Pair 2 compares launches 4 and 3, always reporting large relative to small. The main matched columns use the median of the ten observations at each size. The two pair columns are empty for the nine sweeps.
- All measurements used GPU timestamps without validation layers. Each new control launch used two warmups and five timed samples. The batch of four launches reverses size order once. It leaves variant order, machine state and other possible confounders uncontrolled.

## Recompute from the evidence package

Extract the study package into a new folder. It preserves the relative paths below. The same paths work at the repository root with the local benchmark exports. The primary evidence is the original archive `results/algorithm_experiments_2026-12-18.zip` and the twelve additional JSON exports in `results/scaling-study/controls/`. Generated benchmark outputs are ignored by Git.

```powershell
python docs/gpu_scaling/compare.py --output results/scaling-study/recomputed.csv
python docs/gpu_scaling/figures.py
```

The first command requires Python 3.10 or later and the standard library. Compare the output with `docs/gpu_scaling/comparison.csv`. The second requires Matplotlib and reads the checked CSV and raw samples to regenerate the three figures. Original JSON includes the recorded machine paths. SHA-256 values in the run metadata identify the binary and shaders.

## Additional GPU measurements

The original expanded executable and shader bundle were reused. The [collection script](collect_controls.py) records the supplementary controls separately and refuses to replace an existing file. Repeating this historical run requires the matching checkout and build. Run `python docs/gpu_scaling/collect_controls.py` from that checkout with an empty controls directory. The supplied controls are sufficient for analysis without a GPU.

| Experiment | Small scratch | Large scratch | Logical items |
|---|---:|---:|---:|
| 22 inclusive scan | 6,316,036 bytes | 64 MiB | 786,432 and 8,355,840 |
| 33 transpose | 32 MiB | 128 MiB | 4,194,304 and 16,777,216 |
| 23 histogram | 32 MiB | 64 MiB | 8,388,352 and 16,776,960 |

The earlier scan stopped at 3,072 totals. Giving its 32 MiB budget to the current implementation would exceed the historical count. We selected the smaller budget above to reproduce the original 786,432 prefixes exactly. The total measured sample count for the supplementary checks is `(4 + 4 + 6) × 4 × 5 = 280`.
