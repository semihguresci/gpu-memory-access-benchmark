# Advanced Investigation 11: GPU-Driven Pipeline Building Blocks

## 1. Lecture Focus
- Compose visibility classification, bucket assignment and token emission.
- Why this matters: Demonstrates practical GPU-driven thinking similar to modern rendering architectures.
- What changes when one dispatch replaces three synchronized passes that materialize the same outputs?

## 2. Learning Objectives
By the end of this investigation, you should be able to:
- justify why this systems-level problem matters in practical GPU pipelines
- design a controlled benchmark matrix with clear independent variables
- interpret results without confusing correlation and causation
- extract design rules and limitations suitable for portfolio presentation

## 3. Theory Primer (Lecture Notes)
- Start with a pipeline-level mental model, not just a kernel-level view.
- Identify resource bottlenecks: memory traffic, synchronization, occupancy pressure, and control-flow efficiency.
- Separate algorithmic cost from implementation artifacts.
- Record assumptions and known unknowns before running the benchmarks.

## 4. Hypothesis
Fusion may reduce dispatch overhead and intermediate reads. Both paths materialize the visibility, bucket and token streams.

## 5. Experimental Design
### Independent variables
Element count and staged versus fused execution at a fixed visibility threshold and bucket count.

### Controlled variables
- Fixed benchmark harness and timing method (GPU timestamp queries).
- Fixed data generation seeds per scenario where reproducibility is needed.
- Before each execution, fill the bucket stream with 64, outside the valid range 0–63 and distinct from the invisible value 0xffffffff. Check every visibility, bucket and token against the CPU reference after timing.

### Metrics
Report GPU time for one complete pipeline, records/s and two byte rates. For N records with V visible, useful payload counts 8N bytes of input and final tokens. Estimated storage-buffer requests count 32N + 4V bytes staged and 16N fused, including intermediate accesses. Stage C reads the bucket only for visible records. Physical memory traffic is unmeasured.

## 6. Implementation Plan
1. Implement minimally correct baseline variant first.
2. Add one optimized variant at a time to preserve causal clarity.
3. Add deterministic correctness tests and edge-case datasets.
4. Run warmup plus repeated measured runs for each matrix point.
5. Export raw data and metadata to versioned result files.
6. Generate charts and write a short interpretation section with caveats.

## 7. Analysis Prompts
- Which stage or operation dominates total cost and why?
- Which tuning parameter is most sensitive?
- Which findings are likely architecture-dependent?
- What would change in a production rendering/compute pipeline?

## 8. Deliverables
Staged and fused timing ratios, separate useful-payload and estimated-request rates, and limitations.

Minimum artifact set:
- one core chart
- one summary table
- one short conclusions page with limitations

## 9. Portfolio Framing Notes
- Frame conclusions as measured observations plus reasoned interpretation.
- Avoid claiming universal behavior from one GPU unless cross-GPU validated.
- Highlight tradeoffs and failure modes, not just best numbers.
