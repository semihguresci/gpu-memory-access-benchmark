# Advanced Investigation 03: Frustum Culling vs Clustered Culling

## 1. Lecture Focus
- Concept: Comparative rendering-style visibility pipelines.
- Why this matters: Bridges kernel-level benchmarks to practical engine-level culling architecture.
- How much does counting visible IDs in 16 depth bins add to a direct visibility pass over the same scene?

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
Additional depth classification and counter updates may increase the cost of the visibility pass. This proxy measures no downstream rendering work.

## 5. Experimental Design
### Independent variables
Entity count, wide or center-clustered distribution, and direct or depth-binned visibility.

### Controlled variables
- Fixed benchmark harness and timing method (GPU timestamp queries).
- Generate one ordered entity stream per size and distribution. Both strategies reuse the stream and CPU reference throughout warmup and timing.
- Compare every measured visible list with the same sorted reference IDs. Also check every depth counter in the binned variant and untouched counters in the direct variant.
- Record FNV-1a digests over ordered entity bytes and sorted visible ID bytes. Reject missing pairs, different digests or different visible counts before computing ratios.

### Metrics
Report dispatch time, entities/s, visible count and estimated storage-buffer traffic including 8 bytes per global atomic read-modify-write.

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
Matched dispatch timings and per-scene ratios to direct visibility.

Minimum artifact set:
- one core chart
- one summary table
- one short conclusions page with limitations

## 9. Portfolio Framing Notes
- Frame conclusions as measured observations plus reasoned interpretation.
- Avoid claiming universal behavior from one GPU unless cross-GPU validated.
- Highlight tradeoffs and failure modes, not just best numbers.
