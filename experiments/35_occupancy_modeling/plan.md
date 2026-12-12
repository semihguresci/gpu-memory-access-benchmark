# Advanced Investigation 08: Occupancy Modeling Against Vendor Guidance

## 1. Lecture Focus
- Concept: Resource-pressure interpretation of measured trends.
- Why this matters: Transforms benchmarking into architecture-aware analysis with explicit assumptions.
- Central question: How well do observed trends match inferred occupancy/resource limits?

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
Larger shared-memory declarations may reduce workgroup residency. A host-visible memory path can mask the timing impact.

## 5. Experimental Design
### Independent variables
- The low, medium, and high variants declare 1, 8, and 32 KiB of shared memory per workgroup.
- `low_smem`, `medium_smem`, and `high_smem` bind host-visible coherent buffers directly. The `_staged` variants bind device-local buffers. The same two host buffers provide staging, so the four live buffer payloads share the CLI scratch budget equally.

### Controlled variables
- Fixed benchmark harness and timing method (GPU timestamp queries).
- Fixed data generation seeds per scenario where reproducibility is needed.
- Fixed correctness oracle per variant.
- Each workgroup contains 256 invocations. Every variant reads and transforms the same input, exchanges data through the first 256 shared words, and writes one result per element.
- Before every dispatch, initialize the actual output to the bitwise complement of the expected result. The staged path copies both the input and this initializer to the device. Validate every output after readback.

### Metrics
- GPU timestamps cover the kernel and its output visibility dependency for either host or transfer reads. The staged upload and readback copies and all output initialization are excluded from GPU time. Preparation can affect cache state.
- Report effective kernel payload GB/s at 8 bytes per element and time relative to the low variant at the same size and placement. Record memory type indices, heap indices, and property flags for both shader buffers.
- The placement policies may select the same heap. Actual allocation of shared memory, occupancy, and spills require compiler or profiler evidence.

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
Kernel-by-kernel interpretation table, limiter summaries, caveat section.

Minimum artifact set:
- one core chart
- one summary table
- one short conclusions page with limitations

## 9. Portfolio Framing Notes
- Frame conclusions as measured observations plus reasoned interpretation.
- Avoid claiming universal behavior from one GPU unless cross-GPU validated.
- Highlight tradeoffs and failure modes, not just best numbers.
