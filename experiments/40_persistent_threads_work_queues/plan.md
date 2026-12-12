# Advanced Investigation 05: Persistent Threads and Work Queues

## 1. Lecture Focus
- Concept: Dynamic scheduling for irregular workloads.
- Why this matters: Important systems technique when static partitioning causes load imbalance.
- Central question: When does persistent scheduling outperform static dispatch partitioning?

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
Persistent queue workers may reduce dispatch time for skewed workloads despite queue overhead.

## 5. Experimental Design
### Independent variables
Task count, uniform or skewed cost distribution, and static or persistent scheduling.

### Controlled variables
- Fixed benchmark harness and timing method (GPU timestamp queries).
- Generate one ordered task-cost stream per size and distribution. Both schedulers reuse it and the same CPU checksum for every task. Validate the entire output after each measured dispatch.
- Record an FNV-1a digest of ordered cost bytes and the exact loop iteration total. Analysis requires both strategies at each iteration and identical digests and totals before computing ratios.
- Both strategies use 256 threads per workgroup. Each persistent workgroup claims 256 tasks per atomic increment. The final claim by each worker group terminates its loop.

### Metrics
Report dispatch time, tasks/s, loop iteration totals and estimated storage-buffer traffic including 8 bytes per global queue increment. Individual task latency and queue stalls are unmeasured.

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
Static vs persistent comparison, irregularity sensitivity analysis, scheduling guidance.

Minimum artifact set:
- one core chart
- one summary table
- one short conclusions page with limitations

## 9. Portfolio Framing Notes
- Frame conclusions as measured observations plus reasoned interpretation.
- Avoid claiming universal behavior from one GPU unless cross-GPU validated.
- Highlight tradeoffs and failure modes, not just best numbers.
