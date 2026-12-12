# Experiment 11: Coalesced vs Strided Access

## 1. Focus
- Measure the cost of increasing source stride while keeping destination writes contiguous.

## 2. Question
- How quickly does throughput fall as address stride increases and coalescing quality drops?

## 3. Variants
- `stride_1`
- `stride_2`
- `stride_4`
- `stride_8`
- `stride_16`
- `stride_32`
- `stride_64`

## 4. Method
- Give each buffer half the scratch budget and choose one logical count that fits the largest source stride. For N outputs at stride S, the source spans 4 × N × S bytes and the destination spans 4 × N bytes.
- Place the same input value for logical index i at source index i × S. Validate all contiguous outputs and check that all source values and padding remain intact.
- Require every stride at each timed iteration. Reject incomplete runs and older exports that also stride the destination.

## 5. Outputs
- Median GPU time by stride.
- Throughput and useful-payload GB/s by stride, counting one 4-byte read and one 4-byte write per output.
- Slowdown curve relative to `stride_1`.

## 6. Interpretation
- Increasing stride changes source locality and the address span together. These measurements alone cannot identify cache behavior or physical traffic.
