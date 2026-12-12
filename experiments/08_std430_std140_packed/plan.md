# Experiment 08: std430 vs std140 vs Packed

## 1. Focus
- Separate API-driven layout padding from useful logical payload in storage buffers.

## 2. Question
- How much cost comes from `std140` and `std430` padding compared with a tightly packed representation?

## 3. Variants
- `packed`
- `std430`
- `std140`

## 4. Method
- Keep the same logical fields and arithmetic while changing only the storage layout.
- Record GPU time and storage stride. Divide the 64 logical bytes by the stride to calculate `record_payload_fraction`.

## 5. Outputs
- Median GPU time by layout.
- Record stride and payload fraction, equal to 100% for packed, 80% for std430 and 57.14% for std140.
- Useful-payload GB/s from 64 bytes read and 64 bytes written per particle, with speedup relative to `std430`.

## 6. Interpretation
- The payload fraction describes buffer space. Timing and stride alone cannot determine how many padding bytes the GPU transfers.
