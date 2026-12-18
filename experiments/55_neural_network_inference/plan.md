# 55 · Mixed-precision weights and activation fusion

## Question

Can storing a small network's weights in half precision reduce inference time once unpacking is included? Separately, how much does fusing the hidden activation save at each weight precision?

## Network and factors

Each sample passes through a bias-free 32-input, 32-hidden, 16-output multilayer perceptron. Compute `h = max(W₁x, 0)` and `z = W₂h`. The output is all 16 logits. Each [dense dispatch](../../shaders/55_neural_network_inference/55_dense.glsl) assigns one neuron of one sample to each active invocation. Both layers read 16 pairs of features per neuron. Workgroups have 256 invocations and the final group guards its tail.

| Variant | Weight pair | Hidden activation | Dispatches | Estimated bytes per sample |
|---|---|---|---:|---:|
| `fp32_split` | two FP32 values | separate ReLU | 3 | 12,736 |
| `fp32_fused` | two FP32 values | in first dense pass | 2 | 12,480 |
| `fp16_split` | one packed word | separate ReLU | 3 | 9,664 |
| `fp16_fused` | one packed word | in first dense pass | 2 | 9,408 |

Use the FP32 split case as the initial baseline. Divide split time by fused time within each precision to measure activation fusion. Divide FP32 time by FP16 time within each activation strategy to measure storage precision. Comparing both ratios shows whether one change affects the benefit of the other.

All paths accumulate and store features in FP32. The packed paths decode weights with `unpackHalf2x16`. CPU packing occurs before GPU timing. Split execution applies [ReLU](../../shaders/55_neural_network_inference/55_relu.comp) in place between the dense passes. Fusion removes one dispatch, one compute dependency and a hidden-buffer read and write. All paths retain a hidden buffer between layers.

## Sizing and validation

The [workload generator](../../src/experiments/neural_network_inference_experiment.cpp) uses the same batch sizes for all four paths. A sample requires 32 input words, 32 hidden words, 16 output words and 32 staging words. Reserve 1,536 FP32 weight words for the larger encoding. With at least 64 KiB of scratch, `max_batch = min(524280, floor((scratch_bytes − 6144) / 448))`. The cap keeps the hidden layer within 65,535 workgroups of 256 invocations. The packed paths leave 3,072 additional bytes unused.

Include batches of 9,348 and 74,884 samples whenever they fall below the maximum. These match the 4 MiB and 32 MiB budgets. At the 128 MiB collection default, the largest batch contains 299,579 samples and produces 4,793,264 logits. Run 3 warmups and 20 timed inferences per batch size and path, giving 240 timed batch executions.

A deterministic Mersenne Twister with seed 5501 produces input and weight numerators bounded in magnitude by 63 and 15 respectively, each scaled by 1/64. Every weight is exact in binary16. The CPU oracle evaluates both layers and ReLU using integers before scaling each logit by 2⁻¹⁸. The largest possible intermediate numerator is bounded by `32² × 63 × 15² = 14,515,200`, within FP32's exact integer range. The runner fills the hidden buffer with NaNs and the output with the bitwise complement of the expected logits before each execution. All 16 logits of every sample must match bitwise after each warmup and timed run.

## Ceiling and interpretation

The two layers contribute `32 × (32 + 16) = 1536` multiply-adds or 3,072 useful FLOPs per sample. Count each feature read and weight read, each hidden and output store, and the split activation's extra traffic. With W bytes per weight and S equal to one for split execution or zero for fused execution, estimated bytes per sample are `D = 1536 × (4 + W) + 4 × (32 + 16) + S × 8 × 32`.

For bandwidth `B` GB/s and FP32 peak `P` GFLOP/s, model the idealized limit as `min(B / D, P / 3072)` billion samples/s. Compare complete inference times and samples/s in the [results](results.md). Dispatches and their dependencies are timed together. Memory reuse can make actual traffic much smaller than the source-level estimate. The model omits activation comparisons, unpacking and synchronization costs. These exact synthetic weights isolate representation cost and provide no evidence about accuracy loss on a trained model or native FP16 arithmetic throughput.
