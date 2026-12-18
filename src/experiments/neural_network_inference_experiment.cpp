#include "experiments/neural_network_inference_experiment.hpp"

#include "utils/scalar_type_width_utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

namespace Algorithm {
namespace {

constexpr uint32_t kWidth = 32U;
constexpr uint32_t kLogits = 16U;
constexpr uint32_t kWeights = kWidth * (kWidth + kLogits);
constexpr uint32_t kLocalSize = 256U;
constexpr uint32_t kSeed = 5501U;
using Features = std::array<int32_t, kWidth>;
using Weights = std::array<int32_t, kWeights>;

int32_t neuron_sum(const Features& features, const Weights& weights, uint32_t neuron) {
    int32_t sum = 0;
    for (uint32_t i = 0; i < kWidth; ++i) {
        sum += features[i] * weights[(neuron * kWidth) + i];
    }
    return sum;
}

void prepare_inference(Case& workload) {
    // Generate the CPU reference in integer numerators, independently of either
    // weight encoding. A unit of input or weight is 2^-6, hence logits use 2^-18.
    // A fixed seed reproduces the same network and samples across GPU runs.
    // NOLINTNEXTLINE(bugprone-random-generator-seed)
    std::mt19937 generator(kSeed);
    Weights weights{};
    workload.input_b.reserve(kWeights);
    for (auto& weight : weights) {
        weight = (2 * static_cast<int32_t>(generator() % 16U)) - 15;
        workload.input_b.push_back(std::bit_cast<uint32_t>(static_cast<float>(weight) / 64.0F));
    }
    const std::size_t batch = workload.problem_size;
    workload.input_a.reserve(batch * kWidth);
    workload.expected.reserve(batch * kLogits);
    for (uint32_t sample = 0; sample < workload.problem_size; ++sample) {
        Features input{};
        for (auto& feature : input) {
            feature = (2 * static_cast<int32_t>(generator() % 64U)) - 63;
            workload.input_a.push_back(std::bit_cast<uint32_t>(static_cast<float>(feature) / 64.0F));
        }
        Features hidden{};
        for (uint32_t neuron = 0; neuron < kWidth; ++neuron) {
            hidden[neuron] = std::max(0, neuron_sum(input, weights, neuron));
        }
        for (uint32_t neuron = 0; neuron < kLogits; ++neuron) {
            const int32_t score = neuron_sum(hidden, weights, kWidth + neuron);
            workload.expected.push_back(std::bit_cast<uint32_t>(static_cast<float>(score) / 262144.0F));
        }
    }
}

void pack_weights(Words& weights) {
    using ScalarTypeWidthUtils::float_to_half_bits;
    for (std::size_t i = 0; i < kWeights / 2U; ++i) {
        const uint32_t low = float_to_half_bits(std::bit_cast<float>(weights[2U * i]));
        const uint32_t high = float_to_half_bits(std::bit_cast<float>(weights[(2U * i) + 1U]));
        weights[i] = low | (high << 16U);
    }
    weights.resize(kWeights / 2U);
}

Dispatch make_pass(const std::string& shader, uint32_t count, bool output_layer, bool fused) {
    return {.shader = shader,
            .groups = {(count + kLocalSize - 1U) / kLocalSize, 1, 1},
            .local_size = {kLocalSize, 1, 1},
            .constants = {count, output_layer ? 1U : 0U, fused ? 1U : 0U}};
}

bool measure_inference(WorkloadConfig config, uint32_t batch, const Measure& measure) {
    Case workload;
    workload.problem_size = batch;
    workload.workspace_words = batch * kWidth;
    workload.flops = 2ULL * kWeights * batch;
    prepare_inference(workload);

    // Keep an unmodified source for the reversed profile run. Packing is one
    // in-place conversion of the weight array, shared by both ReLU choices.
    const Words original = config.reversed ? workload.input_b : Words{};
    for (const bool packed : config.order(std::array{false, true})) {
        workload.layout_prepare_ns = 0;
        if (packed) {
            const auto start = std::chrono::steady_clock::now();
            pack_weights(workload.input_b);
            workload.layout_prepare_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        } else if (config.reversed) {
            workload.input_b = original;
        }
        const std::string precision = packed ? "fp16" : "fp32";
        const std::string shader = "55_dense_" + precision + ".comp";
        for (const bool fused : config.order(std::array{false, true})) {
            workload.variant = precision + (fused ? "_fused" : "_split");
            workload.baseline = fused ? precision + "_split" : "fp32_split";
            workload.notes = "batch=" + std::to_string(batch) +
                             ";input_width=32;hidden_width=32;logits=16;weights=" + precision +
                             ";accumulator=fp32;relu=" + (fused ? "fused" : "split") + ";seed=" + std::to_string(kSeed);

            // Count all feature and weight reads, hidden and logit stores, and
            // the separate activation's read-modify-write where applicable.
            const uint64_t reads = kWeights * (4ULL + (packed ? 2ULL : 4ULL));
            const uint64_t stores = 4ULL * (kWidth + kLogits);
            const uint64_t activation = fused ? 0ULL : 8ULL * kWidth;
            workload.estimated_bytes = (reads + stores + activation) * batch;
            workload.passes = {make_pass(shader, workload.workspace_words, false, fused)};
            if (!fused) {
                workload.passes.push_back(make_pass("55_relu.comp", workload.workspace_words, false, false));
            }
            workload.passes.push_back(make_pass(shader, batch * kLogits, true, false));
            if (!measure(workload)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

bool neural_network_inference(WorkloadConfig config, const Measure& measure) {
    const auto scratch_bytes = config.scratch_bytes;
    if (scratch_bytes < 65536U) {
        std::cerr << "Neural network inference requires at least 65536 scratch bytes.\n";
        return false;
    }
    // Size both encodings from the FP32 case. At the minimum budget the input
    // already exceeds the weight buffer and determines the staging allocation.
    constexpr uint64_t kMaxBatch = (65535ULL * kLocalSize) / kWidth;
    constexpr uint64_t kSampleWords = (3ULL * kWidth) + kLogits;
    const uint64_t capacity = ((scratch_bytes / sizeof(uint32_t)) - kWeights) / kSampleWords;
    const auto largest = static_cast<uint32_t>(std::min(capacity, kMaxBatch));
    // Retain the 4 MiB and 32 MiB cases when the budget admits a larger batch.
    for (const uint32_t batch : {9348U, 74884U}) {
        if (!config.profile && batch < largest && !measure_inference(config, batch, measure)) {
            return false;
        }
    }
    return measure_inference(config, largest, measure);
}

} // namespace Algorithm
