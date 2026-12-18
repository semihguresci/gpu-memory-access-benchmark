#include "experiments/vector_workload.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace Algorithm {

std::vector<uint32_t> vector_sizes(uint64_t scratch_bytes) {
    if (scratch_bytes < 65536U) {
        std::cerr << "The FP32 vector experiments require at least 65536 scratch bytes.\n";
        return {};
    }

    // Two inputs, one output, one staging buffer and a one-word unused workspace.
    // Leave the scalar launch within 65535 workgroups and every vec4 fully populated.
    constexpr uint64_t kMaxElements = 65535ULL * 256U;
    const uint64_t capacity = ((scratch_bytes / sizeof(uint32_t)) - 1U) / 4U;
    const auto largest = static_cast<uint32_t>(std::min(capacity, kMaxElements)) & ~3U;
    std::vector<uint32_t> sizes;
    // Include the previous 128 MiB endpoint as a matched size on larger runs.
    for (const uint32_t count : {65536U, 1048576U, 8388604U}) {
        if (count + (count / 2U) <= largest) {
            sizes.push_back(count);
        }
    }
    sizes.push_back(largest);
    return sizes;
}

Case make_vector_case(uint32_t count) {
    Case workload;
    workload.problem_size = count;
    workload.estimated_bytes = 12ULL * count;
    workload.input_a.resize(count);
    workload.input_b.resize(count);
    workload.expected.resize(count);
    // Independent integer mixes yield exact multiples of 1/64 in [-1, 1).
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t x = (i * 0x9E3779B9U) >> 25U;
        const uint32_t y = ((i ^ 0xA53C01E7U) * 0x85EBCA6BU) >> 25U;
        workload.input_a[i] = std::bit_cast<uint32_t>((static_cast<float>(x) - 64.0F) / 64.0F);
        workload.input_b[i] = std::bit_cast<uint32_t>((static_cast<float>(y) - 64.0F) / 64.0F);
    }
    return workload;
}

bool measure_vector_widths(WorkloadConfig config, const Measure& measure, Case& workload,
                           const std::string& shader_prefix, const std::string& variant_suffix, uint32_t steps) {
    constexpr uint32_t kLocalSize = 256U;
    const std::string notes = workload.notes;
    workload.baseline = "scalar" + variant_suffix;
    for (const uint32_t width : config.order(std::array{1U, 4U})) {
        const std::string name = width == 1U ? "scalar" : "vec4";
        const uint32_t invocations = workload.problem_size / width;
        workload.variant = name + variant_suffix;
        workload.notes = notes + ";elements_per_invocation=" + std::to_string(width);
        workload.passes = {{.shader = std::string(shader_prefix).append("_").append(name).append(".comp"),
                            .groups = {(invocations + kLocalSize - 1U) / kLocalSize, 1, 1},
                            .local_size = {kLocalSize, 1, 1},
                            .constants = {invocations, steps}}};
        if (!measure(workload)) {
            return false;
        }
    }
    return true;
}

} // namespace Algorithm
