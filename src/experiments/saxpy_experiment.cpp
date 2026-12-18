#include "experiments/saxpy_experiment.hpp"

#include "experiments/vector_workload.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <string>

namespace Algorithm {

bool saxpy(WorkloadConfig config, const Measure& measure) {
    const auto sizes = vector_sizes(config.scratch_bytes);
    for (const uint32_t count : sizes) {
        if (config.profile && count != sizes.back()) {
            continue;
        }
        Case workload = make_vector_case(count);
        for (const uint32_t steps : config.order(std::array{1U, 4U, 16U})) {
            workload.flops = 2ULL * steps * count;
            workload.notes = "operation=fp32_affine;alpha=0.5;bytes_per_element=12;steps=" + std::to_string(steps);
            // Closed form of v(0) = x, v(i+1) = v(i)/2 + y. With at most
            // 16 steps, all inputs, intermediates and results are exact in FP32.
            const float decay = 1.0F / static_cast<float>(1U << steps);
            for (uint32_t i = 0; i < count; ++i) {
                const auto x = std::bit_cast<float>(workload.input_a[i]);
                const auto y = std::bit_cast<float>(workload.input_b[i]);
                const float limit = 2.0F * y;
                const float result = limit + ((x - limit) * decay);
                workload.expected[i] = std::bit_cast<uint32_t>(result);
            }
            if (!measure_vector_widths(config, measure, workload, "50_saxpy", "_r" + std::to_string(steps), steps)) {
                return false;
            }
        }
    }
    return !sizes.empty();
}

} // namespace Algorithm
