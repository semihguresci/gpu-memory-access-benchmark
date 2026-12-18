#include "experiments/vector_addition_experiment.hpp"

#include "experiments/vector_workload.hpp"

#include <bit>
#include <cstdint>

namespace Algorithm {

bool vector_addition(WorkloadConfig config, const Measure& measure) {
    const auto sizes = vector_sizes(config.scratch_bytes);
    for (const uint32_t count : sizes) {
        if (config.profile && count != sizes.back()) {
            continue;
        }
        Case workload = make_vector_case(count);
        workload.flops = count;
        workload.notes = "operation=fp32_add;bytes_per_element=12";
        for (uint32_t i = 0; i < count; ++i) {
            const auto x = std::bit_cast<float>(workload.input_a[i]);
            const auto y = std::bit_cast<float>(workload.input_b[i]);
            workload.expected[i] = std::bit_cast<uint32_t>(x + y);
        }
        if (!measure_vector_widths(config, measure, workload, "49_vector_add", "", 1U)) {
            return false;
        }
    }
    return !sizes.empty();
}

} // namespace Algorithm
