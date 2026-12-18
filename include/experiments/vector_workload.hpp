#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_VECTOR_WORKLOAD_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_VECTOR_WORKLOAD_HPP

#include "experiments/algorithm_case.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace Algorithm {

std::vector<uint32_t> vector_sizes(uint64_t scratch_bytes);
Case make_vector_case(uint32_t count);
bool measure_vector_widths(WorkloadConfig config, const Measure& measure, Case& workload,
                           const std::string& shader_prefix, const std::string& variant_suffix, uint32_t steps);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_VECTOR_WORKLOAD_HPP
