#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_MATRIX_MULTIPLICATION_EXPERIMENT_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_MATRIX_MULTIPLICATION_EXPERIMENT_HPP

#include "experiments/algorithm_case.hpp"

namespace Algorithm {

bool matrix_multiplication(uint64_t scratch_bytes, const Measure& measure);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_MATRIX_MULTIPLICATION_EXPERIMENT_HPP
