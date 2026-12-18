#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_SAXPY_EXPERIMENT_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_SAXPY_EXPERIMENT_HPP

#include "experiments/algorithm_case.hpp"

namespace Algorithm {

bool saxpy(WorkloadConfig config, const Measure& measure);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_SAXPY_EXPERIMENT_HPP
