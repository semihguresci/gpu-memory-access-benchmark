#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_NEURAL_NETWORK_INFERENCE_EXPERIMENT_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_NEURAL_NETWORK_INFERENCE_EXPERIMENT_HPP

#include "experiments/algorithm_case.hpp"

namespace Algorithm {

bool neural_network_inference(uint64_t scratch_bytes, const Measure& measure);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_NEURAL_NETWORK_INFERENCE_EXPERIMENT_HPP
