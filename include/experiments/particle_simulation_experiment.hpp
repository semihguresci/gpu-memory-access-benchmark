#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_PARTICLE_SIMULATION_EXPERIMENT_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_PARTICLE_SIMULATION_EXPERIMENT_HPP

#include "experiments/algorithm_case.hpp"

namespace Algorithm {

bool particle_simulation(uint64_t scratch_bytes, const Measure& measure);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_PARTICLE_SIMULATION_EXPERIMENT_HPP
