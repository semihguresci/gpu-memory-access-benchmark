#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_RUNNER_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_RUNNER_HPP

#include "experiments/algorithm_case.hpp"
#include "experiments/experiment_contract.hpp"

namespace Algorithm {

struct Config {
    std::string id;
    uint64_t scratch_size_bytes;
    bool verbose_progress;
};

bool run(VulkanContext& context, const BenchmarkRunner& runner, const Config& config, Experiment experiment,
         ExperimentRunOutput& output);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_RUNNER_HPP
