#include "experiments/algorithm_runner.hpp"
#include "experiments/neural_network_inference_experiment.hpp"
#include "utils/app_options.hpp"

bool run_neural_network_inference_experiment_adapter(VulkanContext& context, const BenchmarkRunner& runner,
                                                     const AppOptions& options, ExperimentRunOutput& output) {
    return Algorithm::run(context, runner,
                          {.id = "55_neural_network_inference",
                           .scratch_size_bytes = options.scratch_size_bytes,
                           .verbose_progress = options.verbose_progress},
                          Algorithm::neural_network_inference, output);
}
