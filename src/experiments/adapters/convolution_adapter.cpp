#include "experiments/algorithm_runner.hpp"
#include "experiments/convolution_experiment.hpp"
#include "utils/app_options.hpp"

bool run_convolution_experiment_adapter(VulkanContext& context, const BenchmarkRunner& runner,
                                        const AppOptions& options, ExperimentRunOutput& output) {
    return Algorithm::run(context, runner,
                          {.id = "52_convolution",
                           .scratch_size_bytes = options.scratch_size_bytes,
                           .verbose_progress = options.verbose_progress},
                          Algorithm::convolution, output);
}
