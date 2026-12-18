#include "experiments/algorithm_runner.hpp"
#include "experiments/vector_addition_experiment.hpp"
#include "utils/app_options.hpp"

bool run_vector_addition_experiment_adapter(VulkanContext& context, const BenchmarkRunner& runner,
                                            const AppOptions& options, ExperimentRunOutput& output) {
    return Algorithm::run(context, runner,
                          {.id = "49_vector_addition",
                           .scratch_size_bytes = options.scratch_size_bytes,
                           .verbose_progress = options.verbose_progress},
                          Algorithm::vector_addition, output);
}
