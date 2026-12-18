#include "experiments/algorithm_runner.hpp"
#include "experiments/particle_simulation_experiment.hpp"
#include "utils/app_options.hpp"

bool run_particle_simulation_experiment_adapter(VulkanContext& context, const BenchmarkRunner& runner,
                                                const AppOptions& options, ExperimentRunOutput& output) {
    return Algorithm::run(context, runner,
                          {.id = "54_particle_simulation",
                           .scratch_size_bytes = options.scratch_size_bytes,
                           .verbose_progress = options.verbose_progress},
                          Algorithm::particle_simulation, output);
}
