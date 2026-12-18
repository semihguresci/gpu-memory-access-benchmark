#include "experiments/algorithm_runner.hpp"
#include "experiments/sparse_matrix_multiplication_experiment.hpp"
#include "utils/app_options.hpp"

bool run_sparse_matrix_multiplication_experiment_adapter(VulkanContext& context, const BenchmarkRunner& runner,
                                                         const AppOptions& options, ExperimentRunOutput& output) {
    return Algorithm::run(context, runner,
                          {.id = "53_sparse_matrix_multiplication",
                           .scratch_size_bytes = options.scratch_size_bytes,
                           .verbose_progress = options.verbose_progress},
                          Algorithm::sparse_matrix_multiplication, output);
}
