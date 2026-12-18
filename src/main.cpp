#include "benchmark_runner.hpp"
#include "experiments/experiment_registry.hpp"
#include "utils/app_options.hpp"
#include "utils/json_exporter.hpp"
#include "utils/vulkan_compute_utils.hpp"
#include "vulkan_context.hpp"

#include <exception>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

namespace {

std::string format_vulkan_version(uint32_t version) {
    if (version == 0U) {
        return {};
    }

    std::ostringstream stream;
    stream << VK_VERSION_MAJOR(version) << "." << VK_VERSION_MINOR(version) << "." << VK_VERSION_PATCH(version);
    return stream.str();
}

} // namespace

int main(int argc, char** argv) noexcept {
    try {
        const std::vector<std::string> available_experiment_ids = enabled_experiment_ids();
        const AppOptions options = ArgumentParser::parse(argc, argv, available_experiment_ids);

        VulkanContext context;
        if (!context.initialize(options.enable_validation, options.device_selection)) {
            std::cerr << "Vulkan initialization failed.\n";
            return 1;
        }

        std::cout << "Using GPU: " << context.selected_device_name() << "\n";
        std::cout << "Validation: " << (options.enable_validation ? "enabled" : "disabled") << "\n";
        std::cout << "GPU timestamps: " << (context.gpu_timestamps_supported() ? "supported" : "not supported") << "\n";
        if (!context.gpu_timestamps_supported()) {
            std::cerr << "GPU timestamp queries are required for this benchmark run.\n";
            context.shutdown();
            return 1;
        }

        BenchmarkRunner runner({.warmup_iterations = options.warmup_iterations,
                                .timed_iterations = options.timed_iterations,
                                .profile_run = options.profile_run});
        std::vector<BenchmarkResult> results;
        std::vector<BenchmarkMeasurementRow> rows;
        VkPhysicalDeviceProperties device_properties{};
        vkGetPhysicalDeviceProperties(context.physical_device(), &device_properties);

        std::vector<const ExperimentDescriptor*> selection;
        std::map<std::string, uint64_t> scratch_bytes;
        for (const std::string& experiment_id : options.selected_experiment_ids) {
            if (options.profile_run > 0) {
                const auto number = experiment_id.substr(0, 2);
                if (number != "21" && number != "22" && number != "23" && number != "33" && number != "34" &&
                    (number < "49" || number > "55")) {
                    std::cerr << "--profile-run supports only experiments 21-23, 33-34 and 49-55.\n";
                    return 1;
                }
            }
            const ExperimentDescriptor* descriptor = find_experiment_descriptor(experiment_id);
            if (descriptor == nullptr) {
                std::cerr << "Unknown experiment id selected after parsing: " << experiment_id << "\n";
                context.shutdown();
                return 1;
            }

            if (!descriptor->enabled) {
                std::cerr << "Experiment is currently disabled: " << descriptor->id << "\n";
                context.shutdown();
                return 1;
            }

            if (descriptor->run == nullptr) {
                std::cerr << "Experiment has no run function: " << descriptor->id << "\n";
                context.shutdown();
                return 1;
            }

            const auto budget =
                options.scratch_size_bytes == 0U ? descriptor->native_default_bytes : options.scratch_size_bytes;
            if (budget < descriptor->minimum_scratch_bytes) {
                std::cerr << "Scratch budget too small for " << descriptor->id << ". Requires at least "
                          << descriptor->minimum_scratch_bytes << " bytes. Omit --size to use experiment defaults.\n";
                return 1;
            }
            std::string support_error;
            if (!VulkanComputeUtils::validate_compute_requirements(
                    device_properties.limits, descriptor->required_local_size, descriptor->required_shared_memory_bytes,
                    support_error)) {
                std::cerr << "Experiment unsupported: " << descriptor->id << " (" << support_error << ").\n";
                return 1;
            }
            selection.push_back(descriptor);
            scratch_bytes.emplace(experiment_id, budget);
        }

        AppOptions run_options = options;
        for (const auto* descriptor : selection) {
            run_options.scratch_size_bytes = scratch_bytes.at(std::string(descriptor->id));
            ExperimentRunOutput run_output{};
            const bool run_ok = descriptor->run(context, runner, run_options, run_output);
            if (!run_ok || !run_output.success) {
                std::cerr << "Experiment failed: " << descriptor->id;
                if (!run_output.error_message.empty()) {
                    std::cerr << " (" << run_output.error_message << ")";
                }
                std::cerr << "\n";
                context.shutdown();
                return 1;
            }

            results.insert(results.end(), run_output.summary_results.begin(), run_output.summary_results.end());
            rows.insert(rows.end(), run_output.rows.begin(), run_output.rows.end());
        }

        BenchmarkExportMetadata metadata{
            .gpu_name = context.selected_device_name(),
            .vulkan_api_version = format_vulkan_version(context.selected_device_api_version()),
            .driver_version = std::to_string(context.selected_device_driver_version()),
            .gpu_device_uuid = context.selected_device_uuid_hex(),
            .validation_enabled = options.enable_validation,
            .gpu_timestamps_supported = context.gpu_timestamps_supported(),
            .warmup_iterations = options.warmup_iterations,
            .timed_iterations = options.timed_iterations,
            .command_line = std::vector<std::string>(argv, argv + argc),
            .shader_binary_directory = PROJECT_SHADER_BINARY_DIR,
            .shader_resolution = "build_directory_only",
            .scratch_bytes_by_experiment = std::move(scratch_bytes),
        };

        if (options.profile_run > 0) {
            metadata.measurement_revision = "algorithm-phase-profile-v1";
        }
        context.shutdown();

        JsonExporter::write_benchmark_results(results, rows, metadata, options.output_path);
        std::cout << "Wrote results to " << options.output_path << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception: " << ex.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "Unhandled non-standard exception.\n";
        return 1;
    }
}
