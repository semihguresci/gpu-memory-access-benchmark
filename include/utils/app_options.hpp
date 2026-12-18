#pragma once

#include <string>
#include <vector>
#include <vulkan/vulkan.h>

struct AppOptions {
#if defined(DEFAULT_ENABLE_VULKAN_VALIDATION)
    bool enable_validation = true;
#else
    bool enable_validation = false;
#endif
    std::string experiment = "all";
    std::vector<std::string> selected_experiment_ids;
    int timed_iterations = 20;
    int warmup_iterations = 5;
    int profile_run = 0;
    bool verbose_progress = false;
    // Zero until the runner resolves the experiment default when --size is absent.
    VkDeviceSize scratch_size_bytes = 0;
    std::string output_path = "results/tables/benchmark_results.json";
    // Either a physical-device index ("0", "1", ...) or a case-insensitive
    // substring of a deviceName. Empty selects the first compute-capable device.
    std::string device_selection;
};

class ArgumentParser {
  public:
    static AppOptions parse(int argc, char** argv, const std::vector<std::string>& available_experiment_ids);
};
