#include "benchmark_runner.hpp"
#include "experiments/aos_soa_experiment.hpp"
#include "experiments/aosoa_blocked_layout_experiment.hpp"
#include "experiments/gpu_driven_pipeline_blocks_experiment.hpp"
#include "experiments/vec3_vec4_padding_costs_experiment.hpp"
#include "utils/vulkan_compute_utils.hpp"
#include "vulkan_context.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {

template <typename Run, typename Config>
void expect_rejected_updates(Run run, Config modified, uint32_t storage_buffers, std::size_t expected_rows) {
    VulkanContext context;
    if (!context.initialize(false) || !context.gpu_timestamps_supported()) {
        GTEST_SKIP() << "A Vulkan device with timestamps is required.";
    }
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &properties);
    std::string error;
    if (!VulkanComputeUtils::validate_compute_requirements(properties.limits, {256U, 1U, 1U}, 0U, error) ||
        !VulkanComputeUtils::validate_storage_buffer_descriptor_requirements(properties.limits, storage_buffers,
                                                                             error)) {
        GTEST_SKIP() << error;
    }

    const BenchmarkRunner runner({.warmup_iterations = 1, .timed_iterations = 2});
    Config original{};
    original.max_buffer_bytes = 1024U * 1024U;
    modified.max_buffer_bytes = original.max_buffer_bytes;
    const auto control = run(context, runner, original);
    ASSERT_TRUE(control.all_points_correct);
    ASSERT_EQ(control.rows.size(), expected_rows);

    const auto result = run(context, runner, modified);
    ASSERT_FALSE(result.all_points_correct);
    ASSERT_EQ(result.rows.size(), control.rows.size());
    for (std::size_t i = 0; i < result.rows.size(); ++i) {
        const auto& row = result.rows[i];
        SCOPED_TRACE(row.variant);
        EXPECT_EQ(row.variant, control.rows[i].variant);
        EXPECT_EQ(row.problem_size, control.rows[i].problem_size);
        EXPECT_EQ(row.iteration, control.rows[i].iteration);
        EXPECT_TRUE(std::isfinite(row.gpu_ms));
        EXPECT_FALSE(row.correctness_pass);
        EXPECT_NE(row.notes.find("correctness_mismatch"), std::string::npos);
    }
}

TEST(MissingUpdateTests, RejectsUnchangedMassInAosAndSoa) {
    AosSoaExperimentConfig config{};
    config.aos_shader_path = MISSING_UPDATE_SHADER_DIR "/06_aos.comp.spv";
    config.soa_shader_path = MISSING_UPDATE_SHADER_DIR "/06_soa.comp.spv";
    expect_rejected_updates(run_aos_soa_experiment, config, 8U, 4U);
}

TEST(MissingUpdateTests, RejectsUnchangedMassInEveryBlockedLayoutVariant) {
    AosoaBlockedLayoutExperimentConfig config{};
    config.aos_shader_path = MISSING_UPDATE_SHADER_DIR "/07_aos.comp.spv";
    config.soa_shader_path = MISSING_UPDATE_SHADER_DIR "/07_soa.comp.spv";
    config.aosoa_shader_path = MISSING_UPDATE_SHADER_DIR "/07_aosoa_blocked.comp.spv";
    expect_rejected_updates(run_aosoa_blocked_layout_experiment, config, 16U, 12U);
}

TEST(MissingUpdateTests, RejectsUnchangedTimeStepInEveryPaddingLayout) {
    Vec3Vec4PaddingCostsExperimentConfig config{};
    config.vec3_shader_path = MISSING_UPDATE_SHADER_DIR "/09_vec3_padded.comp.spv";
    config.vec4_shader_path = MISSING_UPDATE_SHADER_DIR "/09_vec4.comp.spv";
    config.split_scalars_shader_path = MISSING_UPDATE_SHADER_DIR "/09_split_scalars.comp.spv";
    expect_rejected_updates(run_vec3_vec4_padding_costs_experiment, config, 1U, 18U);
}

TEST(MissingUpdateTests, RejectsMissingInvisibleBucketsInStagedAndFusedPipelines) {
    GpuDrivenPipelineBlocksExperimentConfig config{};
    config.shader_path = MISSING_UPDATE_SHADER_DIR "/44_gpu_driven_pipeline_blocks.comp.spv";
    expect_rejected_updates(run_gpu_driven_pipeline_blocks_experiment, config, 4U, 4U);
}

} // namespace
