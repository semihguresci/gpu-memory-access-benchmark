#include "benchmark_runner.hpp"
#include "experiments/algorithm_runner.hpp"
#include "experiments/block_reorder_factorial_experiment.hpp"
#include "experiments/buffer_vs_image_representation_experiment.hpp"
#include "experiments/dependent_load_latency_experiment.hpp"
#include "experiments/device_local_vs_host_visible_heap_placement_experiment.hpp"
#include "experiments/occupancy_modeling_experiment.hpp"
#include "experiments/vector_addition_experiment.hpp"
#include "utils/vulkan_compute_utils.hpp"
#include "vulkan_context.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>

namespace {

constexpr std::size_t kBufferBytes = 32ULL * 1024U;

class OutputFreshnessTests : public ::testing::Test {
  protected:
    void SetUp() override {
        if (!context.initialize(false) || !context.gpu_timestamps_supported()) {
            GTEST_SKIP() << "A Vulkan device with timestamps is required.";
        }
        vkGetPhysicalDeviceProperties(context.physical_device(), &properties);
        std::string error;
        if (!VulkanComputeUtils::validate_compute_requirements(properties.limits, {256U, 1U, 1U}, 0U, error)) {
            GTEST_SKIP() << error;
        }
    }

    void expect_submission_failure(const auto& run, std::size_t failed_call, std::size_t completed_rows = 0U) {
        SCOPED_TRACE(failed_call);
        std::size_t calls = 0;
        context.intercept_measurement = [&]() -> std::optional<double> {
            if (++calls >= failed_call) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return std::nullopt;
        };
        const BenchmarkRunner runner({.warmup_iterations = 0, .timed_iterations = 1});
        const auto output = run(runner);
        context.intercept_measurement = {};
        EXPECT_EQ(calls, failed_call);
        EXPECT_FALSE(output.all_points_correct);
        EXPECT_EQ(output.rows.size(), completed_rows);
        for (const auto& row : output.rows) {
            EXPECT_TRUE(row.correctness_pass) << row.variant;
        }
    }

    VulkanContext context;
    VkPhysicalDeviceProperties properties{};
};

TEST_F(OutputFreshnessTests, AlgorithmRejectsSkippedDispatchOrReadbackAfterSuccessfulWarmup) {
    const BenchmarkRunner runner({.warmup_iterations = 1, .timed_iterations = 1});
    // Two uploads, then preparation, dispatch and readback for each iteration.
    for (const auto skipped : {7U, 8U}) {
        SCOPED_TRACE(skipped);
        std::size_t submissions = 0;
        context.intercept_measurement = [&]() -> std::optional<double> {
            if (++submissions == skipped) {
                return 0.1;
            }
            return std::nullopt;
        };
        ExperimentRunOutput output;
        EXPECT_FALSE(Algorithm::run(context, runner, {.id = "49_vector_addition", .scratch_size_bytes = 65536,
                                                      .verbose_progress = false},
                                    Algorithm::vector_addition, output));
        context.intercept_measurement = {};
        EXPECT_EQ(submissions, 8U);
        EXPECT_NE(output.error_message.find("mismatched word"), std::string::npos);
        EXPECT_TRUE(output.rows.empty());
    }
}

TEST_F(OutputFreshnessTests, RejectsNoopVariantAfterCorrectVariantPopulatesOutput) {
    std::string error;
    if (!VulkanComputeUtils::validate_compute_requirements(properties.limits, {256U, 1U, 1U}, 32768U, error)) {
        GTEST_SKIP() << error;
    }
    const std::filesystem::path noop_shader = std::filesystem::path(PROJECT_SHADER_BINARY_DIR) / "01_noop.comp.spv";
    ASSERT_TRUE(std::filesystem::exists(noop_shader));
    const BenchmarkRunner runner({.warmup_iterations = 1, .timed_iterations = 2});
    const auto output = run_occupancy_modeling_experiment(context, runner,
                                                          {.max_buffer_bytes = kBufferBytes,
                                                           .scratch_size_bytes = 4U * kBufferBytes,
                                                           .low_smem_shader_path = {},
                                                           .medium_smem_shader_path = noop_shader.string(),
                                                           .high_smem_shader_path = {}});
    ASSERT_EQ(output.rows.size(), 12U);
    EXPECT_FALSE(output.all_points_correct);
    std::size_t direct_noops = 0;
    std::size_t staged_noops = 0;
    for (const auto& row : output.rows) {
        if (row.variant == "medium_smem") {
            ++direct_noops;
            EXPECT_FALSE(row.correctness_pass);
        } else if (row.variant == "medium_smem_staged") {
            ++staged_noops;
            EXPECT_FALSE(row.correctness_pass);
        } else {
            EXPECT_TRUE(row.correctness_pass) << row.variant;
        }
    }
    EXPECT_EQ(direct_noops, 2U);
    EXPECT_EQ(staged_noops, 2U);
}

TEST_F(OutputFreshnessTests, RejectsStagedWarmupOutputWhenTimedKernelIsSkipped) {
    std::size_t calls = 0;
    context.intercept_measurement = [&]() -> std::optional<double> {
        // Two direct dispatches, a complete staged warmup, then the timed upload and kernel.
        if (++calls == 7U) {
            return 0.1;
        }
        return std::nullopt;
    };
    const BenchmarkRunner runner({.warmup_iterations = 1, .timed_iterations = 1});
    const auto output = run_device_local_vs_host_visible_heap_placement_experiment(
        context, runner,
        {.max_buffer_bytes = kBufferBytes, .scratch_size_bytes = 6U * kBufferBytes, .shader_path = {}});
    context.intercept_measurement = {};
    EXPECT_FALSE(output.all_points_correct);
    ASSERT_EQ(output.rows.size(), 10U);
    ASSERT_EQ(output.rows[1].variant, "device_local_staged");
    EXPECT_EQ(output.rows[1].dispatch_count, 1U);
    for (const auto& row : output.rows) {
        EXPECT_EQ(row.correctness_pass, row.variant != "device_local_staged") << row.variant;
    }
}

TEST_F(OutputFreshnessTests, DependentLoadStopsAtFailedSubmission) {
    const auto run = [this](const BenchmarkRunner& runner) {
        return run_dependent_load_latency_experiment(
            context, runner,
            {.max_buffer_bytes = kBufferBytes, .scratch_size_bytes = 4U * kBufferBytes, .shader_path = {}});
    };
    // Table upload, output refill, dispatch, readback.
    for (std::size_t call = 1; call <= 4U; ++call) {
        expect_submission_failure(run, call);
    }
}

TEST_F(OutputFreshnessTests, BlockReorderStopsAtFailedSubmission) {
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(context.physical_device(), &properties2);
    constexpr VkSubgroupFeatureFlags kRequired = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT;
    if ((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0U ||
        (subgroup.supportedOperations & kRequired) != kRequired || !std::has_single_bit(subgroup.subgroupSize) ||
        subgroup.subgroupSize < 2U || subgroup.subgroupSize > 256U ||
        properties.limits.maxComputeSharedMemorySize < 2048U) {
        GTEST_SKIP() << "Device lacks the required block-reorder subgroup or shared memory support.";
    }
    const auto run = [this](const BenchmarkRunner& runner) {
        constexpr std::size_t kEvictionBytes = 64ULL * 1024U * 1024U;
        return run_block_reorder_factorial_experiment(context, runner,
                                                      {.max_buffer_bytes = kBufferBytes,
                                                       .scratch_size_bytes = kEvictionBytes + (5U * kBufferBytes),
                                                       .shader_path = {},
                                                       .sweep_shader_path = {}});
    };
    // Source and permutation uploads, residency preparation, output refill, dispatch, readback.
    for (std::size_t call = 1; call <= 6U; ++call) {
        expect_submission_failure(run, call);
    }
    // The following evicted case starts with a sweep instead of a prime dispatch.
    expect_submission_failure(run, 7U, 1U);
}

TEST_F(OutputFreshnessTests, BufferAndImageRepresentationsStopAtFailedSubmission) {
    VkFormatProperties format{};
    vkGetPhysicalDeviceFormatProperties(context.physical_device(), VK_FORMAT_R32_UINT, &format);
    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((format.optimalTilingFeatures & kRequired) != kRequired || properties.limits.maxImageDimension2D < 1024U) {
        GTEST_SKIP() << "Device lacks the required R32_UINT image support.";
    }
    const auto run = [this](const BenchmarkRunner& runner) {
        return run_buffer_vs_image_representation_experiment(context, runner,
                                                             {.max_buffer_bytes = kBufferBytes,
                                                              .scratch_size_bytes = 7U * kBufferBytes,
                                                              .row_buffer_shader_path = {},
                                                              .column_buffer_shader_path = {},
                                                              .storage_image_shader_path = {},
                                                              .sampled_image_shader_path = {}});
    };
    // Each representation runs two refill/dispatch/readback triples. Image uploads also
    // require a transition before and after the copy. Only completed rows may survive.
    std::size_t call = 1;
    std::size_t completed_rows = 0;
    for (const std::size_t upload_stages : {1U, 1U, 3U, 3U}) {
        for (std::size_t stage = 0; stage < upload_stages; ++stage) {
            expect_submission_failure(run, call++, completed_rows);
        }
        for (std::size_t mode = 0; mode < 2U; ++mode) {
            for (std::size_t stage = 0; stage < 3U; ++stage) {
                expect_submission_failure(run, call++, completed_rows);
            }
            ++completed_rows;
        }
    }
}

} // namespace
