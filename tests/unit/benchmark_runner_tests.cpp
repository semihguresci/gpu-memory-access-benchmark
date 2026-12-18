#include "benchmark_runner.hpp"
#include "utils/iteration_profile.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr double kTolerance = 1.0e-9;

std::map<std::string, int64_t> profile_fields(const IterationProfile& profile) {
    std::string notes;
    profile.append_notes(notes);
    std::istringstream input(notes);
    std::map<std::string, int64_t> fields;
    for (std::string field; std::getline(input, field, ';');) {
        const auto split = field.find('=');
        if (split == std::string::npos) {
            ADD_FAILURE() << "Invalid profile field: " << field;
            continue;
        }
        EXPECT_TRUE(fields.emplace(field.substr(0, split), std::stoll(field.substr(split + 1U))).second);
    }
    return fields;
}

} // namespace

TEST(BenchmarkRunnerTests, ProfilingIsOptInAndAlternatesOrderAcrossRuns) {
    const BenchmarkRunner standard(BenchmarkConfig{});
    EXPECT_EQ(standard.profile_run(), 0);
    EXPECT_FALSE(standard.profile_reversed());
    IterationProfile disabled(standard.profile_run());
    disabled.mark_prepare();
    disabled.mark_dispatch();
    disabled.mark_validation();
    std::string notes = "baseline=scalar";
    disabled.append_notes(notes);
    EXPECT_EQ(notes, "baseline=scalar");

    for (int run = 1; run <= 4; ++run) {
        const BenchmarkRunner runner(BenchmarkConfig{.profile_run = run});
        EXPECT_EQ(runner.profile_run(), run);
        EXPECT_EQ(runner.profile_reversed(), run == 2 || run == 4);
    }
}

TEST(BenchmarkRunnerTests, ProfileOmitsUnusedPhasesAndAccountsForTheFullWallTime) {
    for (const bool staged : {false, true}) {
        IterationProfile profile(2);
        profile.mark_prepare();
        if (staged) {
            profile.mark_reference();
            profile.mark_upload();
        }
        profile.mark_dispatch();
        if (staged) {
            profile.mark_readback();
        }
        profile.mark_validation();

        const auto fields = profile_fields(profile);
        EXPECT_EQ(fields.at("profile_run"), 2);
        EXPECT_GT(fields.at("profile_start_ns"), 0);
        EXPECT_GT(fields.at("profile_end_ns"), 0);
        int64_t elapsed = fields.at("prepare_ns") + fields.at("dispatch_wall_ns") + fields.at("validation_ns");
        for (const char* phase : {"reference_ns", "upload_wall_ns", "readback_wall_ns"}) {
            ASSERT_EQ(fields.contains(phase), staged);
            if (staged) {
                elapsed += fields.at(phase);
            }
        }
        EXPECT_EQ(elapsed, fields.at("full_wall_ns"));
    }
}

TEST(BenchmarkRunnerTests, SummarizeSamplesComputesExpectedStatistics) {
    const std::vector<double> samples = {1.0, 2.0, 3.0, 4.0};

    const BenchmarkResult result = BenchmarkRunner::summarize_samples("case", samples);

    EXPECT_EQ(result.experiment_name, "case");
    EXPECT_EQ(result.sample_count, 4);
    EXPECT_NEAR(result.average_ms, 2.5, kTolerance);
    EXPECT_NEAR(result.min_ms, 1.0, kTolerance);
    EXPECT_NEAR(result.max_ms, 4.0, kTolerance);
    EXPECT_NEAR(result.median_ms, 2.5, kTolerance);
    EXPECT_NEAR(result.p95_ms, 3.85, kTolerance);
}

TEST(BenchmarkRunnerTests, SummarizeSamplesFiltersNonFiniteValues) {
    const std::vector<double> samples = {
        1.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        3.0,
    };

    const BenchmarkResult result = BenchmarkRunner::summarize_samples("filtered", samples);

    EXPECT_EQ(result.sample_count, 2);
    EXPECT_NEAR(result.average_ms, 2.0, kTolerance);
    EXPECT_NEAR(result.min_ms, 1.0, kTolerance);
    EXPECT_NEAR(result.max_ms, 3.0, kTolerance);
    EXPECT_NEAR(result.median_ms, 2.0, kTolerance);
    EXPECT_NEAR(result.p95_ms, 2.9, kTolerance);
}

TEST(BenchmarkRunnerTests, SummarizeSamplesReturnsNanForNoFiniteSamples) {
    const std::vector<double> samples = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
    };

    const BenchmarkResult result = BenchmarkRunner::summarize_samples("empty", samples);

    EXPECT_EQ(result.sample_count, 0);
    EXPECT_TRUE(std::isnan(result.average_ms));
    EXPECT_TRUE(std::isnan(result.min_ms));
    EXPECT_TRUE(std::isnan(result.max_ms));
    EXPECT_TRUE(std::isnan(result.median_ms));
    EXPECT_TRUE(std::isnan(result.p95_ms));
}

TEST(BenchmarkRunnerTests, RunTimedUsesConfiguredWarmupAndTimedIterations) {
    constexpr int warmup_iterations = 2;
    constexpr int timed_iterations = 3;

    const BenchmarkRunner runner(
        BenchmarkConfig{.warmup_iterations = warmup_iterations, .timed_iterations = timed_iterations});

    int invocation_count = 0;
    const BenchmarkResult result = runner.run_timed("timed", [&]() {
        ++invocation_count;
        return static_cast<double>(invocation_count);
    });

    EXPECT_EQ(runner.warmup_iterations(), warmup_iterations);
    EXPECT_EQ(runner.timed_iterations(), timed_iterations);
    EXPECT_EQ(invocation_count, warmup_iterations + timed_iterations);
    EXPECT_EQ(result.sample_count, timed_iterations);
    EXPECT_NEAR(result.min_ms, 3.0, kTolerance);
    EXPECT_NEAR(result.max_ms, 5.0, kTolerance);
    EXPECT_NEAR(result.average_ms, 4.0, kTolerance);
    EXPECT_NEAR(result.median_ms, 4.0, kTolerance);
    EXPECT_NEAR(result.p95_ms, 4.9, kTolerance);
}
