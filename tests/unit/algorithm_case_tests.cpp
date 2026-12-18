#include "experiments/algorithm_case.hpp"
#include "experiments/convolution_experiment.hpp"
#include "experiments/matrix_multiplication_experiment.hpp"
#include "experiments/neural_network_inference_experiment.hpp"
#include "experiments/particle_simulation_experiment.hpp"
#include "experiments/saxpy_experiment.hpp"
#include "experiments/sparse_matrix_multiplication_experiment.hpp"
#include "experiments/vector_addition_experiment.hpp"
#include "experiments/vector_workload.hpp"
#include "utils/scalar_type_width_utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

using Algorithm::Case;
using Algorithm::Experiment;
using Cases = std::map<std::string, Case>;

Cases collect(Experiment generate, uint64_t budget, uint32_t problem_size = 0) {
    Cases cases;
    EXPECT_TRUE(generate({.scratch_bytes = budget}, [&](const Case& workload) {
        if (problem_size == 0 || problem_size == workload.problem_size) {
            EXPECT_TRUE(cases.emplace(workload.variant, workload).second);
        }
        return true;
    }));
    EXPECT_FALSE(cases.empty());
    for (const auto& [variant, workload] : cases) {
        SCOPED_TRACE(variant);
        const auto& baseline = cases.at(workload.baseline);
        EXPECT_EQ(workload.problem_size, baseline.problem_size);
        EXPECT_EQ(workload.flops, baseline.flops);
        EXPECT_EQ(workload.expected, baseline.expected);
        EXPECT_FALSE(workload.expected.empty());
        EXPECT_FALSE(workload.passes.empty());
    }
    return cases;
}

float fp32(uint32_t word) {
    return std::bit_cast<float>(word);
}

} // namespace

TEST(AlgorithmCaseTests, EnforcesMinimumBudgetsAndStopsOnFirstFailure) {
    struct Study {
        Experiment generate;
        uint64_t minimum;
        uint32_t variants;
    };
    constexpr std::array kStudies{
        Study{.generate = Algorithm::vector_addition, .minimum = 65536, .variants = 2},
        Study{.generate = Algorithm::saxpy, .minimum = 65536, .variants = 6},
        Study{.generate = Algorithm::matrix_multiplication, .minimum = 114692, .variants = 4},
        Study{.generate = Algorithm::convolution, .minimum = 196616, .variants = 3},
        Study{.generate = Algorithm::sparse_matrix_multiplication, .minimum = 51212, .variants = 3},
        Study{.generate = Algorithm::particle_simulation, .minimum = 13576, .variants = 3},
        Study{.generate = Algorithm::neural_network_inference, .minimum = 65536, .variants = 4},
    };
    for (const auto& study : kStudies) {
        SCOPED_TRACE(study.minimum);
        uint32_t calls = 0;
        const auto abort_measurement = [&](const Case&) {
            ++calls;
            return false;
        };
        EXPECT_FALSE(study.generate({.scratch_bytes = study.minimum - 1}, abort_measurement));
        EXPECT_EQ(calls, 0U);
        EXPECT_FALSE(study.generate({.scratch_bytes = study.minimum}, abort_measurement));
        EXPECT_EQ(calls, 1U);

        calls = 0;
        EXPECT_TRUE(study.generate({.scratch_bytes = study.minimum}, [&](const Case& workload) {
            ++calls;
            const auto a = std::max<std::size_t>(1, workload.input_a.size());
            const auto b = std::max<std::size_t>(1, workload.input_b.size());
            const auto out = workload.expected.size();
            const auto staging = std::max({a, b, out});
            const auto words = a + b + out + staging + std::max(1U, workload.workspace_words);
            EXPECT_LE(words * sizeof(uint32_t), study.minimum);
            return true;
        }));
        EXPECT_EQ(calls, study.variants);
    }
}

TEST(AlgorithmCaseTests, ProfilingOnlyReordersTheLargestCasesAndChargesActualConversions) {
    constexpr uint64_t kBudget = 1024ULL * 1024ULL;
    for (const auto generate : {Algorithm::vector_addition, Algorithm::saxpy, Algorithm::matrix_multiplication,
                                Algorithm::convolution, Algorithm::sparse_matrix_multiplication,
                                Algorithm::particle_simulation, Algorithm::neural_network_inference}) {
        std::vector<Case> normal;
        ASSERT_TRUE(generate({.scratch_bytes = kBudget}, [&](const Case& workload) {
            normal.push_back(workload);
            return true;
        }));
        ASSERT_FALSE(normal.empty());
        const auto largest = std::ranges::max_element(normal, {}, &Case::problem_size)->problem_size;
        std::erase_if(normal, [largest](const Case& workload) {
            return workload.problem_size != largest;
        });
        SCOPED_TRACE(normal.front().variant);

        for (const bool reversed : {false, true}) {
            SCOPED_TRACE(reversed);
            std::vector<Case> profile;
            ASSERT_TRUE(
                generate({.scratch_bytes = kBudget, .profile = true, .reversed = reversed}, [&](const Case& workload) {
                    profile.push_back(workload);
                    return true;
                }));
            ASSERT_EQ(profile.size(), normal.size());
            int64_t packing_ns = 0;
            for (std::size_t i = 0; i < profile.size(); ++i) {
                const auto& actual = profile[i];
                const auto& reference = normal[reversed ? normal.size() - 1U - i : i];
                SCOPED_TRACE(reference.variant);
                EXPECT_EQ(actual.variant, reference.variant);
                EXPECT_EQ(actual.baseline, reference.baseline);
                EXPECT_EQ(actual.problem_size, largest);
                EXPECT_EQ(actual.input_a, reference.input_a);
                EXPECT_EQ(actual.input_b, reference.input_b);
                EXPECT_EQ(actual.expected, reference.expected);
                EXPECT_EQ(actual.estimated_bytes, reference.estimated_bytes);
                EXPECT_EQ(actual.flops, reference.flops);
                const bool repacked =
                    generate == Algorithm::sparse_matrix_multiplication || generate == Algorithm::particle_simulation;
                if (actual.variant.starts_with("fp16_")) {
                    // Both activation paths reuse the same single weight conversion.
                    EXPECT_GT(actual.layout_prepare_ns, 0);
                    if (packing_ns != 0) {
                        EXPECT_EQ(actual.layout_prepare_ns, packing_ns);
                    }
                    packing_ns = actual.layout_prepare_ns;
                } else if (repacked && actual.variant != actual.baseline) {
                    EXPECT_GT(actual.layout_prepare_ns, 0);
                } else {
                    EXPECT_EQ(actual.layout_prepare_ns, 0);
                }
            }
        }
    }
}

TEST(AlgorithmCaseTests, LargerVectorsRetainMatchedSizesAndRespectTheScalarDispatchLimit) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const std::vector<uint32_t> previous{65536U, 1048576U, 8388604U};
    EXPECT_EQ(Algorithm::vector_sizes(128U * kMiB), previous);
    auto expanded = previous;
    expanded.push_back(65535U * 256U);
    EXPECT_EQ(Algorithm::vector_sizes(256U * kMiB), expanded);
    EXPECT_EQ(Algorithm::vector_sizes(512U * kMiB), expanded);
}

TEST(AlgorithmCaseTests, VectorWidthChangesDispatchSizeAndSaxpyDepthChangesArithmeticOnly) {
    for (const auto generate : {Algorithm::vector_addition, Algorithm::saxpy}) {
        const auto cases = collect(generate, 65536);
        const bool add = generate == Algorithm::vector_addition;
        EXPECT_EQ(cases.size(), add ? 2U : 6U);
        for (const auto& [name, workload] : cases) {
            SCOPED_TRACE(name);
            const auto& scalar = cases.at(workload.baseline);
            EXPECT_EQ(workload.input_a, scalar.input_a);
            EXPECT_EQ(workload.input_b, scalar.input_b);
            ASSERT_EQ(workload.passes.size(), 1U);
            const auto& pass = workload.passes.front();
            const uint32_t width = name.starts_with("vec4") ? 4U : 1U;
            EXPECT_EQ(pass.constants[0] * width, workload.problem_size);
            EXPECT_EQ(pass.groups[0], (pass.constants[0] + 255U) / 256U);
            EXPECT_EQ(pass.local_size[0], 256U);
            EXPECT_EQ(workload.estimated_bytes, 12ULL * workload.problem_size);
            const uint32_t steps = pass.constants[1];
            ASSERT_TRUE(steps == 1 || steps == 4 || steps == 16);
            const std::string suffix = add ? "" : "_r" + std::to_string(steps);
            EXPECT_EQ(workload.baseline, "scalar" + suffix);
            EXPECT_EQ(name, (width == 1U ? "scalar" : "vec4") + suffix);
            EXPECT_EQ(workload.flops, (add ? 1ULL : 2ULL * steps) * workload.problem_size);
            for (uint32_t i = 0; i < workload.problem_size; ++i) {
                float result = fp32(workload.input_a.at(i));
                const float y = fp32(workload.input_b.at(i));
                for (uint32_t j = 0; j < steps; ++j) {
                    result = (add ? result : result * 0.5F) + y;
                }
                ASSERT_EQ(workload.expected.at(i), std::bit_cast<uint32_t>(result));
            }
        }
    }
}

TEST(AlgorithmCaseTests, PartialMatrixGroupsCountEachStagedOperandSeparately) {
    const auto cases = collect(Algorithm::matrix_multiplication, 786428, 255 * 257);
    const auto& direct = cases.at("direct");
    EXPECT_EQ(direct.flops, 16776960U);
    EXPECT_EQ(direct.estimated_bytes, 67369980U);
    EXPECT_EQ(cases.at("tile_a").estimated_bytes, 36035580U);
    EXPECT_EQ(cases.at("tile_b").estimated_bytes, 35921404U);
    EXPECT_EQ(cases.at("tile_both").estimated_bytes, 4587004U);
    for (const auto& [name, workload] : cases) {
        EXPECT_EQ(workload.baseline, "direct");
        EXPECT_EQ(workload.input_a, direct.input_a);
        EXPECT_EQ(workload.input_b, direct.input_b);
        const auto& pass = workload.passes.at(0);
        EXPECT_EQ(pass.groups, (std::array<uint32_t, 3>{17, 16, 1}));
        EXPECT_EQ(pass.shared_bytes, name == "direct" ? 0U : (name == "tile_both" ? 2048U : 1024U));
    }
    float corner = 0;
    for (uint32_t k = 0; k < 128; ++k) {
        corner += fp32(direct.input_a.at((254 * 128) + k)) * fp32(direct.input_b.at((k * 257) + 256));
    }
    EXPECT_EQ(direct.expected.back(), std::bit_cast<uint32_t>(corner));
}

TEST(AlgorithmCaseTests, ConvolutionCountsHaloFallbacksAndClampsTheReversedKernel) {
    const auto cases = collect(Algorithm::convolution, 3145724, 511 * 513);
    const auto& direct = cases.at("direct");
    EXPECT_EQ(direct.flops, 4718574U);
    EXPECT_EQ(direct.estimated_bytes, 10485720U);
    EXPECT_EQ(cases.at("tile_interior").estimated_bytes, 2899944U);
    EXPECT_EQ(cases.at("tile_halo").estimated_bytes, 2417148U);
    EXPECT_EQ(cases.at("tile_interior").passes.at(0).shared_bytes, 1024U);
    EXPECT_EQ(cases.at("tile_halo").passes.at(0).shared_bytes, 1296U);
    for (const auto& [name, workload] : cases) {
        SCOPED_TRACE(name);
        EXPECT_EQ(workload.baseline, "direct");
        EXPECT_EQ(workload.input_a, direct.input_a);
        EXPECT_EQ(workload.passes.at(0).groups, (std::array<uint32_t, 3>{32, 33, 1}));
    }
    const auto& image = direct.input_a;
    const float top = (12 * fp32(image.at(0))) - (2 * fp32(image.at(1)));
    const float bottom = 3 * (fp32(image.at(511)) + fp32(image.at(512)));
    EXPECT_EQ(direct.expected.at(0), std::bit_cast<uint32_t>((top + bottom) / 16.0F));
}

TEST(AlgorithmCaseTests, SparseRowPermutationsPreserveAllDotProducts) {
    const auto cases = collect(Algorithm::sparse_matrix_multiplication, 51212);
    EXPECT_NE(cases.at("scattered_rows").input_b, cases.at("blocked_rows").input_b);
    EXPECT_NE(cases.at("blocked_rows").input_b, cases.at("local_rows").input_b);
    for (const auto& [name, workload] : cases) {
        SCOPED_TRACE(name);
        EXPECT_EQ(workload.baseline, "scattered_rows");
        EXPECT_EQ(workload.estimated_bytes, 221184U);
        EXPECT_EQ(workload.flops, 32768U);
        EXPECT_EQ(workload.passes.at(0).groups[0], 16U);
        const auto& csr = workload.input_a;
        ASSERT_EQ(csr.at(256), 2048U);
        for (uint32_t i = 0; i < 2048; ++i) {
            const uint32_t row = i / 8;
            float sum = 0;
            for (uint32_t j = csr.at(row); j < csr.at(row + 1U); ++j) {
                const uint32_t column = csr.at(257 + (2 * j));
                sum += fp32(csr.at(258 + (2 * j))) * fp32(workload.input_b.at((column * 8) + (i % 8)));
            }
            ASSERT_EQ(workload.expected.at(i), std::bit_cast<uint32_t>(sum));
        }
    }
}

TEST(AlgorithmCaseTests, ParticleGridMatchesAnAllPairsUpdateAcrossPlacements) {
    const auto cases = collect(Algorithm::particle_simulation, 13576);
    const auto& spatial = cases.at("spatial_order");
    EXPECT_NE(spatial.input_a, cases.at("grouped_cells").input_a);
    EXPECT_NE(spatial.input_a, cases.at("scattered_particles").input_a);
    for (const auto& [name, workload] : cases) {
        SCOPED_TRACE(name);
        EXPECT_EQ(workload.baseline, "scattered_particles");
        EXPECT_EQ(workload.estimated_bytes, spatial.estimated_bytes);
        EXPECT_EQ(workload.passes.at(0).groups[0], 2U);
        const auto state = [&](uint32_t id, uint32_t component) {
            const auto slot = workload.input_b.at(65U + id);
            return fp32(workload.input_a.at((2U * slot) + component));
        };
        for (uint32_t i = 0; i < 256; ++i) {
            const float x = state(i, 0);
            const float y = state(i, 1);
            float vx = state(i, 512);
            float vy = state(i, 513);
            for (uint32_t j = 0; j < 256; ++j) {
                const float dx = x - state(j, 0);
                const float dy = y - state(j, 1);
                const float strength = std::max(0.0F, 1.0F - (dx * dx) - (dy * dy)) / 16.0F;
                vx += dx * strength;
                vy += dy * strength;
            }
            const auto base = 4ULL * i;
            ASSERT_EQ(workload.expected.at(base), std::bit_cast<uint32_t>(x + vx));
            ASSERT_EQ(workload.expected.at(base + 1), std::bit_cast<uint32_t>(y + vy));
            ASSERT_EQ(workload.expected.at(base + 2), std::bit_cast<uint32_t>(vx));
            ASSERT_EQ(workload.expected.at(base + 3), std::bit_cast<uint32_t>(vy));
        }
    }
}

TEST(AlgorithmCaseTests, InferenceSeparatesWeightPackingFromReluFusion) {
    const auto cases = collect(Algorithm::neural_network_inference, 65536);
    const auto& split = cases.at("fp32_split");
    const auto& packed = cases.at("fp16_split");
    ASSERT_EQ(split.input_b.size(), 1536U);
    ASSERT_EQ(packed.input_b.size(), 768U);
    for (uint32_t i = 0; i < 1536; ++i) {
        const auto bits = ScalarTypeWidthUtils::read_u16_lane(packed.input_b.at(i / 2), i % 2);
        EXPECT_EQ(std::bit_cast<uint32_t>(ScalarTypeWidthUtils::half_bits_to_float(bits)), split.input_b.at(i));
    }
    for (const auto& [name, workload] : cases) {
        SCOPED_TRACE(name);
        const bool fused = name.ends_with("_fused");
        const bool half = name.starts_with("fp16");
        EXPECT_EQ(workload.baseline, half && fused ? "fp16_split" : "fp32_split");
        EXPECT_EQ(workload.input_a, split.input_a);
        EXPECT_EQ(workload.input_b, half ? packed.input_b : split.input_b);
        EXPECT_EQ(workload.flops, 3072ULL * split.problem_size);
        const uint64_t per_sample = (half ? 9408U : 12480U) + (fused ? 0U : 256U);
        EXPECT_EQ(workload.estimated_bytes, per_sample * split.problem_size);
        ASSERT_EQ(workload.passes.size(), fused ? 2U : 3U);
        EXPECT_EQ(workload.passes.front().constants[2], fused ? 1U : 0U);
        EXPECT_EQ(workload.passes.back().constants[1], 1U);
        EXPECT_EQ(workload.workspace_words, 32U * split.problem_size);
        EXPECT_EQ(workload.expected.size(), 16U * split.problem_size);
    }
}
