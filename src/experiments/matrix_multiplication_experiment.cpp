#include "experiments/matrix_multiplication_experiment.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace Algorithm {
namespace {

constexpr uint32_t kTile = 16;
constexpr uint32_t kDepth = 128;
constexpr uint32_t kTileBytes = sizeof(float) * kTile * kTile;
static_assert(kDepth % kTile == 0);

struct Shape {
    uint32_t rows;
    uint32_t columns;
};

struct Staging {
    const char* name;
    bool tile_a;
    bool tile_b;
};

constexpr std::array kShapes{Shape{.rows = 64, .columns = 64},     Shape{.rows = 255, .columns = 257},
                             Shape{.rows = 512, .columns = 512},   Shape{.rows = 1023, .columns = 1025},
                             Shape{.rows = 2048, .columns = 2048}, Shape{.rows = 4096, .columns = 4096}};
constexpr std::array kVariants{Staging{.name = "direct", .tile_a = false, .tile_b = false},
                               Staging{.name = "tile_a", .tile_a = true, .tile_b = false},
                               Staging{.name = "tile_b", .tile_a = false, .tile_b = true},
                               Staging{.name = "tile_both", .tile_a = true, .tile_b = true}};

Words make_matrix(uint32_t count, uint32_t seed) {
    Words matrix(count);
    for (auto& value : matrix) {
        seed ^= seed << 13U;
        seed ^= seed >> 17U;
        seed ^= seed << 5U;
        value = std::bit_cast<uint32_t>(static_cast<float>(static_cast<int>(seed >> 28U) - 8) / 8.0F);
    }
    return matrix;
}

Words multiply(const Words& left, const Words& right, Shape shape) {
    // Multiples of 1/64 with scaled partial sums bounded by 128 * 64.
    // FP32 therefore gives the same bits with separate operations and FMA.
    Words output(static_cast<std::size_t>(shape.rows) * shape.columns);
    std::vector<float> sums(shape.columns);
    for (uint32_t row = 0; row < shape.rows; ++row) {
        std::ranges::fill(sums, 0.0F);
        for (uint32_t inner = 0; inner < kDepth; ++inner) {
            const auto factor = std::bit_cast<float>(left[(row * kDepth) + inner]);
            for (uint32_t col = 0; col < shape.columns; ++col) {
                sums[col] += factor * std::bit_cast<float>(right[(inner * shape.columns) + col]);
            }
        }
        for (uint32_t col = 0; col < shape.columns; ++col) {
            output[(row * shape.columns) + col] = std::bit_cast<uint32_t>(sums[col]);
        }
    }
    return output;
}

void configure_staging(Case& workload, Shape shape, Staging staging) {
    const uint32_t groups_x = (shape.columns + kTile - 1) / kTile;
    const uint32_t groups_y = (shape.rows + kTile - 1) / kTile;
    const uint32_t tiles = static_cast<uint32_t>(staging.tile_a) + static_cast<uint32_t>(staging.tile_b);
    // A tile spans output rows and B spans columns. Incomplete edge groups
    // still load each in-bounds entry of a staged matrix exactly once.
    const uint64_t direct_reads = static_cast<uint64_t>(workload.problem_size) * kDepth;
    const uint64_t a_reads = staging.tile_a ? workload.input_a.size() * groups_x : direct_reads;
    const uint64_t b_reads = staging.tile_b ? workload.input_b.size() * groups_y : direct_reads;

    workload.variant = staging.name;
    workload.estimated_bytes = (a_reads + b_reads + workload.problem_size) * sizeof(float);
    workload.notes = "m=" + std::to_string(shape.rows) + ";n=" + std::to_string(shape.columns) +
                     ";k=" + std::to_string(kDepth) + ";tile_size=" + std::to_string(kTile) +
                     ";a_reads=" + std::to_string(a_reads) + ";b_reads=" + std::to_string(b_reads) +
                     ";barriers_per_group=" + std::to_string(tiles == 0 ? 0 : (2 * (kDepth / kTile)) - 1);
    workload.passes = {Dispatch{.shader = "51_matmul_" + workload.variant + ".comp",
                                .groups = {groups_x, groups_y, 1},
                                .local_size = {kTile, kTile, 1},
                                .shared_bytes = tiles * kTileBytes,
                                .constants = {shape.rows, shape.columns, kDepth}}};
}

} // namespace

bool matrix_multiplication(WorkloadConfig config, const Measure& measure) {
    bool measured = false;
    for (std::size_t index = 0; index < kShapes.size(); ++index) {
        const auto shape = kShapes[config.profile ? kShapes.size() - 1U - index : index];
        const uint32_t a_count = shape.rows * kDepth;
        const uint32_t b_count = kDepth * shape.columns;
        const uint32_t outputs = shape.rows * shape.columns;
        const uint64_t required_words = a_count + b_count + outputs + 1U + std::max({a_count, b_count, outputs});
        if (required_words * sizeof(float) > config.scratch_bytes) {
            if (config.profile) {
                continue;
            }
            break;
        }

        Case workload;
        workload.baseline = "direct";
        workload.problem_size = outputs;
        workload.flops = 2ULL * outputs * kDepth;
        workload.input_a = make_matrix(a_count, 0x659ECFD1U);
        workload.input_b = make_matrix(b_count, 0x35B24A87U);
        workload.expected = multiply(workload.input_a, workload.input_b, shape);
        for (const auto staging : config.order(kVariants)) {
            configure_staging(workload, shape, staging);
            if (!measure(workload)) {
                return false;
            }
        }
        measured = true;
        if (config.profile) {
            break;
        }
    }
    if (!measured) {
        std::cerr << "Matrix multiplication requires space for at least 64x128 times 128x64 and staging.\n";
    }
    return measured;
}

} // namespace Algorithm
