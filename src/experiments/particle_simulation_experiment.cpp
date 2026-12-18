#include "experiments/particle_simulation_experiment.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace Algorithm {
namespace {

constexpr uint32_t kLocalSize = 128;
constexpr uint32_t kMinSide = 8;
// At 1024 cells per side the grid uses 32768 workgroups and a 64 MiB state buffer.
constexpr uint32_t kMaxSide = 1024;
constexpr uint32_t kAverageOccupancy = 4;
constexpr uint32_t kShuffleSeed = 5401;
constexpr int32_t kPositionScale = 8;
constexpr int32_t kVelocityScale = 16384;

struct Particle {
    int32_t x;
    int32_t y;
    int32_t vx;
    int32_t vy;
};

uint64_t required_bytes(uint32_t side) {
    const uint64_t cells = static_cast<uint64_t>(side) * side;
    const uint64_t particles = kAverageOccupancy * cells;
    // State, output and staging each take four words per particle. Add the
    // cell offsets, physical index map and one unused workspace word.
    return sizeof(uint32_t) * ((12U * particles) + cells + 1U + particles + 1U);
}

uint32_t float_word(int32_t value, int32_t scale) {
    return std::bit_cast<uint32_t>(static_cast<float>(value) / static_cast<float>(scale));
}

std::vector<Particle> build_grid(uint32_t side, Words& offsets) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed) Each layout must replay the same initial conditions.
    std::mt19937 generator(5402);
    std::vector<Particle> particles;
    particles.reserve(static_cast<Words::size_type>(side) * side * kAverageOccupancy);
    for (uint32_t cell = 0; cell < side * side; ++cell) {
        const uint32_t first = 2U + ((cell / 2U) % 5U);
        const uint32_t occupancy = cell % 2U == 0 ? first : (2U * kAverageOccupancy) - first;
        const uint32_t shift = generator() % 7U;
        for (uint32_t slot = 0; slot < occupancy; ++slot) {
            // Unique x within a cell. Odd velocity numerators avoid signed-zero ambiguity.
            particles.push_back({
                .x = static_cast<int32_t>(((cell % side) * 8U) + 1U + ((slot + shift) % 7U)),
                .y = static_cast<int32_t>(((cell / side) * 8U) + 1U + (generator() % 7U)),
                .vx = (2 * static_cast<int32_t>(generator() % 1024U)) - 1023,
                .vy = (2 * static_cast<int32_t>(generator() % 1024U)) - 1023,
            });
        }
        offsets[cell + 1U] = static_cast<uint32_t>(particles.size());
    }
    return particles;
}

// Visit each unordered pair once. The shader instead accumulates the two
// directed interactions independently. All CPU arithmetic uses fixed point.
void build_reference(uint32_t side, std::vector<Particle> state, Case& test_case) {
    const Words& offsets = test_case.input_b;
    uint64_t ranges = 0;
    uint64_t candidates = 0;
    uint64_t accepted = 0;
    for (uint32_t cell = 0; cell < side * side; ++cell) {
        const uint32_t x = cell % side;
        const uint32_t y = cell / side;
        const uint32_t left = x == 0 ? 0 : x - 1U;
        const uint32_t right = std::min(side, x + 2U);
        const uint32_t height = 3U - (y == 0 ? 1U : 0U) - (y == side - 1U ? 1U : 0U);
        ranges += static_cast<uint64_t>(right - left) * height * (offsets[cell + 1U] - offsets[cell]);
        for (uint32_t i = offsets[cell]; i < offsets[cell + 1U]; ++i) {
            auto& current = state[i];
            // Earlier rows were already processed. Each remaining neighbor
            // row is one contiguous span of logical IDs.
            for (uint32_t row = y; row < std::min(side, y + 2U); ++row) {
                const uint32_t begin = std::max(i + 1U, offsets[(row * side) + left]);
                const uint32_t end = offsets[(row * side) + right];
                for (uint32_t j = begin; j < end; ++j) {
                    candidates += 2;
                    auto& other = state[j];
                    const int32_t dx = current.x - other.x;
                    const int32_t dy = current.y - other.y;
                    const int32_t weight = (kPositionScale * kPositionScale) - (dx * dx) - (dy * dy);
                    if (weight > 0) {
                        accepted += 2;
                        // delta * (1-r^2) / 16 has denominator 8192.
                        current.vx += 2 * dx * weight;
                        current.vy += 2 * dy * weight;
                        other.vx -= 2 * dx * weight;
                        other.vy -= 2 * dy * weight;
                    }
                }
            }
        }
    }
    test_case.expected.reserve(state.size() * 4U);
    for (const auto& particle : state) {
        constexpr int32_t kRescale = kVelocityScale / kPositionScale;
        // Near the far edge of a 1024-cell grid the final sum can exceed 2^24
        // scaled units. Convert the exact sum once to match the FP32 addition.
        test_case.expected.push_back(float_word((particle.x * kRescale) + particle.vx, kVelocityScale));
        test_case.expected.push_back(float_word((particle.y * kRescale) + particle.vy, kVelocityScale));
        test_case.expected.push_back(float_word(particle.vx, kVelocityScale));
        test_case.expected.push_back(float_word(particle.vy, kVelocityScale));
    }
    // One map lookup, four state reads and four stores per particle. Each
    // visited cell needs two offsets, each non-self candidate a map index and xy.
    test_case.estimated_bytes = sizeof(uint32_t) * ((9ULL * state.size()) + (2U * ranges) + (3U * candidates));
    test_case.flops = (6ULL * state.size()) + (5U * candidates) + (5U * accepted);
    test_case.notes = "grid_side=" + std::to_string(side) + ";radius=1;cell_ranges=" + std::to_string(ranges) +
                      ";candidates=" + std::to_string(candidates) + ";accepted=" + std::to_string(accepted) +
                      ";shuffle_seed=" + std::to_string(kShuffleSeed) + ";grid_build=excluded;steps=1";
}

Words permutation(uint32_t count) {
    Words indices(count);
    std::iota(indices.begin(), indices.end(), 0U);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) Keep the placement reproducible across driver comparisons.
    std::mt19937 generator(kShuffleSeed);
    for (uint32_t remaining = count; remaining > 1; --remaining) {
        std::swap(indices[remaining - 1U], indices[generator() % remaining]);
    }
    return indices;
}

enum class Placement : uint8_t { kScattered, kGrouped, kSpatial };

void make_placement(Placement layout, uint32_t cells, const Words& offsets, Words& placement) {
    if (layout == Placement::kScattered) {
        placement = permutation(cells * kAverageOccupancy);
    } else if (layout == Placement::kGrouped) {
        uint32_t next = 0;
        for (const uint32_t cell : permutation(cells)) {
            for (uint32_t i = offsets[cell]; i < offsets[cell + 1U]; ++i) {
                placement[i] = next++;
            }
        }
    } else {
        std::iota(placement.begin(), placement.end(), 0U);
    }
}

void repack_particles(const Case& source, const Words& placement, uint32_t cells, Words& state, Words& index) {
    const uint32_t count = source.problem_size;
    std::copy_n(source.input_b.begin(), cells + 1U, index.begin());
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t from = source.input_b[cells + 1U + i];
        const uint32_t to = placement[i];
        index[cells + 1U + i] = to;
        for (const uint32_t offset : {0U, count}) {
            const uint32_t src = 2U * (offset + from);
            const uint32_t dst = 2U * (offset + to);
            state[dst] = source.input_a[src];
            state[dst + 1U] = source.input_a[src + 1U];
        }
    }
}

bool measure_grid(uint32_t side, WorkloadConfig config, const Measure& measure) {
    const uint32_t cells = side * side;
    const uint32_t count = cells * kAverageOccupancy;
    Case test_case{};
    test_case.baseline = "scattered_particles";
    test_case.problem_size = count;
    test_case.passes.push_back({.shader = "54_neighbor_step.comp",
                                .groups = {count / kLocalSize, 1, 1},
                                .local_size = {kLocalSize, 1, 1},
                                .constants = {side, count}});
    test_case.input_a.resize(4ULL * count);
    test_case.input_b.resize(cells + 1U + count);
    const auto particles = build_grid(side, test_case.input_b);
    build_reference(side, particles, test_case);

    Words placement;
    const auto pack_initial = [&](Placement layout) {
        make_placement(layout, cells, test_case.input_b, placement);
        for (uint32_t i = 0; i < count; ++i) {
            const auto& particle = particles[i];
            const uint32_t slot = placement[i];
            test_case.input_b[cells + 1U + i] = slot;
            const auto position = 2ULL * slot;
            const auto velocity = 2ULL * (count + slot);
            test_case.input_a[position] = float_word(particle.x, kPositionScale);
            test_case.input_a[position + 1U] = float_word(particle.y, kPositionScale);
            test_case.input_a[velocity] = float_word(particle.vx, kVelocityScale);
            test_case.input_a[velocity + 1U] = float_word(particle.vy, kVelocityScale);
        }
    };

    Words state;
    Words index;
    if (config.profile) {
        pack_initial(Placement::kScattered);
        state.resize(test_case.input_a.size());
        index.resize(test_case.input_b.size());
    } else if (config.reversed) {
        placement.resize(count);
    }
    struct Layout {
        const char* name;
        Placement kind;
    };
    constexpr std::array kLayouts{Layout{.name = "scattered_particles", .kind = Placement::kScattered},
                                  Layout{.name = "grouped_cells", .kind = Placement::kGrouped},
                                  Layout{.name = "spatial_order", .kind = Placement::kSpatial}};
    for (const auto& layout : config.order(kLayouts)) {
        test_case.variant = layout.name;
        test_case.layout_prepare_ns = 0;
        const bool convert = config.profile && layout.kind != Placement::kScattered;
        if (!config.profile) {
            pack_initial(layout.kind);
        } else if (convert) {
            // The input grid and output arrays already exist. Include the temporary
            // cell permutation for grouped cells and the full physical state copy.
            const auto start = std::chrono::steady_clock::now();
            make_placement(layout.kind, cells, test_case.input_b, placement);
            repack_particles(test_case, placement, cells, state, index);
            test_case.layout_prepare_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            test_case.input_a.swap(state);
            test_case.input_b.swap(index);
        }
        if (!measure(test_case)) {
            return false;
        }
        if (convert) {
            // Restore the exact same scattered source, independent of variant order.
            test_case.input_a.swap(state);
            test_case.input_b.swap(index);
        }
    }
    return true;
}

} // namespace

bool particle_simulation(WorkloadConfig config, const Measure& measure) {
    if (config.scratch_bytes < required_bytes(kMinSide)) {
        std::cerr << "Particle simulation needs at least " << required_bytes(kMinSide) << " scratch bytes.\n";
        return false;
    }
    uint32_t side = kMinSide;
    while (side < kMaxSide && required_bytes(2U * side) <= config.scratch_bytes) {
        side *= 2U;
    }
    for (const uint32_t smaller : {32U, 128U, 256U, 512U}) {
        if (!config.profile && smaller < side && !measure_grid(smaller, config, measure)) {
            return false;
        }
    }
    return measure_grid(side, config, measure);
}

} // namespace Algorithm
