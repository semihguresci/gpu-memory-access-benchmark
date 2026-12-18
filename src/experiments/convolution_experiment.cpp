#include "experiments/convolution_experiment.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace Algorithm {
namespace {

constexpr uint32_t kTile = 16;
constexpr uint64_t kTaps = 9;
constexpr std::array<int, kTaps> kKernel{3, -2, 5, 1, 8, 4, -3, 6, -6};

struct ImageSize {
    uint32_t width;
    uint32_t height;
};

struct Staging {
    const char* name;
    uint32_t side;
};

constexpr std::array kImages{ImageSize{.width = 128, .height = 128},   ImageSize{.width = 511, .height = 513},
                             ImageSize{.width = 1024, .height = 1024}, ImageSize{.width = 1919, .height = 1081},
                             ImageSize{.width = 3840, .height = 2160}, ImageSize{.width = 4096, .height = 4096}};
constexpr std::array kVariants{Staging{.name = "direct", .side = 0}, Staging{.name = "tile_interior", .side = kTile},
                               Staging{.name = "tile_halo", .side = kTile + 2}};

Words make_image(uint32_t pixels) {
    Words image(pixels);
    uint32_t state = 0xD5A932E7U;
    for (auto& pixel : image) {
        state = (state * 1664525U) + 1013904223U;
        pixel = std::bit_cast<uint32_t>(static_cast<float>(state >> 20U) / 4096.0F);
    }
    return image;
}

Words convolve(const Words& image, ImageSize size) {
    const auto width = static_cast<int>(size.width);
    const auto height = static_cast<int>(size.height);
    Words output(image.size());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // Iterate the footprint in raster order and reverse the kernel.
            // The shader instead iterates the kernel and subtracts each offset.
            float sum = 0.0F;
            for (int dy = -1; dy <= 1; ++dy) {
                const int row = std::clamp(y + dy, 0, height - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int col = std::clamp(x + dx, 0, width - 1);
                    const int weight = kKernel[((1 - dy) * 3) + (1 - dx)];
                    sum += std::bit_cast<float>(image[(row * width) + col]) * (static_cast<float>(weight) / 16.0F);
                }
            }
            output[(y * width) + x] = std::bit_cast<uint32_t>(sum);
        }
    }
    return output;
}

uint64_t local_taps(uint32_t extent) {
    // At local coordinate 0 or 15 one of three taps leaves the tile.
    // Count those separately so a partial final tile contributes correctly.
    return (3ULL * extent) - ((extent + kTile - 1) / kTile) - (extent / kTile);
}

void configure_staging(Case& workload, ImageSize size, Staging staging) {
    const uint32_t groups_x = (size.width + kTile - 1) / kTile;
    const uint32_t groups_y = (size.height + kTile - 1) / kTile;
    const uint32_t staged_pixels = staging.side * staging.side;
    const uint64_t staged_reads = static_cast<uint64_t>(staged_pixels) * groups_x * groups_y;
    uint64_t direct_reads = 0;
    if (staging.side == 0) {
        direct_reads = kTaps * workload.problem_size;
    } else if (staging.side == kTile) {
        direct_reads = (kTaps * workload.problem_size) - (local_taps(size.width) * local_taps(size.height));
    }

    workload.variant = staging.name;
    workload.estimated_bytes = (staged_reads + direct_reads + workload.problem_size) * sizeof(float);
    workload.notes = "width=" + std::to_string(size.width) + ";height=" + std::to_string(size.height) +
                     ";kernel=3x3;boundary=clamp;tile_size=" + std::to_string(kTile) +
                     ";staged_side=" + std::to_string(staging.side) + ";staged_reads=" + std::to_string(staged_reads) +
                     ";direct_reads=" + std::to_string(direct_reads) +
                     ";barriers_per_group=" + std::to_string(staging.side == 0 ? 0 : 1);
    workload.passes = {Dispatch{.shader = "52_convolution_" + workload.variant + ".comp",
                                .groups = {groups_x, groups_y, 1},
                                .local_size = {kTile, kTile, 1},
                                .shared_bytes = staged_pixels * static_cast<uint32_t>(sizeof(float)),
                                .constants = {size.width, size.height}}};
}

} // namespace

bool convolution(WorkloadConfig config, const Measure& measure) {
    bool measured = false;
    for (std::size_t index = 0; index < kImages.size(); ++index) {
        const auto size = kImages[config.profile ? kImages.size() - 1U - index : index];
        const uint32_t pixels = size.width * size.height;
        // Input, output, a reusable staging buffer and two unused single-word bindings.
        if (((3ULL * pixels) + 2) * sizeof(float) > config.scratch_bytes) {
            if (config.profile) {
                continue;
            }
            break;
        }

        Case workload;
        workload.baseline = "direct";
        workload.problem_size = pixels;
        workload.flops = 2ULL * kTaps * pixels;
        workload.input_a = make_image(pixels);
        workload.expected = convolve(workload.input_a, size);
        for (const auto staging : config.order(kVariants)) {
            configure_staging(workload, size, staging);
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
        std::cerr << "Convolution requires space for at least a 128x128 image, output and staging.\n";
    }
    return measured;
}

} // namespace Algorithm
