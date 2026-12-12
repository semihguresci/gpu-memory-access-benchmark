#ifndef GPU_MEMORY_LAYOUT_UTILS_INPUT_DIGEST_HPP
#define GPU_MEMORY_LAYOUT_UTILS_INPUT_DIGEST_HPP

#include <cstddef>
#include <cstdint>
#include <span>

namespace ExperimentMetrics {

// FNV-1a over the exact ordered input bytes, computed outside the timed interval.
constexpr uint64_t input_digest(std::span<const std::byte> bytes) {
    uint64_t digest = 14695981039346656037ULL;
    for (const std::byte value : bytes) {
        digest = (digest ^ std::to_integer<uint64_t>(value)) * 1099511628211ULL;
    }
    return digest;
}

} // namespace ExperimentMetrics

#endif // GPU_MEMORY_LAYOUT_UTILS_INPUT_DIGEST_HPP
