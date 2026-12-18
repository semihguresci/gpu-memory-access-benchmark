#ifndef GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_CASE_HPP
#define GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_CASE_HPP

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace Algorithm {

using Words = std::vector<uint32_t>;

struct Dispatch {
    std::string shader; // basename including .comp, without .spv
    std::array<uint32_t, 3> groups{1, 1, 1};
    std::array<uint32_t, 3> local_size{1, 1, 1};
    uint32_t shared_bytes = 0;
    std::array<uint32_t, 8> constants{};
};

struct Case {
    std::string variant;
    std::string baseline;
    uint32_t problem_size = 0;
    uint64_t estimated_bytes = 0;
    uint64_t flops = 0;
    std::string notes;
    Words input_a;
    Words input_b;
    uint32_t workspace_words = 0;
    Words expected;
    std::vector<Dispatch> passes;
};

using Measure = std::function<bool(const Case&)>;
using Experiment = bool (*)(uint64_t scratch_bytes, const Measure& measure);

} // namespace Algorithm

#endif // GPU_MEMORY_LAYOUT_EXPERIMENTS_ALGORITHM_CASE_HPP
