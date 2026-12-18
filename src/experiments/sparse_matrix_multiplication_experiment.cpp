#include "experiments/sparse_matrix_multiplication_experiment.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

namespace Algorithm {
namespace {

constexpr uint32_t kLocalSize = 128;
constexpr uint32_t kColumns = 8;
constexpr uint32_t kAverageNnz = 8;
constexpr uint32_t kMinRows = 256;
constexpr uint32_t kMaxRows = 524288;
constexpr uint32_t kShuffleSeed = 5301;

uint64_t required_bytes(uint32_t rows) {
    // CSR offsets + (column, weight) pairs. The staging buffer is as large as CSR.
    const uint64_t csr_words = rows + 1U + (2ULL * kAverageNnz * rows);
    return sizeof(uint32_t) * ((2U * csr_words) + (2ULL * rows * kColumns) + 1U);
}

Words row_placement(uint32_t rows, uint32_t block_rows) {
    Words blocks(rows / block_rows);
    std::iota(blocks.begin(), blocks.end(), 0U);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) Keep the placement reproducible across driver comparisons.
    std::mt19937 generator(kShuffleSeed);
    for (uint32_t count = rows / block_rows; count > 1; --count) {
        std::swap(blocks[count - 1U], blocks[generator() % count]);
    }
    Words placement(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        placement[row] = (blocks[row / block_rows] * block_rows) + (row % block_rows);
    }
    return placement;
}

// Evaluate the unpermuted problem in integer numerators before packing either
// operand. FP32 represents every partial dot product exactly.
Words build_csr_and_reference(uint32_t rows, const Words& rhs, Case& test_case) {
    Words logical_columns;
    logical_columns.reserve(static_cast<Words::size_type>(rows) * kAverageNnz);
    auto& csr = test_case.input_a;
    csr.resize(rows + 1U + (2U * rows * kAverageNnz));
    for (uint32_t row = 0; row < rows; ++row) {
        // Adjacent rows have complementary lengths, for exactly 16 entries per pair.
        const uint32_t first = 2U + ((row / 2U * 7U) % 13U);
        const uint32_t length = row % 2U == 0 ? first : (2U * kAverageNnz) - first;
        const uint32_t step = 1U + (2U * (row % 4U));
        std::array<uint32_t, kColumns> sums{};
        for (uint32_t j = 0; j < length; ++j) {
            const uint32_t column = (row + rows + (j * step) - (length / 2U * step)) % rows;
            const uint32_t weight = 1U + (((row * 17U) + (j * 13U)) % 7U);
            logical_columns.push_back(column);
            csr[rows + (2U * logical_columns.size())] = std::bit_cast<uint32_t>(static_cast<float>(weight) / 8.0F);
            for (uint32_t feature = 0; feature < kColumns; ++feature) {
                sums[feature] += weight * rhs[(column * kColumns) + feature];
            }
        }
        csr[row + 1U] = static_cast<uint32_t>(logical_columns.size());
        for (const uint32_t sum : sums) {
            test_case.expected.push_back(std::bit_cast<uint32_t>(static_cast<float>(sum) / 8192.0F));
        }
    }
    return logical_columns;
}

void repack_matrix(const Case& source, const Words& scattered, uint32_t rows, uint32_t block_rows, Words& csr,
                   Words& dense, Words& remap) {
    const Words placement = row_placement(rows, block_rows);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t from = scattered[row];
        const uint32_t to = placement[row];
        remap[from] = to;
        const auto src = static_cast<Words::size_type>(from) * kColumns;
        const auto dst = static_cast<Words::size_type>(to) * kColumns;
        std::copy_n(source.input_b.data() + src, kColumns, dense.data() + dst);
    }
    // Keep offsets and weights unchanged. Remap the physical column in
    // every (column, weight) pair using only the actual scattered input.
    std::copy_n(source.input_a.begin(), rows + 1U, csr.begin());
    for (uint32_t entry = 0; entry < source.input_a[rows]; ++entry) {
        const uint32_t pos = rows + 1U + (2U * entry);
        csr[pos] = remap[source.input_a[pos]];
        csr[pos + 1U] = source.input_a[pos + 1U];
    }
}

bool measure_matrix(uint32_t rows, WorkloadConfig config, const Measure& measure) {
    const uint32_t nnz = rows * kAverageNnz;
    const uint32_t elements = rows * kColumns;
    Case test_case{};
    test_case.baseline = "scattered_rows";
    test_case.problem_size = elements;
    test_case.flops = 2ULL * nnz * kColumns;
    // Per output, two CSR bounds and one store. Per multiply-add, two CSR words and one RHS word.
    test_case.estimated_bytes = sizeof(uint32_t) * ((3ULL * elements) + (3ULL * nnz * kColumns));
    test_case.passes.push_back({.shader = "53_csr_spmm.comp",
                                .groups = {elements / kLocalSize, 1, 1},
                                .local_size = {kLocalSize, 1, 1},
                                .constants = {rows, kColumns}});

    // NOLINTNEXTLINE(bugprone-random-generator-seed) Each layout must replay the same logical RHS.
    std::mt19937 generator(5302);
    Words rhs(elements);
    for (auto& value : rhs) {
        value = 1U + (generator() % 4096U);
    }
    test_case.expected.reserve(elements);
    const Words logical_columns = build_csr_and_reference(rows, rhs, test_case);
    test_case.input_b.resize(elements);
    const auto pack_initial = [&](const Words& placement) {
        for (uint32_t entry = 0; entry < nnz; ++entry) {
            test_case.input_a[rows + 1U + (2U * entry)] = placement[logical_columns[entry]];
        }
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t feature = 0; feature < kColumns; ++feature) {
                const float value = static_cast<float>(rhs[(row * kColumns) + feature]) / 1024.0F;
                test_case.input_b[(placement[row] * kColumns) + feature] = std::bit_cast<uint32_t>(value);
            }
        }
    };

    Words scattered;
    Words remap;
    Words csr;
    Words dense;
    if (config.profile) {
        scattered = row_placement(rows, 1U);
        pack_initial(scattered);
        remap.resize(rows);
        csr.resize(test_case.input_a.size());
        dense.resize(elements);
    }
    struct Layout {
        const char* name;
        uint32_t block_rows;
    };
    const std::array layouts{Layout{.name = "scattered_rows", .block_rows = 1},
                             Layout{.name = "blocked_rows", .block_rows = 16},
                             Layout{.name = "local_rows", .block_rows = rows}};
    for (const auto& layout : config.order(layouts)) {
        test_case.layout_prepare_ns = 0;
        const bool convert = config.profile && layout.block_rows != 1U;
        if (!config.profile) {
            pack_initial(row_placement(rows, layout.block_rows));
        } else if (convert) {
            // Include target permutation construction (including its temporary
            // allocations), CSR remapping and dense row copies into preallocated storage.
            const auto start = std::chrono::steady_clock::now();
            repack_matrix(test_case, scattered, rows, layout.block_rows, csr, dense, remap);
            test_case.layout_prepare_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            test_case.input_a.swap(csr);
            test_case.input_b.swap(dense);
        }
        test_case.variant = layout.name;
        test_case.notes = "rows=" + std::to_string(rows) + ";inner=" + std::to_string(rows) +
                          ";columns=" + std::to_string(kColumns) + ";nnz=" + std::to_string(nnz) +
                          ";rhs_block_rows=" + std::to_string(layout.block_rows) +
                          ";shuffle_seed=" + std::to_string(kShuffleSeed) +
                          (config.profile ? ";layout_build=from_scattered" : ";layout_build=excluded");
        if (!measure(test_case)) {
            return false;
        }
        if (convert) {
            test_case.input_a.swap(csr);
            test_case.input_b.swap(dense);
        }
    }
    return true;
}

} // namespace

bool sparse_matrix_multiplication(WorkloadConfig config, const Measure& measure) {
    if (config.scratch_bytes < required_bytes(kMinRows)) {
        std::cerr << "Sparse matrix multiplication needs at least " << required_bytes(kMinRows) << " scratch bytes.\n";
        return false;
    }
    uint32_t rows = kMinRows;
    while (rows < kMaxRows && required_bytes(2U * rows) <= config.scratch_bytes) {
        rows *= 2U;
    }
    for (const uint32_t smaller : {4096U, 32768U, 131072U}) {
        if (!config.profile && smaller < rows && !measure_matrix(smaller, config, measure)) {
            return false;
        }
    }
    return measure_matrix(rows, config, measure);
}

} // namespace Algorithm
