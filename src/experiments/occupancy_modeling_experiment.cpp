#include "experiments/occupancy_modeling_experiment.hpp"

#include "utils/buffer_utils.hpp"
#include "utils/experiment_metrics.hpp"
#include "utils/vulkan_compute_utils.hpp"
#include "vulkan_context.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace {

using ExperimentMetrics::compute_effective_gbps_from_bytes;
using ExperimentMetrics::compute_throughput_elements_per_second;

constexpr const char* kExperimentId = "35_occupancy_modeling";
constexpr uint32_t kWorkgroupSize = 256U;
constexpr uint32_t kDispatchCount = 1U;
constexpr uint32_t kLiveBufferCount = 4U;

constexpr std::array<uint32_t, 6> kCandidateProblemSizes = {
    655360U, 2621440U, 10485760U, 41943040U, 167772160U, 335544320U,
};

enum class VariantKind : uint32_t {
    LowSmem,    // 1 KB shared memory — minimal occupancy pressure
    MediumSmem, // 8 KB shared memory — moderate occupancy pressure
    HighSmem,   // 32 KB shared memory — maximum occupancy pressure
};

struct VariantDescriptor {
    VariantKind kind;
    const char* variant_name;
    const char* shader_filename;
    uint32_t smem_bytes; // shared memory bytes per workgroup (informational)
};

constexpr std::array<VariantDescriptor, 3> kVariantDescriptors = {{
    {VariantKind::LowSmem, "low_smem", "35_occupancy_low_smem.comp.spv", 1024U},
    {VariantKind::MediumSmem, "medium_smem", "35_occupancy_medium_smem.comp.spv", 8192U},
    {VariantKind::HighSmem, "high_smem", "35_occupancy_high_smem.comp.spv", 32768U},
}};

struct PushConstants {
    uint32_t element_count = 0U;
};

static_assert(sizeof(PushConstants) == sizeof(uint32_t));

struct BufferResources {
    BufferResource input_buffer{};
    BufferResource output_buffer{};
    BufferResource device_input{};
    BufferResource device_output{};
    void* input_mapped_ptr = nullptr;
    void* output_mapped_ptr = nullptr;
};

struct PipelineResources {
    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

void append_note(std::string& notes, const std::string& note) {
    if (!notes.empty()) {
        notes += ";";
    }
    notes += note;
}

uint32_t input_pattern_value(uint32_t index) {
    return ((index * 17U) + 23U) % 251U;
}

VkDeviceSize compute_buffer_span_bytes(uint32_t element_count) {
    return static_cast<VkDeviceSize>(element_count) * sizeof(uint32_t);
}

bool create_buffer_resources(VulkanContext& context, uint32_t max_problem_size, BufferResources& out_resources) {
    const VkDeviceSize span = compute_buffer_span_bytes(max_problem_size);

    constexpr VkMemoryPropertyFlags kHostMemory =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkBufferUsageFlags kUpload = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    constexpr VkBufferUsageFlags kDownload = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr VkBufferUsageFlags kBidirectional = kUpload | kDownload;
    const VkPhysicalDevice physical_device = context.physical_device();
    const VkDevice device = context.device();
    // The host output supplies the complement on upload and receives the result on readback.
    if (!create_buffer_resource(physical_device, device, span, kUpload, kHostMemory, out_resources.input_buffer) ||
        !create_buffer_resource(physical_device, device, span, kBidirectional, kHostMemory,
                                out_resources.output_buffer) ||
        !create_buffer_resource(physical_device, device, span, kDownload, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                out_resources.device_input) ||
        !create_buffer_resource(physical_device, device, span, kBidirectional, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                out_resources.device_output)) {
        std::cerr << "[" << kExperimentId << "] Failed to allocate direct and staged buffers.\n";
        return false;
    }
    return map_buffer_memory(context, out_resources.input_buffer, "occupancy modeling input buffer",
                             out_resources.input_mapped_ptr) &&
           map_buffer_memory(context, out_resources.output_buffer, "occupancy modeling output buffer",
                             out_resources.output_mapped_ptr);
}

void destroy_buffer_resources(VulkanContext& context, BufferResources& resources) {
    if (resources.output_mapped_ptr != nullptr && resources.output_buffer.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(context.device(), resources.output_buffer.memory);
        resources.output_mapped_ptr = nullptr;
    }
    if (resources.input_mapped_ptr != nullptr && resources.input_buffer.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(context.device(), resources.input_buffer.memory);
        resources.input_mapped_ptr = nullptr;
    }
    destroy_buffer_resource(context.device(), resources.device_output);
    destroy_buffer_resource(context.device(), resources.device_input);
    destroy_buffer_resource(context.device(), resources.output_buffer);
    destroy_buffer_resource(context.device(), resources.input_buffer);
}

void update_descriptor_set(VulkanContext& context, const BufferResource& input, const BufferResource& output,
                           VkDescriptorSet descriptor_set) {
    const VkDescriptorBufferInfo input_info{.buffer = input.buffer, .offset = 0U, .range = input.size};
    const VkDescriptorBufferInfo output_info{.buffer = output.buffer, .offset = 0U, .range = output.size};
    // Shader binding contract:
    //   0 -> canonical input stream shared by every occupancy variant
    //   1 -> one transformed uint per logical element
    VulkanComputeUtils::update_descriptor_set_buffers(
        context.device(), descriptor_set,
        {{0U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, input_info}, {1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, output_info}});
}

bool create_pipeline_resources(VulkanContext& context, const std::string& shader_path,
                               PipelineResources& out_resources) {
    if (!VulkanComputeUtils::load_shader_module_from_file(context.device(), shader_path, out_resources.shader_module)) {
        std::cerr << "[" << kExperimentId << "] Failed to load shader: " << shader_path << "\n";
        return false;
    }

    const std::vector<VkDescriptorSetLayoutBinding> bindings = {
        {0U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    if (!VulkanComputeUtils::create_descriptor_set_layout(context.device(), bindings,
                                                          out_resources.descriptor_set_layout)) {
        std::cerr << "[" << kExperimentId << "] Failed to create descriptor set layout.\n";
        return false;
    }

    const std::vector<VkDescriptorPoolSize> pool_sizes = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2U}};
    if (!VulkanComputeUtils::create_descriptor_pool(context.device(), pool_sizes, 1U, out_resources.descriptor_pool)) {
        std::cerr << "[" << kExperimentId << "] Failed to create descriptor pool.\n";
        return false;
    }

    if (!VulkanComputeUtils::allocate_descriptor_set(context.device(), out_resources.descriptor_pool,
                                                     out_resources.descriptor_set_layout,
                                                     out_resources.descriptor_set)) {
        std::cerr << "[" << kExperimentId << "] Failed to allocate descriptor set.\n";
        return false;
    }

    const std::vector<VkPushConstantRange> pc_ranges = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0U, static_cast<uint32_t>(sizeof(PushConstants))}};
    if (!VulkanComputeUtils::create_pipeline_layout(context.device(), {out_resources.descriptor_set_layout}, pc_ranges,
                                                    out_resources.pipeline_layout)) {
        std::cerr << "[" << kExperimentId << "] Failed to create pipeline layout.\n";
        return false;
    }

    if (!VulkanComputeUtils::create_compute_pipeline(context.device(), out_resources.shader_module,
                                                     out_resources.pipeline_layout, "main", out_resources.pipeline)) {
        std::cerr << "[" << kExperimentId << "] Failed to create compute pipeline.\n";
        return false;
    }

    return true;
}

void destroy_pipeline_resources(VulkanContext& context, PipelineResources& resources) {
    if (resources.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device(), resources.pipeline, nullptr);
        resources.pipeline = VK_NULL_HANDLE;
    }
    if (resources.pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device(), resources.pipeline_layout, nullptr);
        resources.pipeline_layout = VK_NULL_HANDLE;
    }
    if (resources.descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device(), resources.descriptor_pool, nullptr);
        resources.descriptor_pool = VK_NULL_HANDLE;
    }
    if (resources.descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device(), resources.descriptor_set_layout, nullptr);
        resources.descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (resources.shader_module != VK_NULL_HANDLE) {
        vkDestroyShaderModule(context.device(), resources.shader_module, nullptr);
        resources.shader_module = VK_NULL_HANDLE;
    }
    resources.descriptor_set = VK_NULL_HANDLE;
}

bool prepare_device_buffers(VulkanContext& context, const BufferResources& buffers, VkDeviceSize span) {
    const VkBufferCopy region{.srcOffset = 0U, .dstOffset = 0U, .size = span};
    const double upload_ms = context.measure_gpu_time_ms([&](VkCommandBuffer cmd) {
        vkCmdCopyBuffer(cmd, buffers.input_buffer.buffer, buffers.device_input.buffer, 1U, &region);
        vkCmdCopyBuffer(cmd, buffers.output_buffer.buffer, buffers.device_output.buffer, 1U, &region);
        VulkanComputeUtils::record_transfer_write_to_compute_read_write_barrier(cmd, buffers.device_input.buffer, span);
        VulkanComputeUtils::record_transfer_write_to_compute_read_write_barrier(cmd, buffers.device_output.buffer,
                                                                                span);
    });
    return std::isfinite(upload_ms);
}

bool read_device_output(VulkanContext& context, const BufferResources& buffers, VkDeviceSize span) {
    const VkBufferCopy region{.srcOffset = 0U, .dstOffset = 0U, .size = span};
    const double readback_ms = context.measure_gpu_time_ms([&](VkCommandBuffer cmd) {
        vkCmdCopyBuffer(cmd, buffers.device_output.buffer, buffers.output_buffer.buffer, 1U, &region);
        VulkanComputeUtils::record_transfer_write_to_host_read_barrier(cmd, buffers.output_buffer.buffer, span);
    });
    return std::isfinite(readback_ms);
}

double run_dispatch(VulkanContext& context, const PipelineResources& pipeline_resources, uint32_t element_count,
                    const BufferResource& destination, bool staged) {
    const uint32_t group_count_x = VulkanComputeUtils::compute_group_count_1d(element_count, kWorkgroupSize);
    if (group_count_x == 0U) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // The shader variant itself encodes the shared-memory footprint. Host-side
    // push constants carry only the logical problem size.
    const PushConstants push_constants{element_count};
    return context.measure_gpu_time_ms([&](VkCommandBuffer command_buffer) {
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_resources.pipeline);
        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_resources.pipeline_layout, 0U,
                                1U, &pipeline_resources.descriptor_set, 0U, nullptr);
        vkCmdPushConstants(command_buffer, pipeline_resources.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                           static_cast<uint32_t>(sizeof(push_constants)), &push_constants);
        vkCmdDispatch(command_buffer, group_count_x, 1U, 1U);
        const VkDeviceSize span = compute_buffer_span_bytes(element_count);
        if (staged) {
            VulkanComputeUtils::record_compute_write_to_transfer_read_barrier(command_buffer, destination.buffer, span);
        } else {
            VulkanComputeUtils::record_compute_write_to_host_read_barrier(command_buffer, destination.buffer, span);
        }
    });
}

void append_allocation_notes(std::string& notes, const std::string& label, const BufferResource& buffer) {
    append_note(notes, label + "_memory_type_index=" + std::to_string(buffer.memory_type_index));
    append_note(notes, label + "_heap_index=" + std::to_string(buffer.heap_index));
    append_note(notes, label + "_memory_property_flags=" + std::to_string(buffer.memory_properties));
}

// CPU reference implementation matching the logical kernel shared by all three
// occupancy variants. The shared-memory footprint changes by shader, but the
// useful work stays fixed at one read and one write per element.

uint32_t safe_read(const uint32_t* input, uint32_t index, uint32_t element_count) {
    return (index < element_count) ? input[index] : 0U;
}

uint32_t compute_expected_output_value(const uint32_t* input, uint32_t element_count, uint32_t global_id) {
    const uint32_t local_id = global_id % kWorkgroupSize;
    const uint32_t workgroup_base = global_id - local_id;
    const uint32_t rotated_index = workgroup_base + ((local_id + 1U) % kWorkgroupSize);
    const uint32_t my_value = safe_read(input, global_id, element_count);
    const uint32_t peer_value = safe_read(input, rotated_index, element_count);
    return peer_value ^ (my_value * 1664525U + 1013904223U);
}

std::vector<uint32_t> build_reference_output(const uint32_t* input, uint32_t element_count) {
    std::vector<uint32_t> reference_output(element_count);
    for (uint32_t global_id = 0U; global_id < element_count; ++global_id) {
        reference_output[global_id] = compute_expected_output_value(input, element_count, global_id);
    }
    return reference_output;
}

bool validate_output(const uint32_t* output, const std::vector<uint32_t>& reference_output) {
    if (output == nullptr || reference_output.empty()) {
        return false;
    }
    for (std::size_t index = 0; index < reference_output.size(); ++index) {
        if (output[index] != reference_output[index]) {
            return false;
        }
    }
    return true;
}

void poison_output(uint32_t* output_values, const std::vector<uint32_t>& reference_output) {
    for (std::size_t index = 0U; index < reference_output.size(); ++index) {
        output_values[index] = ~reference_output[index];
    }
}

bool run_case(VulkanContext& context, const BenchmarkRunner& runner, const BufferResources& buffers,
              const PipelineResources& pipeline_resources, const VariantDescriptor& descriptor, uint32_t element_count,
              bool staged, const OccupancyModelingExperimentConfig& config, OccupancyModelingExperimentOutput& output) {
    const BufferResource& source = staged ? buffers.device_input : buffers.input_buffer;
    const BufferResource& destination = staged ? buffers.device_output : buffers.output_buffer;
    const std::string variant = std::string(descriptor.variant_name) + (staged ? "_staged" : "");
    // Previous submissions have completed before this case repoints the descriptor set.
    update_descriptor_set(context, source, destination, pipeline_resources.descriptor_set);
    auto* input_values = static_cast<uint32_t*>(buffers.input_mapped_ptr);
    auto* output_values = static_cast<uint32_t*>(buffers.output_mapped_ptr);
    if (input_values == nullptr) {
        std::cerr << "[" << kExperimentId << "] Null input pointer for variant=" << descriptor.variant_name << "\n";
        return false;
    }
    if (output_values == nullptr) {
        std::cerr << "[" << kExperimentId << "] Null output pointer for variant=" << descriptor.variant_name << "\n";
        return false;
    }
    for (uint32_t i = 0U; i < element_count; ++i) {
        input_values[i] = input_pattern_value(i);
    }
    const std::vector<uint32_t> reference_output = build_reference_output(input_values, element_count);

    const uint64_t payload_bytes = static_cast<uint64_t>(element_count) * sizeof(uint32_t) * 2ULL; // read + write

    std::vector<double> dispatch_samples;
    dispatch_samples.reserve(static_cast<std::size_t>(std::max(0, runner.timed_iterations())));

    const VkDeviceSize span = compute_buffer_span_bytes(element_count);
    std::string case_notes;
    append_note(case_notes, "variant=" + variant);
    append_note(case_notes, staged ? "placement=device_local_staged" : "placement=host_visible_direct");
    append_note(case_notes, staged ? "gpu_time_scope=kernel_work_and_transfer_visibility_dependency"
                                   : "gpu_time_scope=kernel_work_and_host_visibility_dependency");
    append_note(case_notes, "oracle=reference_complement_before_every_dispatch");
    append_note(case_notes, "output_reset_outside_gpu_timing=true");
    append_note(case_notes, "transfer_copies_in_gpu_timing=false");
    append_note(case_notes, "gbps_basis=kernel_input_and_output_payload");
    append_note(case_notes, "element_count=" + std::to_string(element_count));
    append_note(case_notes, "local_size_x=" + std::to_string(kWorkgroupSize));
    append_note(case_notes, "group_count_x=" + std::to_string(VulkanComputeUtils::compute_group_count_1d(
                                                   element_count, kWorkgroupSize)));
    append_note(case_notes, "smem_bytes_per_workgroup=" + std::to_string(descriptor.smem_bytes));
    append_note(case_notes, "live_buffer_count=" + std::to_string(kLiveBufferCount));
    append_note(case_notes, "live_payload_bytes=" + std::to_string(source.size * kLiveBufferCount));
    if (config.scratch_size_bytes != 0U) {
        append_note(case_notes, "scratch_size_bytes=" + std::to_string(config.scratch_size_bytes));
    }
    append_allocation_notes(case_notes, "input", source);
    append_allocation_notes(case_notes, "output", destination);
    if (staged) {
        append_allocation_notes(case_notes, "staging_input", buffers.input_buffer);
        append_allocation_notes(case_notes, "staging_output", buffers.output_buffer);
    }

    for (int iteration = -std::max(0, runner.warmup_iterations()); iteration < runner.timed_iterations(); ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        poison_output(output_values, reference_output);
        if (staged && !prepare_device_buffers(context, buffers, span)) {
            std::cerr << "[" << kExperimentId << "] Upload failed for " << variant << ".\n";
            return false;
        }
        const double dispatch_ms = run_dispatch(context, pipeline_resources, element_count, destination, staged);
        if (!std::isfinite(dispatch_ms)) {
            std::cerr << "[" << kExperimentId << "] Dispatch failed for " << variant << ".\n";
            return false;
        }
        if (staged && !read_device_output(context, buffers, span)) {
            std::cerr << "[" << kExperimentId << "] Readback failed for " << variant << ".\n";
            return false;
        }
        const std::chrono::duration<double, std::milli> e2e_ms = std::chrono::steady_clock::now() - start;

        const bool correctness_pass = validate_output(output_values, reference_output);
        if (!correctness_pass) {
            output.all_points_correct = false;
            std::cerr << "[" << kExperimentId << "] Correctness check failed for variant=" << variant
                      << " n=" << element_count << " iteration=" << iteration << "\n";
        }
        if (iteration < 0) {
            if (config.verbose_progress) {
                std::cout << "[" << kExperimentId << "] warmup variant=" << variant << " n=" << element_count
                          << " ms=" << dispatch_ms << "\n";
            }
            continue;
        }
        dispatch_samples.push_back(dispatch_ms);
        std::string notes = case_notes;
        if (!correctness_pass) {
            append_note(notes, "correctness_mismatch");
        }
        output.rows.push_back(BenchmarkMeasurementRow{
            .experiment_id = kExperimentId,
            .variant = variant,
            .problem_size = element_count,
            .dispatch_count = kDispatchCount,
            .iteration = iteration,
            .gpu_ms = dispatch_ms,
            .end_to_end_ms = e2e_ms.count(),
            .throughput = compute_throughput_elements_per_second(element_count, kDispatchCount, dispatch_ms),
            .gbps = compute_effective_gbps_from_bytes(payload_bytes, dispatch_ms),
            .correctness_pass = correctness_pass,
            .notes = std::move(notes),
        });
    }

    output.summary_results.push_back(BenchmarkRunner::summarize_samples(
        std::string(kExperimentId) + "_" + variant + "_elements_" + std::to_string(element_count), dispatch_samples));
    return true;
}

std::vector<uint32_t> build_problem_sizes(std::size_t max_buffer_bytes, uint32_t max_dispatch_groups_x) {
    const uint64_t max_elements_from_budget = static_cast<uint64_t>(max_buffer_bytes) / sizeof(uint32_t);
    const uint64_t max_elements_from_dispatch =
        static_cast<uint64_t>(max_dispatch_groups_x) * static_cast<uint64_t>(kWorkgroupSize);
    const uint64_t max_elements =
        std::min(max_elements_from_budget, std::min(max_elements_from_dispatch, static_cast<uint64_t>(UINT32_MAX)));

    std::vector<uint32_t> sizes;
    for (const uint32_t candidate : kCandidateProblemSizes) {
        if (candidate <= max_elements) {
            sizes.push_back(candidate);
        }
    }
    if (sizes.empty() && max_elements >= kWorkgroupSize) {
        const uint64_t rounded = max_elements - (max_elements % kWorkgroupSize);
        if (rounded >= kWorkgroupSize) {
            sizes.push_back(static_cast<uint32_t>(rounded));
        }
    }
    return sizes;
}

} // namespace

OccupancyModelingExperimentOutput run_occupancy_modeling_experiment(VulkanContext& context,
                                                                    const BenchmarkRunner& runner,
                                                                    const OccupancyModelingExperimentConfig& config) {
    OccupancyModelingExperimentOutput output{};

    if (!context.gpu_timestamps_supported()) {
        std::cerr << "[" << kExperimentId << "] GPU timestamp support required.\n";
        output.all_points_correct = false;
        return output;
    }

    std::array<std::string, kVariantDescriptors.size()> shader_paths;
    const std::array<std::string, kVariantDescriptors.size()> user_paths = {
        config.low_smem_shader_path,
        config.medium_smem_shader_path,
        config.high_smem_shader_path,
    };
    for (std::size_t index = 0; index < kVariantDescriptors.size(); ++index) {
        shader_paths[index] =
            VulkanComputeUtils::resolve_shader_path(user_paths[index], kVariantDescriptors[index].shader_filename);
        if (shader_paths[index].empty()) {
            std::cerr << "[" << kExperimentId << "] Could not locate SPIR-V shader for variant "
                      << kVariantDescriptors[index].variant_name << "\n";
            output.all_points_correct = false;
            return output;
        }
    }

    VkPhysicalDeviceProperties device_props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &device_props);

    std::size_t per_buffer_budget = config.max_buffer_bytes;
    if (config.scratch_size_bytes != 0U) {
        const std::size_t share = config.scratch_size_bytes / kLiveBufferCount;
        per_buffer_budget = config.max_buffer_bytes == 0U ? share : std::min(config.max_buffer_bytes, share);
    }
    const std::vector<uint32_t> problem_sizes =
        build_problem_sizes(per_buffer_budget, device_props.limits.maxComputeWorkGroupCount[0]);
    if (problem_sizes.empty()) {
        std::cerr << "[" << kExperimentId << "] Scratch budget too small for occupancy modeling experiment.\n";
        output.all_points_correct = false;
        return output;
    }

    const uint32_t max_problem_size = *std::max_element(problem_sizes.begin(), problem_sizes.end());
    BufferResources buffers{};
    if (!create_buffer_resources(context, max_problem_size, buffers)) {
        destroy_buffer_resources(context, buffers);
        output.all_points_correct = false;
        return output;
    }

    std::array<PipelineResources, kVariantDescriptors.size()> pipeline_resources{};
    bool success = true;
    for (std::size_t index = 0; index < kVariantDescriptors.size(); ++index) {
        if (!create_pipeline_resources(context, shader_paths[index], pipeline_resources[index])) {
            success = false;
            break;
        }
    }

    for (const uint32_t problem_size : problem_sizes) {
        for (const bool staged : {false, true}) {
            for (std::size_t index = 0; success && index < kVariantDescriptors.size(); ++index) {
                success = run_case(context, runner, buffers, pipeline_resources[index], kVariantDescriptors[index],
                                   problem_size, staged, config, output);
            }
        }
    }
    output.all_points_correct = output.all_points_correct && success;
    for (auto& pipeline : std::views::reverse(pipeline_resources)) {
        destroy_pipeline_resources(context, pipeline);
    }
    destroy_buffer_resources(context, buffers);
    return output;
}
