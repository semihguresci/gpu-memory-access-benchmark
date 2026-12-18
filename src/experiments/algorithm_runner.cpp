#include "experiments/algorithm_runner.hpp"

#include "utils/buffer_utils.hpp"
#include "utils/experiment_metrics.hpp"
#include "utils/iteration_profile.hpp"
#include "utils/vulkan_compute_utils.hpp"
#include "vulkan_context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <ranges>
#include <sstream>
#include <utility>

namespace Algorithm {
namespace {

namespace Compute = VulkanComputeUtils;
constexpr uint32_t kWorkspace = 2;
constexpr uint32_t kOutput = 3;
constexpr uint32_t kBindingCount = 4;
constexpr uint32_t kPushBytes = sizeof(Dispatch::constants);
using BufferSizes = std::array<VkDeviceSize, kBindingCount>;

BufferSizes storage_sizes(const Case& workload) {
    // Bind a single unused word for optional inputs and workspaces.
    return {std::max<VkDeviceSize>(1, workload.input_a.size()) * sizeof(uint32_t),
            std::max<VkDeviceSize>(1, workload.input_b.size()) * sizeof(uint32_t),
            std::max<VkDeviceSize>(1, workload.workspace_words) * sizeof(uint32_t),
            workload.expected.size() * sizeof(uint32_t)};
}

bool validate_passes(const Case& workload, const VkPhysicalDeviceLimits& limits, std::string& error) {
    if (workload.passes.empty() || workload.problem_size == 0 || workload.expected.empty() ||
        workload.estimated_bytes == 0 || workload.baseline.empty()) {
        error = "Incomplete algorithm case";
        return false;
    }
    if (!Compute::validate_storage_buffer_descriptor_requirements(limits, kBindingCount, error)) {
        return false;
    }
    for (const auto& pass : workload.passes) {
        if (!Compute::validate_compute_requirements(limits, pass.local_size, pass.shared_bytes, error)) {
            return false;
        }
        for (std::size_t axis = 0; axis < pass.groups.size(); ++axis) {
            if (pass.groups[axis] == 0 || pass.groups[axis] > limits.maxComputeWorkGroupCount[axis]) {
                error = pass.shader + " requires " + std::to_string(pass.groups[axis]) + " groups on axis " +
                        std::to_string(axis) + ", supported range is 1.." +
                        std::to_string(limits.maxComputeWorkGroupCount[axis]);
                return false;
            }
        }
    }
    return true;
}

// One case owns its buffers and pipelines through all warmups and timed iterations.
// Every submission goes through the context's synchronous submit and fence path.
struct Resources {
    explicit Resources(VkDevice logical_device) : device(logical_device) {}
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    Resources(Resources&&) = delete;
    Resources& operator=(Resources&&) = delete;

    ~Resources() {
        for (auto& pipeline : std::views::reverse(pipelines)) {
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
        }
        vkDestroyPipelineLayout(device, layout, nullptr);
        layout = VK_NULL_HANDLE;
        vkDestroyDescriptorPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        descriptors = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        set_layout = VK_NULL_HANDLE;
        if (mapped != nullptr) {
            vkUnmapMemory(device, staging.memory);
            mapped = nullptr;
        }
        destroy_buffer_resource(device, staging);
        for (auto& buffer : std::views::reverse(storage)) {
            destroy_buffer_resource(device, buffer);
        }
    }

    VkDevice device;
    std::array<BufferResource, kBindingCount> storage{};
    BufferResource staging{};
    void* mapped = nullptr;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<VkPipeline> pipelines;
};

bool prepare_resources(VulkanContext& context, Resources& resources, const Case& workload, const BufferSizes& sizes,
                       VkDeviceSize staging_bytes) {
    auto* const device = resources.device;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<Compute::DescriptorBufferBindingUpdate> updates;
    for (uint32_t index = 0; index < kBindingCount; ++index) {
        auto& buffer = resources.storage[index];
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (index == kOutput) {
            usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        }
        if (!create_buffer_resource(context.physical_device(), device, sizes[index], usage,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buffer)) {
            std::cerr << "Could not allocate binding " << index << " (" << sizes[index] << " bytes).\n";
            return false;
        }
        bindings.push_back({.binding = index,
                            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            .descriptorCount = 1,
                            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                            .pImmutableSamplers = nullptr});
        updates.push_back({.binding = index,
                           .descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           .buffer_info = {.buffer = buffer.buffer, .offset = 0, .range = buffer.size}});
    }

    if (!create_buffer_resource(context.physical_device(), device, staging_bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                resources.staging) ||
        !map_buffer_memory(context, resources.staging, "algorithm staging", resources.mapped)) {
        std::cerr << "Could not allocate or map " << staging_bytes << " staging bytes.\n";
        return false;
    }
    if (!Compute::create_descriptor_set_layout(device, bindings, resources.set_layout) ||
        !Compute::create_descriptor_pool(
            device, {{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = kBindingCount}}, 1,
            resources.pool) ||
        !Compute::allocate_descriptor_set(device, resources.pool, resources.set_layout, resources.descriptors) ||
        !Compute::create_pipeline_layout(device, {resources.set_layout},
                                         {{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = kPushBytes}},
                                         resources.layout)) {
        std::cerr << "Could not prepare algorithm descriptor set or pipeline layout.\n";
        return false;
    }
    Compute::update_descriptor_set_buffers(device, resources.descriptors, updates);
    resources.pipelines.resize(workload.passes.size(), VK_NULL_HANDLE);
    for (std::size_t i = 0; i < workload.passes.size(); ++i) {
        const auto& shader = workload.passes[i].shader;
        const auto path = Compute::resolve_shader_path("", shader + ".spv");
        VkShaderModule module = VK_NULL_HANDLE;
        if (path.empty() || !Compute::load_shader_module_from_file(device, path, module)) {
            std::cerr << "Could not load " << shader << ".\n";
            return false;
        }
        const bool ok =
            Compute::create_compute_pipeline(device, module, resources.layout, "main", resources.pipelines[i]);
        vkDestroyShaderModule(device, module, nullptr);
        module = VK_NULL_HANDLE;
        if (!ok) {
            std::cerr << "Could not create pipeline for " << shader << ".\n";
            return false;
        }
    }
    return true;
}

double upload(VulkanContext& context, const Resources& resources, uint32_t binding, const Words& data) {
    if (data.empty()) {
        return 0.0;
    }
    const auto& target = resources.storage[binding];
    std::memcpy(resources.mapped, data.data(), data.size() * sizeof(uint32_t));
    return context.measure_gpu_time_ms([&](VkCommandBuffer commands) {
        const VkBufferCopy copy{.srcOffset = 0, .dstOffset = 0, .size = target.size};
        vkCmdCopyBuffer(commands, resources.staging.buffer, target.buffer, 1, &copy);
        Compute::record_transfer_write_to_compute_read_write_barrier(commands, target.buffer, target.size);
    });
}

double upload_inputs(VulkanContext& context, const Resources& resources, const Case& workload) {
    const double first = upload(context, resources, 0, workload.input_a);
    if (!std::isfinite(first)) {
        return first;
    }
    return first + upload(context, resources, 1, workload.input_b);
}

double prepare_output(VulkanContext& context, const Resources& resources, const Case& workload) {
    // No unwritten word can match. The staging copy is also the readback destination,
    // so even omitting the return transfer cannot leave a previous correct sample.
    std::ranges::transform(workload.expected, static_cast<uint32_t*>(resources.mapped), [](uint32_t word) {
        return ~word;
    });
    return context.measure_gpu_time_ms([&](VkCommandBuffer commands) {
        const auto& output = resources.storage[kOutput];
        const VkBufferCopy copy{.srcOffset = 0, .dstOffset = 0, .size = output.size};
        vkCmdCopyBuffer(commands, resources.staging.buffer, output.buffer, 1, &copy);
        Compute::record_transfer_write_to_compute_read_write_barrier(commands, output.buffer, output.size);
        if (workload.workspace_words != 0) {
            const auto& workspace = resources.storage[kWorkspace];
            vkCmdFillBuffer(commands, workspace.buffer, 0, workspace.size, 0x7FC00000U);
            Compute::record_transfer_write_to_compute_read_write_barrier(commands, workspace.buffer, workspace.size);
        }
    });
}

double dispatch(VulkanContext& context, const Resources& resources, const Case& workload) {
    return context.measure_gpu_time_ms([&](VkCommandBuffer commands) {
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, resources.layout, 0, 1,
                                &resources.descriptors, 0, nullptr);
        for (std::size_t i = 0; i < workload.passes.size(); ++i) {
            if (i != 0) {
                const VkMemoryBarrier dependency{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                                 .pNext = nullptr,
                                                 .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                                 .dstAccessMask =
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr);
            }
            const auto& pass = workload.passes[i];
            vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipelines[i]);
            vkCmdPushConstants(commands, resources.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes,
                               pass.constants.data());
            vkCmdDispatch(commands, pass.groups[0], pass.groups[1], pass.groups[2]);
        }
    });
}

double readback(VulkanContext& context, const Resources& resources) {
    return context.measure_gpu_time_ms([&](VkCommandBuffer commands) {
        const auto& output = resources.storage[kOutput];
        Compute::record_compute_write_to_transfer_read_barrier(commands, output.buffer, output.size);
        const VkBufferCopy copy{.srcOffset = 0, .dstOffset = 0, .size = output.size};
        vkCmdCopyBuffer(commands, output.buffer, resources.staging.buffer, 1, &copy);
        Compute::record_transfer_write_to_host_read_barrier(commands, resources.staging.buffer, output.size);
    });
}

std::string case_notes(const Case& workload, const Config& config, VkDeviceSize live_bytes,
                       const Resources& resources) {
    VkDeviceSize allocated = resources.staging.allocation_size;
    for (const auto& buffer : resources.storage) {
        allocated += buffer.allocation_size;
    }
    std::ostringstream stream;
    stream << "baseline=" << workload.baseline << ";scratch_size_bytes=" << config.scratch_size_bytes
           << ";live_payload_bytes=" << live_bytes << ";allocated_bytes=" << allocated
           << ";workspace_bytes=" << workload.workspace_words * sizeof(uint32_t)
           << ";output_words=" << workload.expected.size()
           << ";estimated_global_total_bytes=" << workload.estimated_bytes << ";useful_flops=" << workload.flops
           << ";gbps_basis=estimated_source_level_storage_buffer_bytes"
           << ";throughput_basis=logical_items_per_complete_operation;gpu_time_scope=dispatches_and_dependencies"
           << ";oracle=reference_complement_then_full_bitwise_check";
    for (std::size_t i = 0; i < workload.passes.size(); ++i) {
        const auto& pass = workload.passes[i];
        stream << ";pass" << i << "_local=" << pass.local_size[0] << "x" << pass.local_size[1] << "x"
               << pass.local_size[2] << ";pass" << i << "_groups=" << pass.groups[0] << "x" << pass.groups[1] << "x"
               << pass.groups[2] << ";pass" << i << "_shared_bytes=" << pass.shared_bytes;
    }
    stream << ";" << workload.notes;
    return stream.str();
}

bool measure_case(VulkanContext& context, const BenchmarkRunner& runner, const Config& config, const Case& workload,
                  ExperimentRunOutput& output) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &properties);
    if (!validate_passes(workload, properties.limits, output.error_message)) {
        return false;
    }
    const BufferSizes sizes = storage_sizes(workload);
    const VkDeviceSize staging_bytes = std::max({sizes[0], sizes[1], sizes[kOutput]});
    const VkDeviceSize live_bytes = std::accumulate(sizes.begin(), sizes.end(), staging_bytes);
    if (live_bytes > config.scratch_size_bytes) {
        output.error_message = "Case requires " + std::to_string(live_bytes) + " bytes including staging";
        return false;
    }
    const std::string name = config.id + "/" + workload.variant + "/" + std::to_string(workload.problem_size);
    if (config.verbose_progress) {
        std::cout << "[" << name << "] " << workload.passes.size() << " dispatches per sample\n";
    }
    Resources resources(context.device());
    const bool profiling = runner.profile_run() > 0;
    if (!prepare_resources(context, resources, workload, sizes, staging_bytes) ||
        (!profiling && !std::isfinite(upload_inputs(context, resources, workload)))) {
        output.error_message = name + " setup or upload failed";
        return false;
    }
    const std::string notes = case_notes(workload, config, live_bytes, resources);
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runner.timed_iterations()));
    for (int iteration = -runner.warmup_iterations(); iteration < runner.timed_iterations(); ++iteration) {
        IterationProfile profile(runner.profile_run());
        double upload_ms = 0.0;
        if (profiling) {
            upload_ms = upload_inputs(context, resources, workload);
            if (!std::isfinite(upload_ms)) {
                output.error_message = name + " input upload failed";
                return false;
            }
            profile.mark_upload();
        }
        const auto start = std::chrono::steady_clock::now();
        const double prepare_ms = prepare_output(context, resources, workload);
        if (!std::isfinite(prepare_ms)) {
            output.error_message = name + " output preparation failed";
            return false;
        }
        profile.mark_prepare();
        const double gpu_ms = dispatch(context, resources, workload);
        profile.mark_dispatch();
        if (!std::isfinite(gpu_ms) || gpu_ms <= 0.0) {
            output.error_message = name + " dispatch timing failed";
            return false;
        }
        const double readback_ms = readback(context, resources);
        if (!std::isfinite(readback_ms)) {
            output.error_message = name + " dispatch timing or readback failed";
            return false;
        }
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        profile.mark_readback();
        const auto* actual = static_cast<const uint32_t*>(resources.mapped);
        const auto mismatch = std::mismatch(workload.expected.begin(), workload.expected.end(), actual);
        if (mismatch.first != workload.expected.end()) {
            const auto index = mismatch.first - workload.expected.begin();
            output.error_message = name + " iteration " + std::to_string(iteration) + " mismatched word " +
                                   std::to_string(index) + " (expected " + std::to_string(*mismatch.first) +
                                   ", observed " + std::to_string(*mismatch.second) + ")";
            return false;
        }
        profile.mark_validation();
        if (iteration < 0) {
            continue;
        }
        std::string row_notes = notes;
        if (profiling) {
            profile.append_notes(row_notes);
            row_notes += ";layout_once_ns=" + std::to_string(workload.layout_prepare_ns) +
                         ";upload_gpu_ns=" + std::to_string(std::llround(upload_ms * 1e6)) +
                         ";prepare_gpu_ns=" + std::to_string(std::llround(prepare_ms * 1e6)) +
                         ";readback_gpu_ns=" + std::to_string(std::llround(readback_ms * 1e6)) + ";upload_bytes=" +
                         std::to_string((workload.input_a.size() + workload.input_b.size()) * sizeof(uint32_t)) +
                         ";readback_bytes=" + std::to_string(sizes[kOutput]);
        }
        samples.push_back(gpu_ms);
        output.rows.push_back(
            {.experiment_id = config.id,
             .variant = workload.variant,
             .problem_size = workload.problem_size,
             .dispatch_count = static_cast<uint32_t>(workload.passes.size()),
             .iteration = iteration,
             .gpu_ms = gpu_ms,
             .end_to_end_ms = elapsed.count(),
             .throughput = ExperimentMetrics::compute_throughput_elements_per_second(workload.problem_size, 1, gpu_ms),
             .gbps = ExperimentMetrics::compute_effective_gbps_from_bytes(workload.estimated_bytes, gpu_ms),
             .correctness_pass = true,
             .notes = std::move(row_notes)});
    }
    output.summary_results.push_back(BenchmarkRunner::summarize_samples(name, samples));
    return true;
}

} // namespace

bool run(VulkanContext& context, const BenchmarkRunner& runner, const Config& config, Experiment experiment,
         ExperimentRunOutput& output) {
    if (!context.gpu_timestamps_supported() || runner.timed_iterations() <= 0 || runner.warmup_iterations() < 0) {
        output.error_message = "Algorithm experiments require GPU timestamps and a valid iteration count";
        output.success = false;
        return false;
    }
    output.success = experiment({.scratch_bytes = config.scratch_size_bytes,
                                 .profile = runner.profile_run() > 0,
                                 .reversed = runner.profile_reversed()},
                                [&](const Case& workload) {
                                    return measure_case(context, runner, config, workload, output);
                                }) &&
                     !output.rows.empty();
    if (!output.success && output.error_message.empty()) {
        output.error_message = "Algorithm workload generation failed";
    }
    return output.success;
}

} // namespace Algorithm
