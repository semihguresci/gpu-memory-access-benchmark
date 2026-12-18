include_guard(GLOBAL)

option(ENABLE_GPU_INTEGRATION_TESTS "Build GPU-dependent integration tests" OFF)

function(gpu_memory_layout_apply_test_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

function(gpu_memory_layout_add_gtest_target target_name test_labels)
    set(options)
    set(one_value_args)
    set(multi_value_args TEST_SOURCES APP_SOURCES EXTRA_LIBS)
    cmake_parse_arguments(PARSE_ARGV 2 ARG "${options}" "${one_value_args}" "${multi_value_args}")

    add_executable(${target_name}
        ${ARG_TEST_SOURCES}
        ${ARG_APP_SOURCES}
    )

    target_include_directories(${target_name}
        PRIVATE
            include
            tests
    )

    target_link_libraries(${target_name}
        PRIVATE
            GTest::gtest_main
            Vulkan::Vulkan
            CLI11::CLI11
            nlohmann_json::nlohmann_json
            ${ARG_EXTRA_LIBS}
    )

    gpu_memory_layout_apply_test_warnings(${target_name})

    include(GoogleTest)
    gtest_discover_tests(${target_name}
        DISCOVERY_MODE POST_BUILD
        PROPERTIES LABELS ${test_labels}
    )
endfunction()

# Keep deliberately incomplete shaders outside the production shader bundle.
function(gpu_memory_layout_missing_update_shader shader omitted)
    set(source "${SHADER_SOURCE_DIR}/${shader}.comp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    get_filename_component(name "${source}" NAME)
    set(fixture "${missing_update_dir}/${name}")
    file(READ "${source}" original)
    string(REPLACE "${omitted}" "" modified "${original}")
    if(modified STREQUAL original)
        message(FATAL_ERROR "Missing update fixture could not remove '${omitted}' from ${source}")
    endif()
    # Experiment 44 also writes the sentinel inside a conditional expression.
    if(ARGC EQUAL 4)
        string(REPLACE "${ARGV2}" "${ARGV3}" staged "${modified}")
        if(staged STREQUAL modified)
            message(FATAL_ERROR "Missing update fixture could not modify the staged path in ${source}")
        endif()
        set(modified "${staged}")
    endif()
    file(GENERATE OUTPUT "${fixture}" CONTENT "${modified}")
    add_custom_command(
        OUTPUT "${fixture}.spv"
        COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.1 "${fixture}" -o "${fixture}.spv"
        DEPENDS "${fixture}"
        VERBATIM
    )
    target_sources(gpu_memory_layout_integration_tests PRIVATE "${fixture}.spv")
endfunction()

function(configure_gpu_memory_layout_tests)
    if(NOT BUILD_TESTING)
        return()
    endif()

    include(FetchContent)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.17.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    set(unit_test_sources
        tests/unit/algorithm_case_tests.cpp
        tests/unit/app_options_tests.cpp
        tests/unit/benchmark_runner_tests.cpp
        tests/unit/experiment_metrics_tests.cpp
        tests/unit/float_validation_tests.cpp
        tests/unit/json_exporter_tests.cpp
        tests/unit/scratch_buffer_budget_tests.cpp
        tests/unit/scalar_type_width_utils_tests.cpp
        tests/unit/vulkan_compute_utils_tests.cpp
        tests/unit/gpu_timestamp_timer_tests.cpp
    )

    set(unit_app_sources
        src/experiments/vector_workload.cpp
        src/experiments/vector_addition_experiment.cpp
        src/experiments/saxpy_experiment.cpp
        src/experiments/matrix_multiplication_experiment.cpp
        src/experiments/convolution_experiment.cpp
        src/experiments/sparse_matrix_multiplication_experiment.cpp
        src/experiments/particle_simulation_experiment.cpp
        src/experiments/neural_network_inference_experiment.cpp
        src/benchmark_runner.cpp
        src/utils/iteration_profile.cpp
        src/utils/app_options.cpp
        src/utils/json_exporter.cpp
        src/utils/scalar_type_width_utils.cpp
        src/utils/vulkan_compute_utils.cpp
        src/utils/gpu_timestamp_timer.cpp
    )

    gpu_memory_layout_add_gtest_target(
        gpu_memory_layout_unit_tests
        "unit"
        TEST_SOURCES ${unit_test_sources}
        APP_SOURCES ${unit_app_sources}
    )

    add_custom_target(gpu_memory_layout_tests DEPENDS gpu_memory_layout_unit_tests)

    if(ENABLE_GPU_INTEGRATION_TESTS)
        set(integration_test_sources
            tests/integration/experiment_smoke_tests.cpp
            tests/integration/output_freshness_tests.cpp
            tests/integration/vulkan_context_integration_tests.cpp
        )
        set(integration_app_sources
            src/experiments/algorithm_runner.cpp
            src/experiments/vector_addition_experiment.cpp
            src/experiments/vector_workload.cpp
            src/vulkan_context.cpp
            src/utils/gpu_timestamp_timer.cpp
            src/utils/vulkan_compute_utils.cpp
            src/utils/buffer_utils.cpp
            src/benchmark_runner.cpp
            src/utils/iteration_profile.cpp
            src/experiments/occupancy_modeling_experiment.cpp
            src/experiments/device_local_vs_host_visible_heap_placement_experiment.cpp
            src/experiments/dependent_load_latency_experiment.cpp
            src/experiments/block_reorder_factorial_experiment.cpp
            src/experiments/buffer_vs_image_representation_experiment.cpp
        )

        gpu_memory_layout_add_gtest_target(
            gpu_memory_layout_integration_tests
            "integration"
            TEST_SOURCES ${integration_test_sources}
            APP_SOURCES ${integration_app_sources}
        )

        target_compile_definitions(gpu_memory_layout_integration_tests
            PRIVATE
                GPU_MEMORY_LAYOUT_TEST_HOOKS=1
                GPU_MEMORY_LAYOUT_EXPERIMENTS_BINARY_DIR="$<TARGET_FILE_DIR:gpu_memory_layout_experiments>"
                GPU_MEMORY_LAYOUT_EXPERIMENTS_BINARY_NAME="$<TARGET_FILE_NAME:gpu_memory_layout_experiments>"
                PROJECT_SHADER_BINARY_DIR="${SHADER_BINARY_DIR_NORMALIZED}"
        )

        if(TARGET compile_shaders)
            target_sources(gpu_memory_layout_integration_tests PRIVATE
                tests/integration/missing_update_tests.cpp
                src/experiments/aos_soa_experiment.cpp
                src/experiments/aosoa_blocked_layout_experiment.cpp
                src/experiments/vec3_vec4_padding_costs_experiment.cpp
                src/experiments/gpu_driven_pipeline_blocks_experiment.cpp
            )
            set(missing_update_dir "${CMAKE_CURRENT_BINARY_DIR}/missing_update_shaders")
            target_compile_definitions(gpu_memory_layout_integration_tests PRIVATE
                MISSING_UPDATE_SHADER_DIR="${missing_update_dir}"
            )
            gpu_memory_layout_missing_update_shader(06_aos_vs_soa/06_aos "data[id].mass = mass + 0.000001;")
            gpu_memory_layout_missing_update_shader(06_aos_vs_soa/06_soa "mass[id] = m + 0.000001;")
            gpu_memory_layout_missing_update_shader(07_aosoa_blocked_layout/07_aos "data[id].mass = mass;")
            gpu_memory_layout_missing_update_shader(07_aosoa_blocked_layout/07_soa "mass[id] = m;")
            gpu_memory_layout_missing_update_shader(07_aosoa_blocked_layout/07_aosoa_blocked "data[mass_i] = mass;")
            gpu_memory_layout_missing_update_shader(09_vec3_vec4_padding_costs/09_vec3_padded
                "particle.dt = (particle.dt * 0.999) + 0.0000025;")
            foreach(layout IN ITEMS vec4 split_scalars)
                gpu_memory_layout_missing_update_shader(09_vec3_vec4_padding_costs/09_${layout}
                    "dt = (dt * 0.999) + 0.0000025;")
            endforeach()
            gpu_memory_layout_missing_update_shader(44_gpu_driven_pipeline_blocks/44_gpu_driven_pipeline_blocks
                "bucket_buffer.values[index_value] = 0xffffffffu;"
                "bucket_buffer.values[index_value] = (visible != 0u) ? compute_bucket(input_value) : 0xffffffffu;"
                "if (visible != 0u) { bucket_buffer.values[index_value] = compute_bucket(input_value); }")
        endif()

        add_dependencies(gpu_memory_layout_integration_tests gpu_memory_layout_experiments)
        add_dependencies(gpu_memory_layout_tests gpu_memory_layout_integration_tests)
        add_dependencies(gpu_memory_layout_tests gpu_memory_layout_experiments)
    else()
        message(STATUS "GPU integration tests are disabled (set ENABLE_GPU_INTEGRATION_TESTS=ON to enable).")
    endif()
endfunction()
