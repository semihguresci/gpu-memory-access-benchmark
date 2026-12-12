set(EXPERIMENT_MANIFEST_JSON_PATH "${CMAKE_SOURCE_DIR}/config/experiment_manifest.json")
# Manifest-only changes must regenerate the registry and its device requirements.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${EXPERIMENT_MANIFEST_JSON_PATH}")
file(READ "${EXPERIMENT_MANIFEST_JSON_PATH}" _experiment_manifest_json)

# CMake consumes the same manifest JSON as the Python tooling so new experiments
# only need one registration edit before build and script paths stay aligned.

string(JSON _experiment_count LENGTH "${_experiment_manifest_json}" experiments)
if(_experiment_count EQUAL 0)
    message(FATAL_ERROR "Experiment manifest at ${EXPERIMENT_MANIFEST_JSON_PATH} is empty.")
endif()

set(EXPERIMENT_MANIFEST_ENTRIES "")
set(EXPERIMENT_SOURCE_FILES "")
set(EXPERIMENT_ADAPTER_SOURCE_FILES "")

math(EXPR _experiment_last_index "${_experiment_count} - 1")
foreach(_index RANGE ${_experiment_last_index})
    string(JSON _experiment_id GET "${_experiment_manifest_json}" experiments ${_index} id)
    string(JSON _display_name GET "${_experiment_manifest_json}" experiments ${_index} display_name)
    string(JSON _category GET "${_experiment_manifest_json}" experiments ${_index} category)
    string(JSON _adapter_symbol GET "${_experiment_manifest_json}" experiments ${_index} adapter_symbol)
    string(JSON _enabled_value GET "${_experiment_manifest_json}" experiments ${_index} enabled)
    string(JSON _source_path GET "${_experiment_manifest_json}" experiments ${_index} source)
    string(JSON _adapter_source_path GET "${_experiment_manifest_json}" experiments ${_index} adapter_source)
    string(JSON _local_x GET "${_experiment_manifest_json}" experiments ${_index} required_local_size 0)
    string(JSON _local_y GET "${_experiment_manifest_json}" experiments ${_index} required_local_size 1)
    string(JSON _local_z GET "${_experiment_manifest_json}" experiments ${_index} required_local_size 2)
    string(JSON _shared_bytes GET "${_experiment_manifest_json}" experiments ${_index} required_shared_memory_bytes)
    # Keep the native smoke workload small, independently of collection sizes.
    string(JSON _default_bytes ERROR_VARIABLE _missing GET "${_experiment_manifest_json}" experiments ${_index} native_default_bytes)
    if(_missing)
        set(_default_bytes 4194304)
    endif()
    string(JSON _minimum_bytes ERROR_VARIABLE _missing GET "${_experiment_manifest_json}" experiments ${_index} minimum_scratch_bytes)
    if(_missing)
        set(_minimum_bytes 1)
    endif()
    if(NOT _default_bytes MATCHES "^[1-9][0-9]*$" OR NOT _minimum_bytes MATCHES "^[1-9][0-9]*$"
       OR _default_bytes LESS _minimum_bytes)
        message(FATAL_ERROR "Invalid scratch requirements for '${_experiment_id}'")
    endif()

    if(_experiment_id STREQUAL "" OR _display_name STREQUAL "" OR _category STREQUAL "" OR _adapter_symbol STREQUAL "")
        message(FATAL_ERROR "Experiment manifest entry ${_index} is missing required registry fields.")
    endif()
    if(_source_path STREQUAL "" OR _adapter_source_path STREQUAL "")
        message(FATAL_ERROR "Experiment manifest entry '${_experiment_id}' is missing source paths.")
    endif()

    if(_enabled_value)
        set(_enabled_literal "ON")
    else()
        set(_enabled_literal "OFF")
    endif()

    list(APPEND EXPERIMENT_MANIFEST_ENTRIES
        "${_experiment_id}|${_display_name}|${_category}|${_adapter_symbol}|${_enabled_literal}|${_local_x}|${_local_y}|${_local_z}|${_shared_bytes}|${_default_bytes}|${_minimum_bytes}"
    )
    list(APPEND EXPERIMENT_SOURCE_FILES "${CMAKE_SOURCE_DIR}/${_source_path}")
    list(APPEND EXPERIMENT_ADAPTER_SOURCE_FILES "${CMAKE_SOURCE_DIR}/${_adapter_source_path}")
endforeach()
