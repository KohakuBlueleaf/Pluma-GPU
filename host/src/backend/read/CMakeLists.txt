# backend/read: the read, from the solved field to the picture.
bolt_module(backend/read bolt_backend_carry bolt_backend_assembly bolt_backend_solve
            bolt_backend_pencil bolt_backend_frame bolt_backend_channels bolt_unified)

foreach(T ${BOLT_TYPES})
    target_sources(bolt_backend_read_${T} PRIVATE
                   ${BOLT_ROOT}/src/backend/read/spatial/fit.cpp
                   ${BOLT_ROOT}/src/backend/read/spatial/transport.cpp)
endforeach()

# The read's linear rows summed on an NVIDIA GPU (single precision only): ${BOLT_CUDA}/kept/field_read/.
if(BOLT_WITH_CUDA_READ)
    if(BOLT_WITH_CUDA_KEPT AND BOLT_WITH_CUDA_ANSWER)
        target_compile_definitions(bolt_backend_read_fp32 PRIVATE BOLT_READ2_RESIDENT)
        target_sources(bolt_read2_cuda PRIVATE ${BOLT_CUDA}/kept/field_read/ray_tail.cu
                       ${BOLT_CUDA}/kept/field_read/primary.cu ${BOLT_CUDA}/kept/field_read/area.cu)
        target_link_libraries(bolt_read2_cuda PUBLIC bolt_unified_answer_cuda)
    endif()
    target_sources(bolt_read2_cuda PRIVATE ${BOLT_CUDA}/kept/field_read/camera_roots.cu ${BOLT_CUDA}/kept/field_read/flight_wave.cu ${BOLT_CUDA}/kept/field_read/flight.cu)
    add_library(bolt_backend_read_cuda STATIC ${BOLT_CUDA}/kept/field_read/row_sums.cu)
    target_sources(bolt_backend_read_cuda PRIVATE ${BOLT_CUDA}/kept/field_read/connect.cu)
    target_compile_definitions(bolt_backend_read_cuda PRIVATE BOLT_READ_GEOMETRY)
    set_target_properties(bolt_backend_read_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(bolt_backend_read_cuda PUBLIC ${BOLT_ROOT}/include)
    # -fmad=false: an event's sum is rounded as the host's row_sum_pixel rounds it.
    target_compile_definitions(bolt_backend_read_cuda PRIVATE BOLT_REAL=float)
    target_compile_options(bolt_backend_read_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -fmad=false>)
    set_target_properties(bolt_backend_read_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(bolt_backend_read_cuda PUBLIC CUDA::cudart)
    target_compile_definitions(bolt_backend_read_fp32 PUBLIC BOLT_CUDA_READ)
    target_link_libraries(bolt_backend_read_fp32 PUBLIC bolt_backend_read_cuda)

    # Share the FP32 cell layout and kernel even when building without the kept relation.
    if(NOT TARGET bolt_backend_kept_cuda)
        target_compile_definitions(bolt_core_fp32 PUBLIC BOLT_READ_GEOMETRY)
        add_library(bolt_backend_kept_cuda STATIC ${BOLT_CUDA}/kept/relation/walk.cu)
        set_target_properties(bolt_backend_kept_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_compile_options(bolt_backend_kept_cuda PRIVATE --fmad=false -lineinfo)
        target_link_libraries(bolt_backend_kept_cuda PUBLIC bolt_core_fp32 CUDA::cudart)
        add_executable(check_kept_geometry EXCLUDE_FROM_ALL checks/kept_geometry.cpp)
        bolt_precision(check_kept_geometry fp32)
        target_include_directories(check_kept_geometry PRIVATE ${BOLT_ROOT}/src)
        target_link_libraries(check_kept_geometry PRIVATE bolt_frontend_triangles_fp32 bolt_backend_kept_cuda)
    endif()
    target_link_libraries(bolt_backend_read_fp32 PUBLIC bolt_backend_kept_cuda)
    add_executable(check_read_walk EXCLUDE_FROM_ALL checks/read_walk.cpp)
    bolt_precision(check_read_walk fp32)
    target_include_directories(check_read_walk PRIVATE ${BOLT_ROOT}/src)
    target_link_libraries(check_read_walk PRIVATE bolt_backend_read_fp32 bolt_frontend_handmade_fp32)
    # The old deferred connection fixture required the removed Reader::row_values API.
endif()

bolt_app(backend/read render_unified bolt_backend_read bolt_backend_frame bolt_backend_solve bolt_backend_lamp
         bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade bolt_io)

bolt_app(backend/read read_scene bolt_backend_read bolt_backend_pencil bolt_backend_frame bolt_backend_solve
         bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_triangles bolt_frontend_handmade
         bolt_scene bolt_io)

# The frame of read_scene may take the GPU front end's product (front=device).
if(BOLT_WITH_GPU_BUILDER)
    target_link_libraries(read_scene_fp32 PRIVATE bolt_frontend_triangles_optix_fp32)
    if(TARGET bolt_frontend_formula_stage_fp32)
        target_link_libraries(read_scene_fp32 PRIVATE bolt_frontend_formula_stage_fp32)
    endif()
    target_compile_definitions(read_scene_fp32 PRIVATE BOLT_WITH_GPU_BUILDER=1)
endif()

# Replays use the same scene loader and binding as read_scene, in CPU and CUDA builds.
foreach(T ${BOLT_TYPES})
    add_library(bolt_stage_replay_${T} STATIC apps/common/stage_replay.cpp)
    bolt_precision(bolt_stage_replay_${T} ${T})
    target_compile_definitions(bolt_stage_replay_${T} PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
    target_link_libraries(bolt_stage_replay_${T} PUBLIC bolt_backend_read_${T} bolt_frontend_triangles_${T}
                          bolt_frontend_handmade_${T} bolt_scene_${T} bolt_io_${T})
    target_link_libraries(read_scene_${T} PRIVATE bolt_stage_replay_${T})
endforeach()
# The replays make their frame by read_frame.hpp as read_scene does (it is inline: one definition in every program), so the device front end
# is in them too.
if(BOLT_WITH_GPU_BUILDER)
    target_compile_definitions(bolt_stage_replay_fp32 PUBLIC BOLT_WITH_GPU_BUILDER=1)
    target_link_libraries(bolt_stage_replay_fp32 PUBLIC bolt_frontend_triangles_optix_fp32)
    if(TARGET bolt_frontend_formula_stage_fp32)
        target_link_libraries(bolt_stage_replay_fp32 PUBLIC bolt_frontend_formula_stage_fp32)
    endif()
endif()
bolt_app(backend/solve kept_replay bolt_stage_replay)
bolt_app(backend/solve read_replay bolt_stage_replay)
bolt_app(backend/solve scope_replay bolt_stage_replay)
# The key of the snapshot store's producers (cmake/snapshot_sources.cmake), regenerated when one of them changes.
include(${BOLT_ROOT}/cmake/snapshot_sources.cmake)
bolt_snapshot_sources(snapshot_sources "${BOLT_ROOT}")
get_cmake_property(snapshot_variables CACHE_VARIABLES)
set(snapshot_build "${CMAKE_BUILD_TYPE} ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CXX_FLAGS}")
string(APPEND snapshot_build " ${CMAKE_CXX_FLAGS_RELEASE} cuda ${CMAKE_CUDA_COMPILER_VERSION} ${CMAKE_CUDA_ARCHITECTURES}")
string(APPEND snapshot_build " ${CMAKE_CUDA_FLAGS}")
foreach(v ${snapshot_variables})
    if(v MATCHES "^BOLT_" AND NOT v MATCHES "^BOLT_SCOPE_(SOURCE_ID|REVISION)$")
        string(APPEND snapshot_build " ${v}=${${v}}")
    endif()
endforeach()
string(REPLACE ";" "," snapshot_build "${snapshot_build}")
set(snapshot_header "${CMAKE_CURRENT_BINARY_DIR}/snapshot_inputs/snapshot_inputs.hpp")
add_custom_command(OUTPUT "${snapshot_header}"
    COMMAND ${CMAKE_COMMAND} -DROOT=${BOLT_ROOT} -DOUT=${snapshot_header} "-DBUILD=${snapshot_build}"
            -P ${BOLT_ROOT}/cmake/snapshot_inputs.cmake
    DEPENDS ${snapshot_sources} VERBATIM)
add_custom_target(bolt_snapshot_inputs DEPENDS "${snapshot_header}")
foreach(T ${BOLT_TYPES})
    add_dependencies(scope_replay_${T} bolt_snapshot_inputs)
    target_include_directories(scope_replay_${T} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/snapshot_inputs")
endforeach()
if(BOLT_SCOPE_REVISION)
    target_compile_definitions(scope_replay_fp32 PRIVATE BOLT_SCOPE_REVISION="${BOLT_SCOPE_REVISION}")
endif()
if(BOLT_WITH_CUDA_SOLVE)
    target_compile_definitions(scope_replay_fp32 PRIVATE BOLT_CUDA_DEPOSIT)
endif()
# The exporter of the GPU read (bolt_cuda), when the build names its folder: one container a frame, from the program that solves.
if(BOLT_EXPORT_DIR)
    include(${BOLT_EXPORT_DIR}/tree_export.cmake)
endif()

option(BOLT_KEPT4_BOUNDS "Compile additional occupancy variants for the kept wavefront" OFF)
if(BOLT_KEPT4_BOUNDS)
    target_compile_definitions(bolt_backend_kept_cuda PRIVATE BOLT_KEPT4_BOUNDS)
endif()

option(BOLT_KEPT4_COUNTERS "Enable Linux CUDA kernel diagnostics in FP32 kept replay" OFF)
if(BOLT_KEPT4_COUNTERS)
    target_compile_definitions(bolt_backend_kept_cuda PRIVATE BOLT_KEPT4_COUNTERS)
    target_compile_definitions(kept_replay_fp32 PRIVATE BOLT_KEPT4_COUNTERS)
    target_link_libraries(kept_replay_fp32 PRIVATE CUDA::cudart)
    target_link_options(kept_replay_fp32 PRIVATE
        -Wl,--wrap=cudaLaunchKernel -Wl,--wrap=__cudaLaunchKernel -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync)
endif()

bolt_app(backend/read read_bench bolt_backend_read bolt_backend_pencil bolt_backend_frame bolt_backend_solve
         bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_triangles bolt_frontend_handmade
         bolt_scene bolt_io)

bolt_app(backend/read read_combine bolt_io)

bolt_app(backend/read read_stats bolt_io)

bolt_app(backend/read read_table bolt_io)

bolt_check(backend/read spatial_fit bolt_backend_read)

# The property programs (apps/backend/read/properties/).
bolt_property(backend/read/properties closed_room bolt_backend_read bolt_backend_solve bolt_backend_lamp bolt_backend_carry
               bolt_backend_assembly bolt_frontend_handmade bolt_io)

# The check of the cells' answers in plain data (unified/answer_batch.hpp) against their callbacks, on a scene's frame.
bolt_app(backend/read answer_check bolt_backend_read bolt_backend_pencil bolt_backend_frame bolt_backend_solve
         bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_triangles bolt_frontend_handmade
         bolt_scene bolt_io)

add_executable(check_flight_batch EXCLUDE_FROM_ALL apps/backend/read/check_flight_batch.cpp)
bolt_precision(check_flight_batch fp32)
target_link_libraries(check_flight_batch PRIVATE bolt_backend_read_fp32)
if(BOLT_SCOPE_SOURCE_ID)
    target_compile_definitions(scope_replay_fp32 PRIVATE BOLT_SCOPE_SOURCE_ID="${BOLT_SCOPE_SOURCE_ID}")
endif()
