# backend/lamp: the lamp side, the right-hand side of the field equation by lines.
bolt_module(backend/lamp bolt_backend_carry bolt_backend_channels bolt_backend_assembly
            bolt_backend_solve
            bolt_backend_pencil
            bolt_unified)

# Batched geometry for the FP32 kept walk. No OptiX SDK or fixed SM required.
if(BOLT_WITH_CUDA_KEPT)
    # The FP32 cell contract has an optional geometry view, so all its users
    # must see the same layout, including front ends and replay programs.
    target_compile_definitions(bolt_core_fp32 PUBLIC BOLT_CUDA_KEPT)
    add_library(bolt_backend_kept_cuda STATIC ${BOLT_CUDA}/kept/relation/walk.cu)
    set_target_properties(bolt_backend_kept_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(bolt_backend_kept_cuda PRIVATE --fmad=false -lineinfo)
    if(BOLT_WITH_CUDA_ANSWER)
        target_compile_definitions(bolt_backend_lamp_fp32 PRIVATE BOLT_KEPT_RESIDENT)
        target_compile_definitions(bolt_backend_kept_cuda PUBLIC BOLT_HAS_KEPT_ARENA)
        target_sources(bolt_backend_kept_cuda PRIVATE ${BOLT_CUDA}/kept/relation/resident.cu
                       ${BOLT_CUDA}/kept/relation/kept_native_pub.cu
                       ${BOLT_CUDA}/kept/relation/kept_survey.cu
                       ${BOLT_CUDA}/kept/relation/device_survey.cu
                       ${BOLT_CUDA}/kept/relation/kept_wave_fast.cu
                       ${BOLT_CUDA}/kept/relation/sweep.cu
                       ${BOLT_CUDA}/kept/relation/sweep_enter.cu
                       ${BOLT_CUDA}/kept/relation/sweep_mask.cu
                       ${BOLT_CUDA}/kept/relation/sweep_roots_extended.cu
                       ${BOLT_CUDA}/kept/relation/sweep_roots_pair.cu
                       ${BOLT_CUDA}/kept/relation/sweep_roots_plain.cu
                       ${BOLT_CUDA}/kept/relation/sweep_rounds.cu
                       ${BOLT_CUDA}/kept/relation/sweep_route.cu
                       ${BOLT_CUDA}/kept/relation/sweep_wrapped_extended.cu
                       ${BOLT_CUDA}/kept/relation/sweep_wrapped_plain.cu
                       ${BOLT_CUDA}/kept/relation/sweep_kinds.cu
                       ${BOLT_CUDA}/kept/relation/sweep_publish.cu)
        set_target_properties(bolt_backend_kept_cuda PROPERTIES CUDA_STANDARD 20)
        target_compile_options(bolt_backend_kept_cuda PRIVATE --expt-relaxed-constexpr)
        target_link_libraries(bolt_backend_kept_cuda PUBLIC bolt_unified_answer_cuda)
        # The sweep's kernels are defined in their own files and launched from sweep.cu: their template stubs
        # must link across files (host linkage only; the device code stays whole-program, no -rdc).
        set_source_files_properties(${BOLT_CUDA}/kept/relation/sweep.cu ${BOLT_CUDA}/kept/relation/sweep_enter.cu ${BOLT_CUDA}/kept/relation/sweep_mask.cu ${BOLT_CUDA}/kept/relation/sweep_roots_extended.cu ${BOLT_CUDA}/kept/relation/sweep_roots_pair.cu ${BOLT_CUDA}/kept/relation/sweep_roots_plain.cu ${BOLT_CUDA}/kept/relation/sweep_rounds.cu ${BOLT_CUDA}/kept/relation/sweep_route.cu ${BOLT_CUDA}/kept/relation/sweep_wrapped_extended.cu ${BOLT_CUDA}/kept/relation/sweep_wrapped_plain.cu ${BOLT_CUDA}/kept/relation/sweep_kinds.cu
                                    PROPERTIES COMPILE_OPTIONS "-static-global-template-stub=false")
    endif()
    target_link_libraries(bolt_backend_kept_cuda PUBLIC bolt_core_fp32 CUDA::cudart)
    target_sources(bolt_backend_lamp_fp32 PRIVATE ${BOLT_CUDA}/kept/relation/batch.cpp)
    target_link_libraries(bolt_backend_lamp_fp32 PUBLIC bolt_backend_kept_cuda)
    add_executable(check_kept_geometry EXCLUDE_FROM_ALL checks/kept_geometry.cpp)
    bolt_precision(check_kept_geometry fp32)
    target_include_directories(check_kept_geometry PRIVATE ${BOLT_ROOT}/src)
    target_link_libraries(check_kept_geometry PRIVATE bolt_frontend_triangles_fp32 bolt_backend_kept_cuda)
endif()

# The solve against lamp particles on a scene, with no read.
bolt_app(backend/lamp solve_truth bolt_backend_frame bolt_backend_lamp bolt_backend_solve
         bolt_backend_assembly bolt_backend_carry bolt_backend_read bolt_frontend_triangles
         bolt_frontend_handmade bolt_frontend_empty bolt_frontend_table
         bolt_frontend_emitter bolt_frontend_analytic bolt_frontend_common
         bolt_frontend_medium bolt_scene bolt_io)

# The property programs (apps/backend/lamp/properties/).
bolt_property(backend/lamp/properties lamp_side bolt_backend_lamp bolt_backend_solve bolt_frontend_handmade)

foreach(T ${BOLT_TYPES})
    target_sources(bolt_backend_lamp_${T} PRIVATE ${BOLT_CUDA}/kept/maps/maps.cpp)
endforeach()
if(BOLT_WITH_CUDA_READ)
    add_library(bolt_read2_cuda STATIC ${BOLT_CUDA}/kept/maps/deposit.cu ${BOLT_CUDA}/kept/maps/device.cu)
    set_target_properties(bolt_read2_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(bolt_read2_cuda PRIVATE --fmad=false --expt-relaxed-constexpr -lineinfo)
    target_compile_definitions(bolt_read2_cuda PUBLIC BOLT_READ2_CUDA)
    target_link_libraries(bolt_read2_cuda PUBLIC bolt_core_fp32 CUDA::cudart)
    if(BOLT_WITH_CUDA_KEPT AND BOLT_WITH_CUDA_ANSWER)
        target_sources(bolt_read2_cuda PRIVATE ${BOLT_CUDA}/kept/maps/light_wave.cu)
    endif()
    target_link_libraries(bolt_backend_lamp_fp32 PUBLIC bolt_read2_cuda)
endif()
add_executable(check_kept_zero_entry EXCLUDE_FROM_ALL src/backend/lamp/checks/zero_entry.cpp)
bolt_precision(check_kept_zero_entry fp32)
target_link_libraries(check_kept_zero_entry PRIVATE bolt_backend_lamp_fp32)

# The lamp end and the read maps on the device, and their probe program.
include(${BOLT_CUDA}/kept/lamp/CMakeLists.txt)
