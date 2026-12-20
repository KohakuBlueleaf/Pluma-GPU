# frontend/formula/device: the formula kind's patches (and the stages after them) on NVIDIA GPUs (CUDA), single precision (BOLT_WITH_GPU_BUILDER).
# Included from frontend/formula/CMakeLists.txt. The host's clip (patch_clip.hpp) is compiled for both sides with no fused multiply-add.
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
set(CMAKE_CUDA_STANDARD 17)

add_library(bolt_frontend_formula_device_fp32 STATIC ${BOLT_CUDA}/front/cells/formula/patch_host.cpp
            ${BOLT_CUDA}/front/cells/formula/patch_kernels.cu)
# The apps read the private headers of the kind (formula_patches.hpp) and the other group's device_memory.hpp.
target_include_directories(bolt_frontend_formula_device_fp32 PUBLIC ${BOLT_ROOT}/include ${BOLT_ROOT}/src/frontend/formula)
set_property(TARGET bolt_frontend_formula_device_fp32 PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
target_compile_options(bolt_frontend_formula_device_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CXX>:-fsingle-precision-constant;-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsingle-precision-constant,-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
target_link_libraries(bolt_frontend_formula_device_fp32 PUBLIC bolt_frontend_formula_fp32 bolt_core_fp32 CUDA::cudart OpenMP::OpenMP_CXX)

# The check of the patches: the host's part A and the device's, cell by cell (apps/frontend/formula/formula_patches_gpu.cpp).
add_executable(formula_patches_gpu ${BOLT_ROOT}/apps/frontend/formula/formula_patches_gpu.cpp ${BOLT_ROOT}/apps/frontend/formula/patch_legacy.cpp)
target_link_libraries(formula_patches_gpu PRIVATE bolt_frontend_formula_device_fp32 bolt_frontend_triangles_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(formula_patches_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
bolt_precision(formula_patches_gpu fp32)
# Registered in the single-precision build; skipped (exit 77) where no device is present.
add_test(NAME formula_patches_gpu COMMAND formula_patches_gpu --numerics=${BOLT_ROOT}/configs/numerics_fp32.txt two_boxes check=1 quiet=1)
set_tests_properties(formula_patches_gpu PROPERTIES SKIP_RETURN_CODE 77)

# The whole frame with the patches from the device, to compare pictures (apps/frontend/formula/formula_frame_gpu.cpp).
add_executable(formula_frame_gpu ${BOLT_ROOT}/apps/frontend/formula/formula_frame_gpu.cpp)
target_link_libraries(formula_frame_gpu PRIVATE bolt_frontend_formula_device_fp32 bolt_backend_read_fp32 bolt_backend_pencil_fp32
                      bolt_backend_frame_fp32 bolt_backend_solve_fp32 bolt_backend_lamp_fp32 bolt_backend_carry_fp32
                      bolt_backend_assembly_fp32 bolt_frontend_triangles_fp32 bolt_frontend_handmade_fp32 bolt_scene_fp32 bolt_io_fp32 bolt_core_fp32)
target_compile_definitions(formula_frame_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
bolt_precision(formula_frame_gpu fp32)
