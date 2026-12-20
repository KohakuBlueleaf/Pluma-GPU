# frontend/formula/device/operator: the operator stage of the formula kind's cells on NVIDIA GPUs (CUDA), single precision (BOLT_WITH_GPU_BUILDER).
# Included from frontend/formula/CMakeLists.txt. The decisive arithmetic (operator_math.cuh) is compiled for both sides with no fused multiply-add.
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
set(CMAKE_CUDA_STANDARD 17)

add_library(bolt_frontend_formula_operator_fp32 STATIC ${BOLT_CUDA}/front/cells/formula/operator/operator_host.cpp
            ${BOLT_CUDA}/front/cells/formula/operator/operator_kernels.cu)
target_include_directories(bolt_frontend_formula_operator_fp32 PUBLIC ${BOLT_ROOT}/include ${BOLT_ROOT}/src/frontend/formula)
set_property(TARGET bolt_frontend_formula_operator_fp32 PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
target_compile_options(bolt_frontend_formula_operator_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CXX>:-fsingle-precision-constant;-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsingle-precision-constant,-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr --extended-lambda>)
target_link_libraries(bolt_frontend_formula_operator_fp32 PUBLIC bolt_frontend_formula_fp32 bolt_core_fp32 CUDA::cudart OpenMP::OpenMP_CXX)

# The check of the operator stage: the host's and the device's, cell by cell (apps/frontend/formula/formula_operator_gpu.cpp).
add_executable(formula_operator_gpu ${BOLT_ROOT}/apps/frontend/formula/formula_operator_gpu.cpp)
target_link_libraries(formula_operator_gpu PRIVATE bolt_frontend_formula_operator_fp32 bolt_frontend_triangles_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(formula_operator_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
bolt_precision(formula_operator_gpu fp32)
# Registered in the single-precision build; skipped (exit 77) where no device is present.
add_test(NAME formula_operator_gpu COMMAND formula_operator_gpu two_boxes)
set_tests_properties(formula_operator_gpu PROPERTIES SKIP_RETURN_CODE 77)
