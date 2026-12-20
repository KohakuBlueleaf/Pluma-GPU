# frontend/formula/device/tau: tau (S8b) of the formula kind on NVIDIA GPUs (CUDA), single precision (BOLT_WITH_GPU_BUILDER).
# Included from frontend/formula/CMakeLists.txt. No relocatable device code and no OptiX: the walk reads the host's own tree, flat.
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
set(CMAKE_CUDA_STANDARD 17)

file(GLOB BOLT_TAU_SOURCES CONFIGURE_DEPENDS ${BOLT_CUDA}/front/cells/formula/tau/*.cpp ${BOLT_CUDA}/front/cells/formula/tau/*.cu)
add_library(bolt_frontend_formula_tau_device_fp32 STATIC ${BOLT_TAU_SOURCES})
target_include_directories(bolt_frontend_formula_tau_device_fp32 PUBLIC ${BOLT_ROOT}/include ${BOLT_ROOT}/src/frontend/formula
                           ${BOLT_CUDA}/front/cells/formula/tau)
set_property(TARGET bolt_frontend_formula_tau_device_fp32 PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
set_property(TARGET bolt_frontend_formula_tau_device_fp32 PROPERTY CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(bolt_frontend_formula_tau_device_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CXX>:-fsingle-precision-constant;-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsingle-precision-constant,-ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
target_link_libraries(bolt_frontend_formula_tau_device_fp32 PUBLIC bolt_frontend_formula_fp32 bolt_core_fp32 CUDA::cudart OpenMP::OpenMP_CXX)

# The check of tau: the host's compute_tau and the device's, cell by cell, compared and timed (apps/frontend/formula/formula_tau_gpu.cpp).
add_executable(formula_tau_gpu ${BOLT_ROOT}/apps/frontend/formula/formula_tau_gpu.cpp)
target_link_libraries(formula_tau_gpu PRIVATE bolt_frontend_formula_tau_device_fp32 bolt_frontend_triangles_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(formula_tau_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
# The hand-over check calls the operator stage's two entries (device/operator), which are built before this file is read.
if(TARGET bolt_frontend_formula_operator_fp32)
    target_link_libraries(formula_tau_gpu PRIVATE bolt_frontend_formula_operator_fp32)
    target_compile_definitions(formula_tau_gpu PRIVATE TAU_HANDOVER_CHECK=1)
endif()
bolt_precision(formula_tau_gpu fp32)

# The features of a scene's surfaces (apps/frontend/formula/formula_tau_features.cpp): a listing, host only.
add_executable(formula_tau_features ${BOLT_ROOT}/apps/frontend/formula/formula_tau_features.cpp)
target_link_libraries(formula_tau_features PRIVATE bolt_scene_fp32 bolt_material_fp32 bolt_core_fp32)
bolt_precision(formula_tau_features fp32)
