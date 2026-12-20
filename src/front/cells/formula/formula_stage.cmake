# The driver of the formula kind's own stage on the device (device/formula_stage.cpp): the patches, tau and the operator stage for
# all the cells of a scene at once, between assemble and prepare_operators. Included from frontend/formula/CMakeLists.txt.
add_library(bolt_frontend_formula_stage_fp32 STATIC ${BOLT_CUDA}/front/cells/formula/formula_stage.cpp)
target_include_directories(bolt_frontend_formula_stage_fp32 PUBLIC ${BOLT_ROOT}/include ${BOLT_ROOT}/src/frontend/formula
                           ${BOLT_CUDA}/front/cells/formula)
set_property(TARGET bolt_frontend_formula_stage_fp32 PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
target_compile_options(bolt_frontend_formula_stage_fp32 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsingle-precision-constant;-ffp-contract=off>)
target_link_libraries(bolt_frontend_formula_stage_fp32 PUBLIC bolt_frontend_formula_device_fp32 bolt_frontend_formula_operator_fp32
                      bolt_frontend_formula_tau_device_fp32 bolt_frontend_formula_fp32 bolt_core_fp32 CUDA::cudart OpenMP::OpenMP_CXX)
