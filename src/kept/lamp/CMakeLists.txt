# The lamp end and the read's light maps on the device (BOLT_LAMP_DEVICE=1), and the program that times and checks them.
foreach(T ${BOLT_TYPES})
    target_sources(bolt_backend_lamp_${T} PRIVATE ${BOLT_CUDA}/kept/lamp/device_builder.cpp
                   ${BOLT_CUDA}/kept/lamp/lay_sky.cpp ${BOLT_CUDA}/kept/lamp/lamp_call.cpp)
endforeach()
if(TARGET bolt_read2_cuda)
    target_sources(bolt_read2_cuda PRIVATE ${BOLT_CUDA}/kept/lamp/device_maps.cu
                   ${BOLT_CUDA}/kept/lamp/sky_device.cu)
endif()
add_executable(lamp_probe_fp32 ${BOLT_CUDA}/kept/lamp/lamp_probe.cpp)
bolt_precision(lamp_probe_fp32 fp32)
set_target_properties(lamp_probe_fp32 PROPERTIES OUTPUT_NAME lamp_probe.fp32)
target_include_directories(lamp_probe_fp32 PRIVATE ${BOLT_ROOT})
target_link_libraries(lamp_probe_fp32 PRIVATE bolt_core_fp32 bolt_stage_replay_fp32)
target_compile_definitions(lamp_probe_fp32 PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
if(BOLT_WITH_CUDA_SOLVE)
    target_compile_definitions(lamp_probe_fp32 PRIVATE BOLT_CUDA_DEPOSIT)
endif()
