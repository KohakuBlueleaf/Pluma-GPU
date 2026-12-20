# backend/channels: the stored cell-to-cell step of a line, by bundle.
bolt_module(backend/channels bolt_backend_carry bolt_backend_assembly bolt_unified
            bolt_geometry)

if(BOLT_WITH_CUDA_KEPT)
    add_library(bolt_channel_cuda STATIC ${BOLT_CUDA}/kept/channels/reach.cu)
    set_target_properties(bolt_channel_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(bolt_channel_cuda PRIVATE --fmad=false -lineinfo)
    target_link_libraries(bolt_channel_cuda PUBLIC bolt_core_fp32 CUDA::cudart)
    target_link_libraries(bolt_backend_channels_fp32 PUBLIC bolt_channel_cuda)
endif()
