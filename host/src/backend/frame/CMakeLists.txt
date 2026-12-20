# backend/frame: the back end's frame (once before the loop, the loop, once after it) and its
# one entry, over every stage below it.
bolt_module(backend/frame bolt_backend_solve bolt_backend_lamp bolt_backend_carry
            bolt_backend_channels
            bolt_backend_assembly bolt_unified)

if(BOLT_WITH_CUDA_SOLVE)
    add_library(bolt_deposit_cuda STATIC ${BOLT_CUDA}/solve/correction/deposit.cu)
    target_include_directories(bolt_deposit_cuda PRIVATE ${BOLT_ROOT}/include)
    set_target_properties(bolt_deposit_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(bolt_deposit_cuda PRIVATE --fmad=false -lineinfo)
    target_link_libraries(bolt_deposit_cuda PUBLIC CUDA::cudart)
    target_compile_definitions(bolt_backend_frame_fp32 PRIVATE BOLT_CUDA_DEPOSIT)
    target_link_libraries(bolt_backend_frame_fp32 PRIVATE bolt_deposit_cuda)
endif()
