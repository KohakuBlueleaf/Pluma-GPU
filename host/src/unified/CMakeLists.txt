# unified: the boundary type between the front end and the back end, and the services on it.
bolt_module(unified bolt_geometry bolt_io)

# The programs (apps/unified/).
bolt_app(unified compare_field bolt_unified bolt_io)

# The cells' answers in plain data on an NVIDIA GPU (single precision only): ${BOLT_CUDA}/kept/answer/. Off by default; the
# host reference (answer_batch.cpp) is built either way.
if(BOLT_WITH_CUDA_ANSWER)
    add_library(bolt_unified_answer_cuda STATIC ${BOLT_CUDA}/kept/answer/answer_batch.cu
                ${BOLT_CUDA}/kept/answer/kept_arena.cu)
    set_source_files_properties(${BOLT_CUDA}/kept/answer/kept_arena.cu PROPERTIES COMPILE_OPTIONS "-Xcompiler=-fopenmp")
    target_include_directories(bolt_unified_answer_cuda PUBLIC ${BOLT_ROOT}/include)
    target_compile_definitions(bolt_unified_answer_cuda PRIVATE BOLT_REAL=float)
    # The host's arithmetic: no contraction into fused multiply-adds, IEEE division and square root.
    target_compile_options(bolt_unified_answer_cuda PRIVATE
                           $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -fmad=false -prec-div=true -prec-sqrt=true
                           --expt-relaxed-constexpr -std=c++20>)
    set_target_properties(bolt_unified_answer_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(bolt_unified_answer_cuda PUBLIC CUDA::cudart PRIVATE bolt_core_fp32)
    target_compile_definitions(bolt_unified_fp32 PRIVATE BOLT_CUDA_ANSWER)
    target_link_libraries(bolt_unified_fp32 PUBLIC bolt_unified_answer_cuda)
endif()
