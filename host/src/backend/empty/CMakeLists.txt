# backend/empty: the empty space's table by geometry.
bolt_module(backend/empty bolt_backend_interface bolt_unified)

bolt_app(backend/empty empty_table bolt_backend_empty)

# The property programs (apps/backend/empty/properties/).
bolt_property(backend/empty/properties empty_table_properties bolt_backend_empty bolt_scene bolt_frontend_triangles)
bolt_property(backend/empty/properties landing_properties bolt_backend_empty)

if(BOLT_WITH_CUDA_ASSEMBLY)
    add_library(bolt_assembly_cuda STATIC ${BOLT_CUDA}/kept/table/device.cu)
    set_target_properties(bolt_assembly_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(bolt_assembly_cuda PRIVATE --fmad=false -lineinfo)
    target_link_libraries(bolt_assembly_cuda PUBLIC CUDA::cudart)
    target_compile_definitions(bolt_backend_empty_fp32 PRIVATE BOLT_CUDA_ASSEMBLY)
    target_link_libraries(bolt_backend_empty_fp32 PRIVATE bolt_assembly_cuda)
endif()
