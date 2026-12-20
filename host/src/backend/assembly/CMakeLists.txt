# backend/assembly: the assembled scene (cells' entries, global numbering, hand-over, table).
bolt_module(backend/assembly bolt_backend_interface bolt_backend_empty bolt_unified)

# The property programs (apps/backend/assembly/properties/).
bolt_property(backend/assembly/properties hand_over bolt_backend_assembly bolt_frontend_handmade bolt_scene
               bolt_frontend_triangles)

# Bitwise regression check before prepare_operators, with read_scene's default assembly counts.
add_executable(assembly_snapshot EXCLUDE_FROM_ALL checks/backend/assembly/assembly_snapshot.cpp)
bolt_precision(assembly_snapshot fp32)
target_link_libraries(assembly_snapshot PRIVATE bolt_backend_assembly_fp32 bolt_frontend_triangles_fp32)

if(BOLT_WITH_CUDA_ASSEMBLY)
    target_sources(bolt_assembly_cuda PRIVATE ${BOLT_CUDA}/kept/assembly/device.cu)
    target_include_directories(bolt_assembly_cuda PRIVATE ${BOLT_ROOT}/include)
    target_compile_definitions(bolt_assembly_cuda PRIVATE BOLT_REAL=float)
endif()
