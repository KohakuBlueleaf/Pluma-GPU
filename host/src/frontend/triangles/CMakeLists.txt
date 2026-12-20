# frontend/triangles: the cell contract and the kind of cell made of triangles.
bolt_module(frontend/triangles bolt_geometry bolt_scene bolt_material
            bolt_backend_interface bolt_backend_carry bolt_unified bolt_frontend_handmade
            bolt_frontend_empty bolt_frontend_formula)

bolt_property(frontend/triangles/properties ownership bolt_frontend_triangles)
bolt_property(frontend/triangles/properties solid_angle bolt_frontend_triangles)

bolt_app(frontend/triangles render_scene bolt_frontend_triangles bolt_backend_read
         bolt_backend_solve bolt_backend_lamp bolt_backend_carry bolt_backend_assembly
         bolt_io)


bolt_app(frontend/triangles legal_scene bolt_frontend_triangles bolt_backend_assembly
         bolt_unified)

bolt_app(frontend/triangles furnace_faces bolt_frontend_triangles bolt_backend_lamp
         bolt_backend_carry bolt_backend_assembly)

# frontend/triangles/optix: the builder's walks of this kind's cells on NVIDIA GPUs (CUDA and OptiX, OptiX_INSTALL_DIR
# given), optional.
option(BOLT_WITH_GPU_BUILDER "Build the builder's walks of the line-built cells on NVIDIA GPUs (CUDA and OptiX)" OFF)
if(BOLT_WITH_GPU_BUILDER)
    include(${BOLT_CUDA}/front/CMakeLists.txt)
endif()
