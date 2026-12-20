# frontend/formula: the cell in its mathematical form (docs/implementation.md 5.5).
bolt_module(frontend/formula bolt_unified bolt_geometry bolt_material bolt_scene)

bolt_app(frontend/formula law_bench bolt_frontend_triangles bolt_backend_frame bolt_backend_lamp
         bolt_backend_solve bolt_backend_assembly bolt_scene)

# The property program of the reconstruction (apps/frontend/formula/properties/): identities with an exit code.
bolt_property(frontend/formula/properties patch_reconstruction bolt_frontend_formula bolt_frontend_triangles
              bolt_backend_assembly bolt_scene)

# The patches (and the stages after them) of this kind on a GPU: frontend/formula/device (CUDA, the GPU builder's toolchain).
if(BOLT_WITH_GPU_BUILDER)
    include(${BOLT_CUDA}/front/cells/formula/CMakeLists.txt)
    # The operator stage of the formula kind's cells on a GPU (S8c to S8e): device/operator.
    include(${BOLT_CUDA}/front/cells/formula/operator/CMakeLists.txt)
    # Tau (S8b) of the formula kind's cells on a GPU: device/tau.
    if(EXISTS ${BOLT_CUDA}/front/cells/formula/tau/CMakeLists.txt)
        include(${BOLT_CUDA}/front/cells/formula/tau/CMakeLists.txt)
    endif()
    # The driver that calls the three device entries for all the cells of a scene (device/formula_stage): the frame's own use.
    if(TARGET bolt_frontend_formula_tau_device_fp32)
        include(${BOLT_CUDA}/front/cells/formula/formula_stage.cmake)
    endif()
endif()
