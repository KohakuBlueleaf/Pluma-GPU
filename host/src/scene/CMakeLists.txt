# scene: surfaces, materials, the camera, the regions; the scenes themselves.
bolt_module(scene bolt_material)

# The module's sub-folders: rooms/ (the scenes of scenes.hpp), kit/ (the scene kit), gltf/ (the glTF loader, its
# JSON reader and its regions file), image/ (the picture decoders). Their sources join the module's library; a
# private header is found beside its sources, and kit/ is on the library's private include path because
# toy_scenes.cpp includes kit.hpp.
foreach(T ${BOLT_TYPES})
    file(GLOB_RECURSE scene_sub_sources_${T} CONFIGURE_DEPENDS ${BOLT_ROOT}/src/scene/*/*.cpp)
    target_sources(bolt_scene_${T} PRIVATE ${scene_sub_sources_${T}})
    target_include_directories(bolt_scene_${T} PRIVATE ${BOLT_ROOT}/src/scene/kit)
endforeach()

bolt_app(scene base_colour_view bolt_scene bolt_io)

option(BOLT_LOAD_TABLES "Generate scene-independent material quadrature at build time" OFF)
if(BOLT_LOAD_TABLES)
    foreach(T ${BOLT_TYPES})
        set(gen bolt_load_tables_${T})
        add_executable(${gen} apps/common/load_tables.cpp src/material/clearcoat.cpp)
        target_link_libraries(${gen} PRIVATE bolt_core_${T} OpenMP::OpenMP_CXX)
        bolt_precision(${gen} ${T})
        set(dir ${CMAKE_CURRENT_BINARY_DIR}/load_tables_${T})
        file(MAKE_DIRECTORY ${dir})
        add_custom_command(OUTPUT ${dir}/load_tables.inc
            COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1 $<TARGET_FILE:${gen}> ${dir}/load_tables.inc
            DEPENDS ${gen} VERBATIM)
        target_sources(bolt_material_${T} PRIVATE ${dir}/load_tables.inc)
        target_include_directories(bolt_material_${T} PRIVATE ${dir})
        target_compile_definitions(bolt_material_${T} PRIVATE BOLT_LOAD_TABLES)
    endforeach()
endif()
