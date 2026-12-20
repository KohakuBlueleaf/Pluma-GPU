# The GPU read: the container library and loader, the exporter (links the pinned CPU program) and the check.
# Build the pinned program first (README.md): build/reference holds its static libraries.
cmake_minimum_required(VERSION 3.24)
project(bolt_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)
# The V100 (70) unless the build asks for another card (-DCMAKE_CUDA_ARCHITECTURES=86 for an RTX 3090).
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70)
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# No product is fused into a sum on the device either (the pinned program is built with -ffp-contract=off).
string(APPEND CMAKE_CUDA_FLAGS " --fmad=false")

find_package(OpenMP REQUIRED)

set(OptiX_INSTALL_DIR "" CACHE PATH "the OptiX SDK (its include/ holds optix.h); needed by the walk")

add_library(bcu STATIC src/read/container.cpp src/read/loader.cu)
add_library(bcu_ptx OBJECT src/read/loader.cu)
set_property(TARGET bcu_ptx PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bcu_ptx PUBLIC ${CMAKE_SOURCE_DIR})
set(PTX_TARGETS bcu_ptx)
set(PTX_FILES $<TARGET_OBJECTS:bcu_ptx>)
if(OptiX_INSTALL_DIR)
    add_library(walk_ptx OBJECT src/read/programs/walk.cu)
    set_property(TARGET walk_ptx PROPERTY CUDA_PTX_COMPILATION ON)
    target_include_directories(walk_ptx PRIVATE ${CMAKE_SOURCE_DIR} ${OptiX_INSTALL_DIR}/include)
    list(APPEND PTX_TARGETS walk_ptx)
    list(APPEND PTX_FILES $<TARGET_OBJECTS:walk_ptx>)
endif()
# Single precision is the highest anywhere: the build fails on a double, an unsuffixed real literal or an f64 instruction.
add_custom_target(precision ALL
    COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/check_precision.py ${CMAKE_SOURCE_DIR}/src/read
            ${CMAKE_SOURCE_DIR}/export ${CMAKE_SOURCE_DIR}/tools
            --ptx ${PTX_FILES}
    DEPENDS ${PTX_TARGETS}
    COMMENT "Checking that single precision is the highest")
add_dependencies(bcu precision)
target_include_directories(bcu PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(bcu PUBLIC CUDA::cudart_static)
find_package(CUDAToolkit REQUIRED)

add_executable(check_bcu tools/check_bcu.cu)
target_link_libraries(check_bcu PRIVATE bcu)

# Our sources are built as the pinned program's are: a literal without a suffix is single, a promotion to double is a
# warning, no product is fused into a sum, and nothing may reassociate (no -ffast-math).
set(SINGLE_FLAGS -fsingle-precision-constant -ffp-contract=off -Wdouble-promotion)
if(CMAKE_CXX_FLAGS MATCHES "fast-math|Ofast|associative-math|reciprocal-math")
    message(FATAL_ERROR "the compensated sums need the compiler not to reassociate: ${CMAKE_CXX_FLAGS}")
endif()

# The exporter: the pinned program's libraries (single precision), in one link group.
set(REF ${CMAKE_SOURCE_DIR}/reference/cpp CACHE PATH "the pinned program's source")
set(REF_BUILD ${CMAKE_SOURCE_DIR}/build/reference CACHE PATH "the pinned program's build")
file(GLOB REF_LIBS ${REF_BUILD}/libbolt_*_fp32.a)
if(NOT REF_LIBS)
    message(FATAL_ERROR "build the pinned program first: no libbolt_*_fp32.a in ${REF_BUILD}")
endif()
# The libraries must be those of this source: a build made from another one (its objects hold other layouts of the headers the exporter includes) is refused, and
# every build of the exporter first brings the libraries up to date with reference/cpp (their own build is incremental).
# (a folder of stub libraries with no cache of its own, as on a machine that only reads, is not checked and is not rebuilt)
if(EXISTS ${REF_BUILD}/CMakeCache.txt)
    file(STRINGS ${REF_BUILD}/CMakeCache.txt REF_BUILD_HOME REGEX "^CMAKE_HOME_DIRECTORY:INTERNAL=")
    string(REGEX REPLACE "^CMAKE_HOME_DIRECTORY:INTERNAL=" "" REF_BUILD_HOME "${REF_BUILD_HOME}")
    get_filename_component(REF_REAL ${REF} REALPATH)
    get_filename_component(REF_BUILD_HOME_REAL "${REF_BUILD_HOME}" REALPATH)
    if(NOT REF_BUILD_HOME_REAL STREQUAL REF_REAL)
        message(FATAL_ERROR "REF_BUILD ${REF_BUILD} was made from ${REF_BUILD_HOME}, not from ${REF}")
    endif()
    add_custom_target(reference_libs COMMAND ${CMAKE_COMMAND} --build ${REF_BUILD} --target read_scene_fp32 --parallel 24 COMMENT "the pinned program's libraries up to date")
endif()
file(GLOB EXPORT_SOURCES ${CMAKE_SOURCE_DIR}/export/*.cpp)
add_executable(export_read ${EXPORT_SOURCES})
target_include_directories(export_read PRIVATE ${REF}/include ${REF}/src ${REF} ${CMAKE_SOURCE_DIR}/export)
target_compile_definitions(export_read PRIVATE BOLT_REAL=float BOLT_OUT_DIR="${CMAKE_SOURCE_DIR}/out")
target_link_libraries(export_read PRIVATE bcu -Wl,--start-group ${REF_LIBS} -Wl,--end-group OpenMP::OpenMP_CXX pthread)
if(TARGET reference_libs)
    add_dependencies(export_read reference_libs)
endif()
target_compile_options(export_read PRIVATE ${SINGLE_FLAGS})

# The checks of the single-precision rules (tests/test_single.cpp), built with the flags of the pinned libraries.
enable_testing()
add_executable(test_single tests/test_single.cpp)
target_include_directories(test_single PRIVATE ${REF}/include ${REF}/src)
target_compile_definitions(test_single PRIVATE BOLT_REAL=float)
target_compile_options(test_single PRIVATE ${SINGLE_FLAGS})
target_link_libraries(test_single PRIVATE -Wl,--start-group ${REF_LIBS} -Wl,--end-group OpenMP::OpenMP_CXX pthread)
add_test(NAME single COMMAND test_single)

# The GPU read: the camera's lines and the walk (src/read/programs/walk.cu, OptiX) through the cells' pieces.
if(OptiX_INSTALL_DIR)
    add_library(stages STATIC src/read/stages/paths.cu src/read/stages/spawn.cu src/read/stages/sort.cu src/read/stages/diffuse.cu src/read/stages/directional.cu src/read/stages/direct.cu src/read/stages/distance_levels.cu src/read/stages/calibrate.cu src/read/stages/beams.cu src/read/stages/needs.cu src/read/stages/gas_pieces.cu src/read/stages/charts.cu src/read/stages/camera_list.cu src/read/stages/shell.cu src/read/stages/png.cu)
    target_include_directories(stages PUBLIC ${CMAKE_SOURCE_DIR})

    add_executable(read_gpu src/read/host/read_gpu_main.cpp src/read/host/read_gpu.cpp src/read/host/scene_view.cpp src/read/host/cell_tree.cpp src/read/host/face_tables.cpp src/read/host/piece_keys.cpp src/read/host/optix_walk.cpp src/read/host/line_stats.cpp src/read/host/long_lines.cpp)
    target_include_directories(read_gpu PRIVATE ${CMAKE_SOURCE_DIR} ${OptiX_INSTALL_DIR}/include)
    target_compile_definitions(read_gpu PRIVATE "BCU_WALK_PTX=\"$<TARGET_OBJECTS:walk_ptx>\"")
    target_link_libraries(read_gpu PRIVATE stages bcu CUDA::cudart_static ${CMAKE_DL_LIBS})
    add_dependencies(read_gpu walk_ptx)
    target_compile_options(read_gpu PRIVATE ${SINGLE_FLAGS})
else()
    message(STATUS "OptiX_INSTALL_DIR is not set: read_gpu is not built")
endif()
