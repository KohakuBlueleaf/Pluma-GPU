cmake_minimum_required(VERSION 3.22)
project(bolt_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

find_package(OpenMP REQUIRED)
enable_testing()

option(BOLT_WITH_CUDA_SOLVE "Build the GPU loop of the solve (CUDA)" OFF)
option(BOLT_WITH_CUDA_KEPT "Build CUDA geometry for the kept relation" OFF)
option(BOLT_WITH_CUDA_READ "Build the GPU walks, connections and row sums of the read (CUDA)" OFF)
option(BOLT_WITH_CUDA_ASSEMBLY "Build the FP32 CUDA receiver overlap kernel" OFF)
option(BOLT_WITH_CUDA_ANSWER "Build the device form of the formula answers (CUDA)" OFF)
if(BOLT_WITH_CUDA_ANSWER OR BOLT_WITH_CUDA_ASSEMBLY OR BOLT_WITH_CUDA_SOLVE OR BOLT_WITH_CUDA_KEPT OR BOLT_WITH_CUDA_READ)
    # Select the default before enable_language fills in a compiler-dependent
    # value. Respect explicit lists (including 52) and CUDAARCHS for cross builds.
    # CMake 3.22/3.23 lack "native" and keep the CUDA compiler's default.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24 AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES
       AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# The one real type (docs/implementation.md 0.1) is the user's choice at start-up. Single
# precision is the type of use: every library is built from the same source with the
# suffix _fp32 (BOLT_REAL=float), every program NAME is built as NAME.fp32, and NAME
# itself is a launcher that reads --dtype=fp32|fp64 (default fp32) and runs the sibling.
# Double precision is for research only and is built only when asked for:
# -DBOLT_RESEARCH_FP64=ON adds the libraries with the suffix _fp64 (BOLT_REAL=double), the
# programs NAME.fp64, the property programs and the implementation checks (which are
# double-precision programs and run under ctest).
option(BOLT_RESEARCH_FP64 "Also build the double-precision programs, the property programs and the checks (research)" OFF)
option(BOLT_RASTER_CONSTRUCTION "Project construction queries in bundles where supported" OFF)
# Only the construction sites select a geometry implementation. The reader is independent.
set_property(SOURCE src/backend/empty/table.cpp src/backend/frame/frame.cpp
                    src/backend/lamp/lamp_side.cpp src/frontend/formula/formula_tau.cpp
             APPEND PROPERTY COMPILE_DEFINITIONS BOLT_RASTER_CONSTRUCTION=$<BOOL:${BOLT_RASTER_CONSTRUCTION}>)
set(BOLT_TYPES fp32)
if(BOLT_RESEARCH_FP64)
    list(APPEND BOLT_TYPES fp64)
endif()
set(BOLT_REAL_fp64 double)
set(BOLT_REAL_fp32 float)

# The programs that add up and fit pictures in double by intent (apps/common/accum.hpp).
set(BOLT_DOUBLE_APPS read_stats read_table read_bench)

set(BOLT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
# The device stages are the CUDA renderer's own tree (the folder src beside this one in the build's tree): their
# files are included from that tree's root ("src/<block>/<file>").
set(BOLT_CUDA_ROOT "${BOLT_ROOT}/.." CACHE PATH "the CUDA renderer's repository: its src/ holds the device stages")
set(BOLT_CUDA ${BOLT_CUDA_ROOT}/src)
include_directories(${BOLT_CUDA_ROOT})
include_directories(${BOLT_ROOT}/src)  # (the device stages name the CPU program's headers from its src folder)
include(cmake/bolt.cmake)

# The areas in dependency order. Each has its own build list, src/<area>/CMakeLists.txt,
# which names its module, its checks (checks/<area>/) and its programs (apps/<area>/):
# whoever adds a file, a check or a program to an area edits that area's list only. A
# list that does not exist yet is skipped.
# The front end: a kind of cell is a folder under src/frontend with its own list; a new
# kind is found here by its folder and adds no line to this file.
file(GLOB BOLT_KIND_LISTS RELATIVE ${BOLT_ROOT}/src CONFIGURE_DEPENDS
     ${BOLT_ROOT}/src/frontend/*/CMakeLists.txt)
list(SORT BOLT_KIND_LISTS)
set(BOLT_KINDS "")
foreach(kind_list ${BOLT_KIND_LISTS})
    get_filename_component(kind ${kind_list} DIRECTORY)
    list(APPEND BOLT_KINDS ${kind})
endforeach()
foreach(area
        core geometry io material scene unified   # the shared base
        ${BOLT_KINDS}                             # the front end: a kind of cell each
        backend/interface backend/empty backend/assembly backend/carry backend/channels
        backend/solve backend/lamp backend/read backend/frame   # the back end
        backend/pencil                            # a pencil of lines and its map
        pathtracer)                               # the reference path tracer and its store
    if(EXISTS ${BOLT_ROOT}/src/${area}/CMakeLists.txt)
        include(src/${area}/CMakeLists.txt)
    endif()
endforeach()
