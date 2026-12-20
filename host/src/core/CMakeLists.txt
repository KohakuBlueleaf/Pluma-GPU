# core: vectors, the frame of a plane, the direction squares, the numerics table.
foreach(T ${BOLT_TYPES})
    add_library(bolt_core_${T} STATIC ${BOLT_ROOT}/src/core/numerics.cpp ${BOLT_ROOT}/src/core/query_counts.cpp
                ${BOLT_ROOT}/src/core/snapshot.cpp)
    target_include_directories(bolt_core_${T} PUBLIC ${BOLT_ROOT}/include)
    target_compile_definitions(bolt_core_${T} PUBLIC BOLT_REAL=${BOLT_REAL_${T}})
    bolt_precision(bolt_core_${T} ${T})
endforeach()

