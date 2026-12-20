# The sources that make what the snapshot store recalls (bolt/core/snapshot.hpp): the loaded scene and its cells (the
# shared base, the unified type, the front end), the assembly with the empty space's table, the binding of the cells
# (the frame's entry and prepare_operators, which calls the cells' `express`), the keys of the read programs, and the
# build lists. The scope's own stages and the read are left out: changing them keeps a snapshot valid.
function(bolt_snapshot_sources out root)
    set(dirs core geometry io material scene unified frontend backend/assembly backend/interface backend/empty)
    set(globs "")
    foreach(d ${dirs})
        list(APPEND globs "${root}/include/bolt/${d}/*" "${root}/src/${d}/*")
    endforeach()
    # A file added later re-runs the configuration (and so the key) in a build; a script globs afresh anyway.
    set(watch CONFIGURE_DEPENDS)
    if(CMAKE_SCRIPT_MODE_FILE)
        set(watch "")
    endif()
    file(GLOB_RECURSE found LIST_DIRECTORIES false ${watch} ${globs})
    file(GLOB single LIST_DIRECTORIES false ${watch}
         "${root}/src/backend/*.hpp"
         "${root}/include/bolt/backend/frame/frame.hpp" "${root}/include/bolt/backend/frame/products.hpp"
         "${root}/include/bolt/backend/frame/stage.hpp" "${root}/src/backend/frame/frame.cpp"
         "${root}/include/bolt/backend/solve/operators.hpp" "${root}/src/backend/solve/operators.cpp"
         "${root}/apps/common/*" "${root}/CMakeLists.txt" "${root}/cmake/*.cmake")
    list(APPEND found ${single})
    list(SORT found)
    set(${out} ${found} PARENT_SCOPE)
endfunction()
