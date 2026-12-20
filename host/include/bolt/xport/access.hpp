// The export access: a friend of the classes whose private data the GPU read's exporter copies (xport/views.hpp).
#pragma once
namespace bolt {
    namespace xport {
        struct Access;
        // Export only: set by the thread that makes the Field reader for its surface fits alone; the Reader then does not make the locators and
        // reconstructions of the cells (nothing of them is read from it).
        inline thread_local bool surface_only = false;
    }
}  // namespace bolt
