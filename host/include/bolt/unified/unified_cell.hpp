// The unified cell (docs/implementation.md 5.1): the one concrete type that every kind
// of cell produces and the back end consumes. The back end sees only this: abilities,
// placement, geometry and the operator.
#pragma once
#include <functional>

#include "bolt/unified/abilities.hpp"
#include "bolt/unified/callbacks.hpp"
#include "bolt/unified/declaration.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/field_part.hpp"
#include "bolt/unified/geometry.hpp"
#include "bolt/unified/ray_part.hpp"
#include "bolt/unified/source.hpp"

namespace bolt {
    namespace xport {
        struct CellView;
        struct EmptyV;
    }  // namespace xport


    struct UnifiedCell {
        // The short cuts it allows; may be empty.
        Abilities abilities;
        // The rigid placement of the cell's own frame in the world.
        Placement placement;
        // Its region and its own bins, in its own frame.
        CellGeometry geometry;
        // The operator on its entries; empty until `callbacks.express` has made it on
        // the entries the assembly gave (or the framework's builder has).
        FieldPart field;
        // The operator on lines; may be absent.
        RayPart rays;
        // Its emitters' light, both parts; may be absent.
        Source source;
        // Its private items, by name.
        Callbacks callbacks;
        // Which parts it gives, on what premise, at what cost.
        Declaration declaration;
        // Export only (xport/views.hpp): fills plain copies of the cell's private data; empty where the kind gives none.
        std::function<void(xport::CellView&)> describe;
        std::function<void(xport::EmptyV&)> describe_empty;
    };

}  // namespace bolt
