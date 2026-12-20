// The geometric result before the cell applies coverage, volume or a surface law.
#pragma once

#include "bolt/core/vec.hpp"
#include "bolt/unified/triangle_export.hpp"

namespace bolt {

    // What a line met first inside the region.
    struct LineMeeting {
        // SURFACE: an owned surface (piece, the side met, the point); EXIT: it
        // leaves by a face (face, its coordinates, the point); ABSORBED: it met a
        // one-sided surface from behind or no face to leave by.
        enum class Kind { SURFACE, EXIT, ABSORBED };
        Kind kind = Kind::ABSORBED;
        // From the line's start.
        Real distance = 0.0;
        int piece = -1;
        bool back = false;
        int face = -1;
        Vec2 st;
        Vec3 point{};
        // Fine content (ray_part.hpp, Answer::Fine): the alpha-tested (MASK) surfaces the
        // line looked past at a point of coverage 0, and whether the surface met is one.
        int holes = 0;
        bool board = false;
    };


#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
    // A view of the cell's acceleration, exported once for batches of line queries.
    // All indices are local. A negative face means an interior triangle.
    struct TracePiece : ExportPiece {
        Vec3 normal;
        bool partial;
        Vec3 tangent, bitangent;
        int mirror = -1;
        Real plane_tolerance = -1;  // endpoint exclusion in the cell's segment visibility law
    };
    using TraceNode = ExportNode;
    struct TraceReceiver {
        virtual void piece(const TracePiece&) = 0;
        virtual void node(const TraceNode&) = 0;
        virtual void member(int) = 0;
    };
#endif
}  // namespace bolt
