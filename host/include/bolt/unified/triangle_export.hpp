#pragma once

#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {

    // The plain-data export of a triangle cell's pieces and piece tree, shared by every device realisation that
    // meets lines in the cell (the formula answer batch, the kept walk): one layout, filled once by the cell.

    // A node of the piece tree: its box; a leaf holds members [first, first + count), an inner node has count 0 and
    // its children at first and second.
    struct ExportNode {
        Vec3 lo, hi;
        int first = 0, count = 0, second = 0;
    };

    // The geometry of one piece as a line meets it: its corners, their surface coordinates, its face's and plane's
    // indices and its sidedness.
    struct ExportPiece {
        Vec3 p[3];
        Vec2 st[3];
        int face = -1, plane = -1;
        bool two_sided = false, back_across = false;
    };

    // The tree and the pieces of one cell.
    struct TriangleExport {
        std::vector<ExportPiece> pieces;
        std::vector<ExportNode> nodes;
        std::vector<int> members;
    };

}  // namespace bolt
