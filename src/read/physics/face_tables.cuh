// The fine tables of a cell's faces (src/host/face_tables.cpp): a grid over the pieces that lie in a face, and a finer grid under the entry locator's, so a point is
// compared with the few pieces near it, in the order of the full list. The tables only choose which pieces are compared; every one that could hold the point is in
// its cell's list (the boxes are padded), so the answer is the full comparison's.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // A grid over one face's list: nu x nv cells over the box starting at (lo_x, lo_y) with `scale` cells to the unit; nu == 0: no grid (the list is short).
    // `first` is the grid's place in the offsets array. For the locator's rows, nu and nv are the refined counts (the coarse counts times `refine`).
    struct FaceGrid {
        float lo_x, lo_y, scale_x, scale_y;
        int nu, nv, first, refine;
    };

    // The cell of st in a grid of the in-face pieces: *begin..*end are places in the table's list (the pieces' places in inface.piece, in order). false: scan the
    // whole list (no grid, or a point that is not a number). A point outside the grid's box holds no piece: an empty range.
    BCU_FN bool in_face_candidates(const FaceGrid& g, const int* cell_first, float2 st, int* begin, int* end) {
        if (g.nu == 0) {
            return false;
        }
        const float x = (st.x - g.lo_x) * g.scale_x, y = (st.y - g.lo_y) * g.scale_y;
        if (x != x || y != y) {
            return false;
        }
        if (!(x >= 0.0f && x <= static_cast<float>(g.nu) && y >= 0.0f && y <= static_cast<float>(g.nv))) {
            *begin = *end = 0;
            return true;
        }
        const int ix = static_cast<int>(x), iy = static_cast<int>(y);
        const int iu = ix < g.nu ? ix : g.nu - 1, iv = iy < g.nv ? iy : g.nv - 1;
        const int cell = g.first + iu + g.nu * iv;
        *begin = cell_first[cell];
        *end = cell_first[cell + 1];
        return true;
    }

}  // namespace bcu
