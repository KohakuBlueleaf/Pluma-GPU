// The reconstruction of the field a look-up reads through (docs/implementation.md 7.1, formulation
// 9.3): the value at a line (a point of a face and a direction) is a convex combination of the
// values of the entries around it, the weights not negative, summing to one, continuous across
// the borders of pieces and of direction squares, and across the border of a part where the light is
// continuous, that is unless one side of it can never be lit (`set_dark`; without it never across a part:
// the pieces that share an edge on one face are the assembly's neighbours, `CellEntries::neighbours`,
// `CellEntries::across`).
//   in position   the pieces near the point: piece q has the weight psi_q = max(0, 1 - d_q / h_q)
//                 with d_q the distance of the point to q's polygons and h_q half the side of the
//                 square of the MEAN of q's area and the area of the piece the point is read in
//                 (symmetric across an edge between unequal pieces); the weights psi_q / sum psi (1 inside q away from
//                 its neighbours' reach, 1/2 and 1/2 on the border of two equal pieces);
//   in direction  the bilinear tent of the K x K squares in the square coordinates of the
//                 direction (a square's centre is its own, the edge of the domain holds its edge
//                 squares).
// The weights of an entry are the product of the two. A constant stays a constant. `weights` is the
// convex form (no value above the largest of the entries); `value` with EdgeMode::EXTRAPOLATED has linear
// precision with slopes limited monotone (below).
#pragma once

#include "bolt/xport/access.hpp"
#include <functional>
#include <utility>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    class Reconstruction {
        friend struct xport::Access;
    public:
        // An entry of the cell (its local number on the side asked) and its weight.
        struct Term {
            int local = 0;
            Real weight = 0.0;
        };

        // The geometry and the entries must outlive it.
        Reconstruction(const CellGeometry& geometry, const CellEntries& entries);

        // Joins the pieces of different parts across the part's border, side by side, where the
        // light is continuous there: unless one of the two pieces is DARK (nothing can ever put
        // light on it: `dark_in` / `dark_out` by piece, the in-entries' and the out-entries'; a
        // piece is dark when all its entries are). Without it the reconstruction never crosses a
        // part's border (the assembly's neighbours are of one part).
        void set_dark(const std::vector<char>& dark_in, const std::vector<char>& dark_out);

        // The square point in [0, 1]^2 of the direction w (any side of the face) in the face's
        // own squares.
        Vec2 square_point(int face, Vec3 w) const;

        // The convex combination, over the in-entries (`in`) or the out-entries, at the point
        // `st` (face coordinates) and the square point `sq` of the face of `piece`, around that
        // piece and its neighbours' neighbours.
        void weights(bool in, int piece, Vec2 st, Vec2 sq, std::vector<Term>* out) const;

        // The form of the reconstruction. EXTRAPOLATED (the default) is the one with linear precision:
        //   u(x) = sum_q phi_q(x) (u_q + g_q . (x - c_q)),   phi_q = psi_q / sum psi,
        // g_q the slope over q's neighbours of the same part in the face's two coordinates (per axis,
        // from the neighbours found along it: centred where both exist, one-sided where one is
        // missing, 0 where none: a part's edge; across parts unless one side is dark), LIMITED MONOTONE
        // (core/slope_limit.hpp, `monotone_scale`): the linear light about u_q over the reach of psi_q stays
        // within the range of u_q and its neighbours' values along the axis, so a plateau beside a jump has
        // slope 0, a jump is cut and a linear field is not limited; the axes together keep the light
        // non-negative: exact for every linear field, continuous, second order. In direction the
        // bilinear tent between the squares' centres has linear precision; at the hemisphere's edge it
        // continues linearly from the two nearest squares, limited the same way. HELD is the earlier
        // form (the convex weights alone, the nearest value at an edge), for comparison.
        enum class EdgeMode { HELD, EXTRAPOLATED };

        // The value at the reading line (face coordinates `st`, square point `sq`, around `piece`),
        // `at(local)` the radiance of an entry of the side asked (a channel each).
        Colour value(bool in, int piece, Vec2 st, Vec2 sq, EdgeMode edge, const std::function<Colour(int)>& at) const;

        // The line of the cell's point `from` (the reader) that stands for an in-entry: from
        // `from` along the centre of the entry's direction square, to the face of its piece; its
        // point is the nearest point of the piece to where that line meets the face's plane, its
        // direction (the entry's own square's centre where the line meets the piece itself) the
        // one from `from` to that point. Sets the face coordinates and the square point of the
        // line where it meets the face.
        void reading_line(int in_entry, Vec3 from, Vec2* st, Vec2* sq) const;

    private:
        std::vector<std::pair<int, Real>> position_weights(int side, int piece, Vec2 st) const;
        // The neighbours of each piece on a side (0 out, 1 in): those of its part, and across the
        // part's border where set_dark allows.
        void link(int side, const std::vector<char>* dark);
        // By piece: its centre (in lengths) and, along each of the face's two axes, the neighbour
        // on the lower and on the upper side (the longest shared edge; -1: none: the part ends) and
        // the distance of its centre.
        struct AxisInfo {
            int lo[2] = {-1, -1}, hi[2] = {-1, -1};
            Real d_lo[2] = {0, 0}, d_hi[2] = {0, 0};
            Vec2 centre{};
            // The piece's extent along the two axes (in lengths) and half the side of the square of its
            // area: the reach of its slope's excursion beyond its polygon (the weights' own reach uses the
            // mean of the two pieces' sizes, position_weights).
            Vec2 extent{};
            Real reach = 0.0;
        };
        std::vector<AxisInfo> axes_[2];
        std::vector<std::vector<EntryNeighbour>> link_[2];
        const CellGeometry& geometry_;
        const CellEntries& entries_;
    };

}  // namespace bolt
