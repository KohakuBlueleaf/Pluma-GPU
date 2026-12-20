// A cell's private acceleration: a bounding-volume tree over its pieces that do not lie
// in a face. It returns the same first piece as testing every piece in index order (the
// nearest t > 0 below a bound, ties to the lower index); a box only culls, never
// decides.
#pragma once

#include "bolt/xport/access.hpp"
#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/unified/triangle_export.hpp"

namespace bolt {

    class PieceTree {
        friend struct xport::Access;
    public:
        // The tree over pieces[i] for i in `members`, built once.
        PieceTree(const std::vector<Piece>& pieces, std::vector<int> members);

        // The member met first by o + t d with 0 < t < *t (strictly), skipping the
        // plane skip_plane: its index, or -1; *t becomes its distance.
        int nearest(const std::vector<Piece>& pieces, Vec3 o, Vec3 d, int skip_plane, Real* t) const;
        // The same skipping two planes (-1: none): a segment that starts on one surface
        // and ends on another meets neither; the member met has t_lo < t strictly (the
        // search past a surface that a line goes through).
        int nearest(const std::vector<Piece>& pieces, Vec3 o, Vec3 d, int skip_a, int skip_b, Real* t, Real t_lo = 0.0,
                    int candidate = -1) const;

        void export_to(TriangleExport* out) const;

        struct Node {
            Vec3 lo, hi;
            // A leaf holds members [first, first + count); an inner node has count 0
            // and its children at first and second.
            int first = 0, count = 0, second = 0;
        };
        // The tree as it is walked (node 0 the root; a leaf's members are members()[first, first + count)).
        const std::vector<Node>& nodes() const { return nodes_; }
        const std::vector<int>& members() const { return members_; }

    private:
        int build(const std::vector<Piece>& pieces, int begin, int end);

        std::vector<int> members_;
        std::vector<Node> nodes_;
    };

}  // namespace bolt
