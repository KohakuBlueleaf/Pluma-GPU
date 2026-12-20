#include "bolt/unified/answer_export.hpp"
#include "bolt/frontend/triangles/piece_tree.hpp"

#include <algorithm>
#include <limits>

#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"

namespace bolt {

    namespace {

        constexpr int LEAF = 4;

        Vec3 min3(Vec3 a, Vec3 b) {
            return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
        }
        Vec3 max3(Vec3 a, Vec3 b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }

        // The entry distance of the ray into the box (inclusive), or infinity if it
        // misses.
        Real box_entry(Vec3 o, Vec3 inv, Vec3 lo, Vec3 hi) {
            Real t0 = -std::numeric_limits<Real>::infinity();
            Real t1 = std::numeric_limits<Real>::infinity();
            for (int a = 0; a < 3; ++a) {
                Real ta = (lo[a] - o[a]) * inv[a], tb = (hi[a] - o[a]) * inv[a];
                if (std::isnan(ta) || std::isnan(tb)) {
                    // A direction component of 0 with the origin on a slab plane: keep.
                    continue;
                }
                if (ta > tb) {
                    std::swap(ta, tb);
                }
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
            }
            return (t0 <= t1 && t1 >= 0.0) ? t0 : std::numeric_limits<Real>::infinity();
        }

    }  // namespace

    PieceTree::PieceTree(const std::vector<Piece>& pieces, std::vector<int> members) : members_(std::move(members)) {
        if (!members_.empty()) {
            nodes_.reserve(2 * members_.size());
            build(pieces, 0, static_cast<int>(members_.size()));
        }
    }

    int PieceTree::build(const std::vector<Piece>& pieces, int begin, int end) {
        const int index = static_cast<int>(nodes_.size());
        nodes_.push_back({});
        Vec3 lo = pieces[static_cast<std::size_t>(members_[begin])].p[0], hi = lo;
        Vec3 clo{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max()},
            chi{-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
                -std::numeric_limits<Real>::max()};
        for (int k = begin; k < end; ++k) {
            const Piece& pc = pieces[static_cast<std::size_t>(members_[k])];
            Vec3 c{};
            for (const Vec3& p : pc.p) {
                lo = min3(lo, p);
                hi = max3(hi, p);
                c = c + (1.0 / 3.0) * p;
            }
            clo = min3(clo, c);
            chi = max3(chi, c);
        }
        // The box widened (piece_tree_pad of its size): a cull must never decide a hit.
        const Real pad = numerics().piece_tree_pad * length(hi - lo);
        Node node;
        node.lo = lo - Vec3{pad, pad, pad};
        node.hi = hi + Vec3{pad, pad, pad};
        if (end - begin <= LEAF) {
            node.first = begin;
            node.count = end - begin;
            nodes_[static_cast<std::size_t>(index)] = node;
            return index;
        }
        // Split at the median centroid along the widest axis of the centroids.
        const Vec3 span = chi - clo;
        const int axis = span.x >= span.y && span.x >= span.z ? 0 : (span.y >= span.z ? 1 : 2);
        auto centre = [&](int i) {
            const Piece& pc = pieces[static_cast<std::size_t>(i)];
            return pc.p[0][axis] + pc.p[1][axis] + pc.p[2][axis];
        };
        const int mid = (begin + end) / 2;
        std::nth_element(members_.begin() + begin, members_.begin() + mid, members_.begin() + end, [&](int a, int b) {
            const Real ca = centre(a), cb = centre(b);
            return ca < cb || (ca == cb && a < b);
        });
        const int left = build(pieces, begin, mid);
        const int right = build(pieces, mid, end);
        node.first = left;
        node.second = right;
        node.count = 0;
        nodes_[static_cast<std::size_t>(index)] = node;
        return index;
    }

    int PieceTree::nearest(const std::vector<Piece>& pieces, Vec3 o, Vec3 d, int skip_plane, Real* t) const {
        return nearest(pieces, o, d, skip_plane, -1, t);
    }

    int PieceTree::nearest(const std::vector<Piece>& pieces, Vec3 o, Vec3 d, int skip_a, int skip_b, Real* t, Real t_lo,
                           int candidate) const {
        auto* q = query_counts();
        if (nodes_.empty()) {
            if (q) {
                ++q->cell_nearest.empty;
            }
            return -1;
        }
        if (q) {
            ++q->cell_nearest.traces;
        }
        const Vec3 inv{Real(1.0 / d.x), Real(1.0 / d.y), Real(1.0 / d.z)};
        const Real limit = *t;
        Real proposed = limit, bound = limit;
        if (candidate >= 0 && static_cast<std::size_t>(candidate) < pieces.size() && nodes_.size() > 1) {
            const Piece& pc = pieces[static_cast<std::size_t>(candidate)];
            if (pc.plane != skip_a && pc.plane != skip_b) {
                if (q) {
                    ++q->probes;
                    ++q->cell_nearest.tests;
                }
                Real depth;
                if (ray_triangle(o, d, pc.p, depth) && depth > t_lo && depth < limit) {
                    proposed = depth;
                    // A distant, tiny leaf can lose its entire spatial padding on rounding.
                    // Keep near ties in the traversal; compare the actual depths unmodified.
                    const Real scale = std::max({depth, std::abs(o.x), std::abs(o.y), std::abs(o.z)});
                    bound = depth + numerics().piece_tree_pad * scale;
                    if (q) {
                        ++q->bounds;
                    }
                }
            }
        } else {
            candidate = -1;
        }
        int hit = -1;
        int stack[128];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Node& n = nodes_[static_cast<std::size_t>(stack[--top])];
            if (q) {
                ++q->cell_nearest.nodes;
            }
            if (box_entry(o, inv, n.lo, n.hi) > std::min(*t, bound)) {
                continue;
            }
            if (n.count == 0) {
                stack[top++] = n.first;
                stack[top++] = n.second;
                continue;
            }
            for (int k = n.first; k < n.first + n.count; ++k) {
                const int i = members_[static_cast<std::size_t>(k)];
                const Piece& pc = pieces[static_cast<std::size_t>(i)];
                if (pc.plane == skip_a || pc.plane == skip_b) {
                    continue;
                }
                Real ti = proposed;
                if (i != candidate) {
                    if (q) {
                        ++q->cell_nearest.tests;
                    }
                    if (!ray_triangle(o, d, pc.p, ti)) {
                        continue;
                    }
                }
                if (ti > t_lo && (ti < *t || (ti == *t && i < hit))) {
                    *t = ti;
                    hit = i;
                }
            }
        }
        // The hint only shortens box tests. Never return a proposal not reached by the tree.
        if (*t > proposed) {
            if (q) {
                ++q->restarts;
            }
            *t = limit;
            return nearest(pieces, o, d, skip_a, skip_b, t, t_lo);
        }
        if (q && hit >= 0 && hit == candidate) {
            ++q->winners;
        }
        return hit;
    }

    void PieceTree::export_to(TriangleExport* out) const {
        out->nodes.clear();
        if (answer_detail::AnswerExport::current)
            out->nodes.reserve(nodes_.size());
        for (const Node& n : nodes_) {
            out->nodes.push_back({n.lo, n.hi, n.first, n.count, n.second});
        }
        out->members = members_;
    }

}  // namespace bolt
