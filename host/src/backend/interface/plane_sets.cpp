#include "plane_sets.hpp"
#include "../assembly/settings.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/numerics.hpp"

namespace bolt {

    // A set in the coordinates of plane `from` carried to those of plane `to` (the same
    // plane): an affine map, counter-clockwise again.
    ConvexSet carry(const ConvexSet& s, const PlaneCoords& from, const PlaneCoords& to) {
        ConvexSet out;
        out.reserve(s.size());
        for (const Polygon& p : s) {
            Polygon q;
            q.reserve(p.size());
            for (const Vec2 v : p) {
                q.push_back(to.coords(from.point(v)));
            }
            out.push_back(counter_clockwise(std::move(q)));
        }
        return out;
    }

    namespace {

        // Polygon p (counter-clockwise) and q (counter-clockwise) share the edge p[i] ->
        // p[i + 1] = q[j + 1] -> q[j] (each end within `tol` of the other's): the union as
        // one polygon with the collinear vertices left out, or empty if it is not convex.
        Polygon join(const Polygon& p, std::size_t i, const Polygon& q, std::size_t j, Real extent_of_union) {
            Polygon m;
            const std::size_t np = p.size(), nq = q.size();
            for (std::size_t k = 1; k <= np; ++k) {
                m.push_back(p[(i + k) % np]);
            }
            for (std::size_t k = 2; k < nq; ++k) {
                m.push_back(q[(j + k) % nq]);
            }
            const Real tol = numerics().canonical_collinear * extent_of_union;
            bool changed = true;
            while (changed && m.size() >= 3) {
                changed = false;
                for (std::size_t k = 0; k < m.size(); ++k) {
                    const Vec2 a = m[(k + m.size() - 1) % m.size()], b = m[k], c = m[(k + 1) % m.size()];
                    const Vec2 d = c - a;
                    const Real len = std::sqrt(dot(d, d));
                    if (!(len > 0.0)) {
                        return {};
                    }
                    // The signed distance of b from the line a -> c, positive on its left:
                    // a convex vertex of a counter-clockwise polygon lies on the right.
                    const Real side = cross(d, b - a) / len;
                    if (side > tol) {
                        return {};
                    }
                    if (side >= -tol) {
                        m.erase(m.begin() + static_cast<std::ptrdiff_t>(k));
                        changed = true;
                        break;
                    }
                }
            }
            return m.size() >= 3 ? m : Polygon{};
        }

    }  // namespace

    ConvexSet merge_convex(ConvexSet s) {
        // After a successful join at a, every earlier row has already
        // failed against all unchanged polygons. Only its pair with the
        // replacement at a can now succeed. Resume normal order at a.
        const bool fast = s.size() > 8 && assembly2::enabled();
        std::size_t changed = 0;
        bool merged = true;
        while (merged) {
            merged = false;
            for (std::size_t a = 0; a < s.size() && !merged; ++a) {
                Vec2 alo, ahi;
                bounds(s[a], alo, ahi);
                const bool revisit = fast && a < changed;
                const std::size_t end = revisit ? changed + 1 : s.size();
                for (std::size_t b = revisit ? changed : a + 1; b < end && !merged; ++b) {
                    Vec2 blo, bhi;
                    bounds(s[b], blo, bhi);
                    if (!boxes_overlap(alo, ahi, blo, bhi)) {
                        continue;
                    }
                    const Polygon& p = s[a];
                    const Polygon& q = s[b];
                    const Real ext = std::max(extent(p), extent(q));
                    const Real tol = numerics().canonical_vertex_merge * ext;
                    for (std::size_t i = 0; i < p.size() && !merged; ++i) {
                        const Vec2 pa = p[i], pb = p[(i + 1) % p.size()];
                        for (std::size_t j = 0; j < q.size(); ++j) {
                            const Vec2 qb = q[j], qa = q[(j + 1) % q.size()];
                            // q's edge runs qb -> qa: opposite to p's pa -> pb.
                            const Vec2 d1 = qa - pa, d2 = qb - pb;
                            if (dot(d1, d1) > tol * tol || dot(d2, d2) > tol * tol) {
                                continue;
                            }
                            Vec2 ulo{std::min(alo.x, blo.x), std::min(alo.y, blo.y)};
                            Vec2 uhi{std::max(ahi.x, bhi.x), std::max(ahi.y, bhi.y)};
                            const Real uext = std::max(uhi.x - ulo.x, uhi.y - ulo.y);
                            Polygon m = join(p, i, q, j, uext);
                            // A short edge of a close tessellation can masquerade
                            // as a shared edge. Joining is only an optimisation;
                            // do not fill a hole or erase a small contact with it.
                            if (m.empty() || std::fabs(area(m) - (area(p) + area(q))) >
                                                 numerics().piece_sliver * std::min(area(p), area(q))) {
                                continue;
                            }
                            s[a] = std::move(m);
                            s.erase(s.begin() + static_cast<std::ptrdiff_t>(b));
                            changed = a;
                            merged = true;
                            break;
                        }
                    }
                }
            }
        }
        return s;
    }

    void set_bounds(const ConvexSet& s, Vec2& lo, Vec2& hi) {
        lo = {INFINITY, INFINITY};
        hi = {-INFINITY, -INFINITY};
        for (const Polygon& p : s) {
            Vec2 a, b;
            bounds(p, a, b);
            lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
            hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
        }
    }

}  // namespace bolt
