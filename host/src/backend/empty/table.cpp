#include "../disabled_stage.hpp"
#include "bolt/backend/empty/table.hpp"
#include "coverage.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/snapshot.hpp"

#include "bolt/unified/ray_share.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <type_traits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

#include "../assembly/batch.hpp"
#include "../assembly/compare.hpp"
#include "../assembly/probes.hpp"
#include "../assembly/prepare.hpp"
#include "../assembly/table_rows.hpp"

namespace bolt {

    namespace {

        // An affine function of the emitting plane's (s, t): value + grad . (st - at).
        struct Affine {
            Real value = 0.0;
            Vec2 grad;
            Vec2 at;
            Real operator()(Vec2 st) const { return value + dot(grad, st - at); }
        };

        // The half-plane f >= 0; `always` / `never` when f is constant.
        struct Side {
            bool always = false, never = false;
            HalfPlane h;
        };

        Side positive(const Affine& f) {
            const Real g2 = dot(f.grad, f.grad);
            if (g2 == 0.0) {
                return {f.value > 0.0, f.value <= 0.0, {}};
            }
            return {false, false, {f.grad, f.at - (f.value / g2) * f.grad}};
        }

        // The polygon cut by the half-planes `hs` and then by `extra` (when not null): the
        // part inside all, and the convex pieces of the rest (each outside one half-plane
        // and inside those before it). A half-plane that holds the whole polygon or none of
        // it cuts nothing and copies nothing.
        void split(const Polygon& p, const std::vector<HalfPlane>& hs, const HalfPlane* extra, Polygon& inside,
                   std::vector<Polygon>& outside) {
            Polygon rest = p;
            bool tidied = false;
            const std::size_t count = hs.size() + (extra != nullptr ? 1 : 0);
            for (std::size_t k = 0; k < count; ++k) {
                const HalfPlane& h = k < hs.size() ? hs[k] : *extra;
                Real lo = INFINITY, hi = -INFINITY;
                for (const Vec2 v : rest) {
                    const Real f = h.value(v);
                    lo = std::min(lo, f);
                    hi = std::max(hi, f);
                }
                if (lo >= 0.0) {
                    if (!tidied) {
                        rest = tidy(std::move(rest));
                        tidied = true;
                        if (rest.empty()) {
                            break;
                        }
                    }
                    continue;
                }
                if (hi < 0.0) {
                    Polygon out = tidy(std::move(rest));
                    if (signed_area(out) > 0.0) {
                        outside.push_back(std::move(out));
                    }
                    rest.clear();
                    break;
                }
                Polygon out = clip(rest, h.flipped());
                if (signed_area(out) > 0.0) {
                    outside.push_back(std::move(out));
                }
                rest = clip(rest, h);
                tidied = true;
                if (rest.empty()) {
                    break;
                }
            }
            inside = signed_area(rest) > 0.0 ? std::move(rest) : Polygon{};
        }

        // Sums by key: the values are appended and summed by key at the end (ascending
        // key; each key's values in the order they were added), with no node a value.
        struct Sums {
            std::vector<std::pair<int, Real>> items;
            void add(int key, Real value) { items.emplace_back(key, value); }
            std::vector<std::pair<int, Real>> done() {
                std::stable_sort(
                    items.begin(), items.end(),
                    [](const std::pair<int, Real>& x, const std::pair<int, Real>& y) { return x.first < y.first; });
                std::vector<std::pair<int, Real>> out;
                for (std::size_t i = 0; i < items.size();) {
                    const int key = items[i].first;
                    Real sum = items[i].second;
                    for (++i; i < items.size() && items[i].first == key; ++i) {
                        sum += items[i].second;
                    }
                    out.emplace_back(key, sum);
                }
                return out;
            }
        };

        // Sums by key of N values (the table's value and its moments).
        template <std::size_t N> struct SumsN {
            std::vector<std::pair<int, std::array<Real, N>>> items;
            void add(int key, const std::array<Real, N>& v) { items.emplace_back(key, v); }
            std::vector<std::pair<int, std::array<Real, N>>> done() {
                std::stable_sort(items.begin(), items.end(),
                                 [](const auto& x, const auto& y) { return x.first < y.first; });
                std::vector<std::pair<int, std::array<Real, N>>> out;
                for (std::size_t i = 0; i < items.size();) {
                    const int key = items[i].first;
                    std::array<Real, N> sum = items[i].second;
                    for (++i; i < items.size() && items[i].first == key; ++i) {
                        for (std::size_t a = 0; a < N; ++a) {
                            sum[a] += items[i].second[a];
                        }
                    }
                    out.emplace_back(key, sum);
                }
                return out;
            }
        };

        // The area and area centroid of a polygon (any winding: the centroid is the same).
        Real polygon_area_centroid(const Polygon& p, Vec2* centroid) {
            Real twice = 0.0;
            Vec2 m{0.0, 0.0};
            for (std::size_t i = 0; i < p.size(); ++i) {
                const Vec2 u = p[i], v = p[(i + 1) % p.size()];
                const Real cr = u.x * v.y - v.x * u.y;
                twice += cr;
                m = m + cr * (u + v);
            }
            if (twice == 0.0) {
                *centroid = p.empty() ? Vec2{0.0, 0.0} : p[0];
                return 0.0;
            }
            *centroid = (1.0 / (3.0 * twice)) * m;
            return std::abs(0.5 * twice);
        }

        // A cut at an existing endpoint must reproduce that endpoint exactly.
        // Evaluating a + (b - a) can instead move b across a second face,
        // turning a tangent into a self-intersection. Use the nearer endpoint
        // in both the area and moment walks, independent of cover retention.
        Vec2 overlap_crossing(Vec2 a, Vec2 b, Real fa, Real fb, Vec2 u, Vec2 v) {
            if (fa == 0)
                return a;
            if (fb == 0)
                return b;
            Vec2 cut = std::abs(fb) < std::abs(fa) ? b + (fb / (fb - fa)) * (a - b) : a + (fa / (fa - fb)) * (b - a);
            // An axis-aligned edge fixes one coordinate exactly. Interpolating
            // it can create a spurious strip outside the receiving piece.
            if (u.x == v.x)
                cut.x = u.x;
            if (u.y == v.y)
                cut.y = u.y;
            return cut;
        }

        // The area and centroid of the convex `there` clipped by the convex counter-clockwise
        // `poly` (Sutherland-Hodgman, as overlap_area).
        Real overlap_centroid(const Polygon& there, const Polygon& poly, Vec2* centroid, Polygon* clipped) {
            Polygon from(there.begin(), there.end()), into;
            const std::size_t n = poly.size();
            for (std::size_t i = 0; i < n && from.size() >= 3; ++i) {
                const HalfPlane h = left_of(poly[i], poly[(i + 1) % n]);
                into.clear();
                const std::size_t m = from.size();
                for (std::size_t k = 0; k < m; ++k) {
                    const Vec2 a = from[k], b = from[(k + 1) % m];
                    const Real fa = h.value(a), fb = h.value(b);
                    if (fa >= 0.0) {
                        into.push_back(a);
                    }
                    if ((fa >= 0.0) != (fb >= 0.0)) {
                        into.push_back(overlap_crossing(a, b, fa, fb, poly[i], poly[(i + 1) % n]));
                    }
                }
                std::swap(from, into);
            }
            if (from.size() < 3) {
                *centroid = {0.0, 0.0};
                return 0.0;
            }
            // The overlap may be tiny compared with its distance from the face
            // origin. Use the same local origin as signed_area to retain its moment.
            if (clipped)
                *clipped = from;
            const Vec2 origin = from.front();
            for (Vec2& q : from)
                q = q - origin;
            const Real a = polygon_area_centroid(from, centroid);
            *centroid = *centroid + origin;
            return a;
        }

        // The area of the convex `there` inside the convex counter-clockwise `poly`: with no
        // clipping when every vertex of `there` lies inside all of poly's edges (it is
        // `there`'s own area) or all lie outside one (none); otherwise the intersection.
        Real overlap_area(const Polygon& there, Real there_area, const Polygon& poly) {
            bool cuts = false;
            const std::size_t n = poly.size();
            for (std::size_t i = 0; i < n; ++i) {
                const HalfPlane h = left_of(poly[i], poly[(i + 1) % n]);
                Real lo = INFINITY, hi = -INFINITY;
                for (const Vec2 v : there) {
                    const Real f = h.value(v);
                    lo = std::min(lo, f);
                    hi = std::max(hi, f);
                }
                if (hi < 0.0) {
                    return 0.0;
                }
                cuts = cuts || lo < 0.0;
            }
            if (!cuts) {
                return there_area;
            }
            // `there` clipped by each edge in turn (Sutherland-Hodgman) in two buffers kept
            // by the thread: the same polygon as intersect_convex without its copies.
            static thread_local Polygon from, into;
            from.assign(there.begin(), there.end());
            for (std::size_t i = 0; i < n && from.size() >= 3; ++i) {
                const HalfPlane h = left_of(poly[i], poly[(i + 1) % n]);
                into.clear();
                const std::size_t m = from.size();
                for (std::size_t k = 0; k < m; ++k) {
                    const Vec2 a = from[k], b = from[(k + 1) % m];
                    const Real fa = h.value(a), fb = h.value(b);
                    if (fa >= 0.0) {
                        into.push_back(a);
                    }
                    if ((fa >= 0.0) != (fb >= 0.0)) {
                        into.push_back(overlap_crossing(a, b, fa, fb, poly[i], poly[(i + 1) % n]));
                    }
                }
                std::swap(from, into);
            }
            return from.size() >= 3 ? std::max<Real>(0.0, signed_area(from)) : 0.0;
        }

        struct Receiver {
            int cell, face;
            Polygon shadow;  // the face projected along d onto the emitting plane
            Vec2 lo, hi;     // the shadow's bounding box
            Affine depth;    // distance along d from the emitting plane to the face's plane
        };

        struct Fragment {
            Polygon poly;
            int owner;  // receiver index, or -1: meets nothing yet
        };

        bool overlap(const Polygon& a, Vec2 lo, Vec2 hi) {
            Vec2 alo, ahi;
            bounds(a, alo, ahi);
            return alo.x <= hi.x && lo.x <= ahi.x && alo.y <= hi.y && lo.y <= ahi.y;
        }

        // The face (region, face) a line from `x` along `w` first enters among the regions
        // `regions` (a convex region: the last of its entering planes before the first of its
        // leaving planes), as region * 64 + face; -1 when it meets none.
        int first_face(const Interface& itf, const ReceiverIndex& index, const std::vector<int>& regions, Vec3 x,
                       Vec3 w) {
            int best = -1;
            Real best_t = INFINITY;
            auto* q = query_counts();
            if (q) {
                ++q->first_face.traces;
            }
            for (const int r : regions) {
                if (q) {
                    ++q->first_face.nodes;
                }
                if (!index.ray_meets_box(r, x, w)) {
                    continue;
                }
                Real t_in = 0.0, t_out = INFINITY;
                int in_face = -1;
                bool miss = false;
                for (int f = 0; f < itf.face_count(r) && !miss; ++f) {
                    if (q) {
                        ++q->first_face.tests;
                    }
                    const Region::Plane pl = itf.regions[r].plane(f);
                    const Real dn = dot(w, pl.normal);
                    const Real h = dot(pl.point - x, pl.normal);
                    // A line within strata_plane_reach of a plane's direction runs along it:
                    // it is inside the plane's half-space unless it lies outside it by more
                    // than that fraction of its distance (a line IN the plane, as the rim's
                    // edge lies in the sending plane, is inside: rounding decides nothing).
                    if (std::fabs(dn) <= numerics().strata_plane_reach) {
                        miss = h < -numerics().strata_plane_reach * length(pl.point - x);
                    } else if (dn < 0.0) {
                        if (h / dn > t_in) {
                            t_in = h / dn;
                            in_face = f;
                        }
                    } else {
                        t_out = std::min(t_out, h / dn);
                    }
                }
                if (!miss && in_face >= 0 && t_in < t_out && t_in < best_t) {
                    best_t = t_in;
                    best = r * 64 + in_face;
                }
            }
            return best;
        }

    }  // namespace

    ReceiverIndex::ReceiverIndex(const Interface& itf) {
        for (const PositionPiece& p : itf.pieces) {
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& poly : p.polygons) {
                Vec2 a, b;
                bounds(poly, a, b);
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
            }
            piece_lo_.push_back(lo);
            piece_hi_.push_back(hi);
        }
        for (const Region& reg : itf.regions) {
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
            for (int f = 0; f < reg.face_count(); ++f) {
                for (const Vec3 p : reg.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            const Real w = numerics().receiver_tree_pad * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
            lo_.push_back(lo - Vec3{w, w, w});
            hi_.push_back(hi + Vec3{w, w, w});
        }
    }

    bool ReceiverIndex::covers_tile(int r, Vec3 x, int tile) const {
        // In the signed frame the speed v on each axis is in [0, 1/2] or [1/2, 1].
        // Bound the same rounded slab divisions as ray_meets_box by monotonicity.
        // A stationary axis can pass only when a <= 0 <= b; then impose no bound.
        Real enter = 0, leave = INFINITY;
        for (int axis = 0; axis < 3; ++axis) {
            const bool negative = tile & (1 << axis);
            const bool fast = tile & (8 << axis);
            const Real a = negative ? x[axis] - hi_[r][axis] : lo_[r][axis] - x[axis];
            const Real b = negative ? x[axis] - lo_[r][axis] : hi_[r][axis] - x[axis];
            if (b < 0) {
                return false;
            }
            enter = std::max(enter, fast ? a : 2 * a);
            if (fast) {
                leave = std::min(leave, 2 * b);
            }
            if (enter > leave) {
                return false;
            }
        }
        return true;
    }

    bool ReceiverIndex::ray_meets_box(int r, Vec3 x, Vec3 w) const {
        Real t0 = 0.0, t1 = INFINITY;
        for (int axis = 0; axis < 3; ++axis) {
            if (w[axis] == 0.0) {
                if (x[axis] < lo_[r][axis] || x[axis] > hi_[r][axis]) {
                    return false;
                }
                continue;
            }
            Real a = (lo_[r][axis] - x[axis]) / w[axis];
            Real b = (hi_[r][axis] - x[axis]) / w[axis];
            if (a > b) {
                std::swap(a, b);
            }
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1) {
                return false;
            }
        }
        return true;
    }

    Landing land(const Interface& itf, int piece_id, Vec3 d) {
        std::vector<FaceRef> faces;
        BundleReach(itf).of(piece_id).direction(d, &faces);
        return land(itf, ReceiverIndex(itf), faces, piece_id, d);
    }

    Landing land(const Interface& itf, const ReceiverIndex& index, const std::vector<FaceRef>& faces, int piece_id,
                 Vec3 d, const Vec2* medians, bool retain_cover) {
        Landing out;
        const PositionPiece& piece = itf.pieces[piece_id];
        const PlaneCoords pe = itf.plane(piece.cell, piece.face);
        const Vec3 ne = itf.regions[piece.cell].face(piece.face).normal;
        const Real dne = dot(d, ne);
        const Real piece_area = area(piece.polygons);
        Vec2 plo, phi;
        {
            plo = {INFINITY, INFINITY};
            phi = {-INFINITY, -INFINITY};
            for (const Polygon& p : piece.polygons) {
                Vec2 a, b;
                bounds(p, a, b);
                plo = {std::min(plo.x, a.x), std::min(plo.y, a.y)};
                phi = {std::max(phi.x, b.x), std::max(phi.y, b.y)};
            }
        }
        const Vec2 at = piece.polygons[0][0];
        const Vec3 at3 = pe.point(at);
        // The receivers: every face of the list that d enters (the list is the bundle's
        // reach, in increasing (cell, face)).
        static thread_local std::vector<Receiver> rec;
        rec.clear();
        for (const FaceRef& fref : faces) {
            const int c = fref.cell, f = fref.face;
            {
                out.faces_tested += 1;
                const RegionFace rf = itf.regions[c].face(f);
                const Real dn = dot(d, rf.normal);
                if (!(dn < 0.0)) {
                    continue;
                }
                // The receiving face's polygon (a box's face: its rectangle's corners)
                // carried along d onto the emitting plane.
                static thread_local Polygon shadow;
                shadow.clear();
                Real ahead = -INFINITY;
                auto carry_corner = [&](Vec3 x) {
                    const Real back = dot(x - at3, ne) / dne;
                    ahead = std::max(ahead, back);
                    shadow.push_back(pe.coords(x - back * d));
                };
                if (itf.regions[c].is_box()) {
                    for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                        carry_corner(rf.point(st));
                    }
                } else {
                    for (const Vec3 x : itf.regions[c].polygon(f)) {
                        carry_corner(x);
                    }
                }
                // The face lies wholly at or behind the emitting plane along d: its depth is
                // not above 0 anywhere on its shadow.
                if (!(ahead > 0.0)) {
                    continue;
                }
                if (signed_area(shadow) < 0.0) {
                    std::reverse(shadow.begin(), shadow.end());
                }
                if (!overlap(shadow, plo, phi)) {
                    continue;
                }
                // depth(st) = (origin_r - Y(st)) . n_r / (d . n_r)
                Affine depth;
                depth.at = at;
                depth.value = dot(rf.origin - at3, rf.normal) / dn;
                depth.grad = {-dot(pe.eu, rf.normal) / dn, -dot(pe.ev, rf.normal) / dn};
                const Side front = positive(depth);
                if (front.never) {
                    continue;
                }
                Vec2 lo, hi;
                bounds(shadow, lo, hi);
                rec.push_back({c, f, shadow, lo, hi, depth});
            }
        }
        // The partition: each receiver takes the fragments' parts inside its shadow, in front
        // of the emitting plane and nearer than their present owner (cut along the line where
        // the two planes meet), whatever the order of the receivers.
        static thread_local std::vector<Fragment> frags, next;
        frags.clear();
        for (const Polygon& p : piece.polygons) {
            frags.push_back({p, -1});
        }
        for (int r = 0; r < static_cast<int>(rec.size()); ++r) {
            const Receiver& rv = rec[r];
            std::vector<HalfPlane> base;
            for (size_t i = 0; i < rv.shadow.size(); ++i) {
                base.push_back(left_of(rv.shadow[i], rv.shadow[(i + 1) % rv.shadow.size()]));
            }
            const Side front = positive(rv.depth);
            if (!front.always) {
                base.push_back(front.h);
            }
            next.clear();
            for (Fragment& fr : frags) {
                if (!overlap(fr.poly, rv.lo, rv.hi)) {
                    next.push_back(std::move(fr));
                    continue;
                }
                HalfPlane nearer_plane;
                bool nearer_cut = false;
                bool skip = false;
                if (fr.owner >= 0) {
                    const Affine& o = rec[fr.owner].depth;
                    Affine nearer;  // depth_owner - depth_r > 0
                    nearer.at = at;
                    nearer.value = o.value - rv.depth.value;
                    nearer.grad = o.grad - rv.depth.grad;
                    const Side s = positive(nearer);
                    if (s.never) {
                        skip = true;
                    } else if (!s.always) {
                        // The fragment is convex: where this receiver is nearer than the
                        // owner nowhere at its vertices, it is nearer nowhere in it.
                        bool nearer_somewhere = false;
                        for (const Vec2 v : fr.poly) {
                            nearer_somewhere = nearer_somewhere || nearer(v) > 0.0;
                        }
                        if (nearer_somewhere) {
                            nearer_plane = s.h;
                            nearer_cut = true;
                        } else {
                            skip = true;
                        }
                    }
                }
                if (skip) {
                    next.push_back(std::move(fr));
                    continue;
                }
                Polygon inside;
                std::vector<Polygon> outside;
                out.splits += 1;
                split(fr.poly, base, nearer_cut ? &nearer_plane : nullptr, inside, outside);
                out.splits_idle += inside.empty() ? 1 : 0;
                for (Polygon& o : outside) {
                    next.push_back({std::move(o), fr.owner});
                }
                if (!inside.empty()) {
                    next.push_back({std::move(inside), r});
                }
            }
            std::swap(frags, next);
        }
        out.receivers = static_cast<long>(rec.size());
        {
            std::vector<char> took(rec.size(), 0);
            for (const Fragment& fr : frags) {
                if (fr.owner >= 0) {
                    took[fr.owner] = 1;
                }
            }
            for (const char t : took) {
                out.receivers_idle += t ? 0 : 1;
            }
        }
        // The piece's area centroid in its face's (s, t): the origin of the moments.
        Vec2 cs{0.0, 0.0};
        {
            Real weight = 0.0;
            for (const Polygon& poly : piece.polygons) {
                Vec2 c;
                const Real a = polygon_area_centroid(poly, &c);
                cs = cs + a * c;
                weight += a;
            }
            if (weight > 0.0) {
                cs = (1.0 / weight) * cs;
            }
        }
        // Each owned fragment carried to its receiving face and divided by its pieces.
        if (medians) {
            // Each fragment's share of each quarter, by the face it lands on.
            std::vector<Landing::Class>& classes = out.classes;
            for (const Fragment& fr : frags) {
                const int face = fr.owner < 0 ? -1 : itf.face_index(rec[fr.owner].cell, rec[fr.owner].face);
                std::size_t at = 0;
                while (at < classes.size() && classes[at].face != face) {
                    ++at;
                }
                if (at == classes.size()) {
                    classes.push_back({face, {}});
                }
                for (int k = 0; k < 4; ++k) {
                    classes[at].share[static_cast<std::size_t>(k)] += quarter_area(fr.poly, *medians, k) / piece_area;
                }
            }
        }
        SumsN<3> shares;
        std::vector<std::vector<std::pair<int, Real>>> squares_of(rec.size());
        std::vector<char> squares_made(rec.size(), 0);
        for (const Fragment& fr : frags) {
            const Real share = area(fr.poly) / piece_area;
            Vec2 cfrag;
            polygon_area_centroid(fr.poly, &cfrag);
            const Vec2 frag_moment = share * (cfrag - cs);
            if (fr.owner < 0) {
                out.sink += share;
                out.sink_pos[0] += frag_moment.x;
                out.sink_pos[1] += frag_moment.y;
                continue;
            }
            // A fragment under 1e-12 of the piece is a rounding sliver of a shadow's edge
            // (as a piece): it stays in `lost`.
            if (share < numerics().landing_fragment_sliver) {
                out.lost += share;
                out.lost_pos[0] += frag_moment.x;
                out.lost_pos[1] += frag_moment.y;
                continue;
            }
            const Receiver& rv = rec[fr.owner];
            {
                Real mean_depth = 0.0;
                for (const Vec2 st : fr.poly) {
                    mean_depth += rv.depth(st);
                }
                mean_depth /= static_cast<Real>(fr.poly.size());
                out.landed_mass += share;
                out.depth_mass += share * mean_depth;
            }
            const PlaneCoords pr = itf.plane(rv.cell, rv.face);
            Polygon there;
            for (const Vec2 st : fr.poly) {
                there.push_back(pr.coords(pe.point(st) + rv.depth(st) * d));
            }
            // The affine map of the projection from the fragment's (s, t) to the receiving face's,
            // by the fragment's first vertex and the two vertices that span the most area with it:
            // `back` maps a point of the footprint to its preimage in the fragment.
            const Vec2 x0 = fr.poly[0], y0 = there[0];
            std::size_t ia = 1, ib = 2;
            Real best = 0.0;
            for (std::size_t i = 1; i < fr.poly.size(); ++i) {
                for (std::size_t j = i + 1; j < fr.poly.size(); ++j) {
                    const Vec2 u = fr.poly[i] - x0, v = fr.poly[j] - x0;
                    const Real cr = std::abs(u.x * v.y - u.y * v.x);
                    if (cr > best) {
                        best = cr;
                        ia = i;
                        ib = j;
                    }
                }
            }
            const Vec2 xu = fr.poly[ia] - x0, xv = fr.poly[ib] - x0;
            const Vec2 yu = there[ia] - y0, yv = there[ib] - y0;
            const Real det_y = yu.x * yv.y - yu.y * yv.x;
            there = counter_clockwise(std::move(there));
            const Real there_area = area(there);
            if (there_area <= 0.0 || !(best > 0.0) || det_y == 0.0) {
                out.lost += share;
                out.lost_pos[0] += frag_moment.x;
                out.lost_pos[1] += frag_moment.y;
                continue;
            }
            const auto back = [&](Vec2 y) {
                const Vec2 q = y - y0;
                const Real a = (q.x * yv.y - q.y * yv.x) / det_y, b = (yu.x * q.y - yu.y * q.x) / det_y;
                return x0 + a * xu + b * xv;
            };
            Vec2 landed_moment{0.0, 0.0};
            Vec2 lo, hi;
            bounds(there, lo, hi);
            const int fi = itf.face_index(rv.cell, rv.face);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            const int u0 = interval_of(lo.x, nu), u1 = interval_of(hi.x, nu);
            const int v0 = interval_of(lo.y, nv), v1 = interval_of(hi.y, nv);
            Real landed = 0.0;
            const auto& grid = itf.grid[fi];
            // The squares of the receiving face that d falls in (once a receiver).
            if (!squares_made[fr.owner]) {
                squares_of[fr.owner] = squares_holding(itf.regions[rv.cell].frame(rv.face), d, itf.K_of(rv.cell));
                squares_made[fr.owner] = 1;
            }
            const std::vector<std::pair<int, Real>>& squares = squares_of[fr.owner];
            for (int iv = v0; iv <= v1; ++iv) {
                for (int iu = u0; iu <= u1; ++iu) {
                    for (const int pid : grid[iu + nu * iv]) {
                        // A piece whose bounding box misses the fragment's cannot meet it.
                        const Vec2 qlo = index.piece_lo(pid), qhi = index.piece_hi(pid);
                        if (qlo.x > hi.x || lo.x > qhi.x || qlo.y > hi.y || lo.y > qhi.y) {
                            continue;
                        }
                        out.piece_tests += 1;
                        const PositionPiece& rp = itf.pieces[pid];
                        const Part& part = itf.parts[rp.part];
                        if (part.shared) {
                            continue;
                        }
                        Real a = 0.0, own = 0.0;
                        const auto first_overlap = out.overlaps.size();
                        Vec2 ov_moment{0.0, 0.0};
                        for (const Polygon& poly : rp.polygons) {
                            const Real part_a = overlap_area(there, there_area, poly);
                            a += part_a;
                            own += area(poly);
                            if (part_a > 0.0) {
                                Vec2 cov;
                                Polygon clipped;
                                overlap_centroid(there, poly, &cov, retain_cover ? &clipped : nullptr);
                                if (retain_cover) {
                                    out.overlaps.push_back({pid, share * (part_a / there_area), std::move(clipped)});
                                }
                                ov_moment = ov_moment + part_a * back(cov);
                            }
                        }
                        // Under 1e-12 of the smaller of the two: they touch along an edge,
                        // a rounding sliver (as a piece); it stays in `lost`.
                        if (a <= numerics().landing_touch_overlap * std::min(own, there_area)) {
                            if (retain_cover)
                                out.overlaps.resize(first_overlap);
                            continue;
                        }
                        landed += a;
                        // The moment of the part of the piece whose lines land here: its fraction
                        // of the piece times (its centroid - the piece's centroid).
                        const Real fraction = share * (a / there_area);
                        const Vec2 offset = (1.0 / a) * ov_moment - cs;
                        landed_moment = landed_moment + fraction * offset;
                        for (const auto& [square, w] : squares) {
                            shares.add(itf.entry(pid, SIDE_IN, square),
                                       {w * fraction, w * fraction * offset.x, w * fraction * offset.y});
                        }
                    }
                }
            }
            out.lost += share * (1.0 - landed / there_area);
            out.lost_pos[0] += frag_moment.x - landed_moment.x;
            out.lost_pos[1] += frag_moment.y - landed_moment.y;
        }
        for (const auto& [e, sum] : shares.done()) {
            out.entries.push_back(e);
            out.shares.push_back(sum[0]);
            out.pos.push_back({sum[1], sum[2]});
        }
        return out;
    }

    namespace {

        // A rectangle of the direction square, [x0, x1] x [y0, y1], and its share of a
        // node's part.
        struct Rect {
            Real x0, x1, y0, y1, share;
        };

        // The directions of a rectangle [x0, x1] x [y0, y1] of the square's own coordinates,
        // which lies in one quadrant of the disc coordinates a = 2x - 1, b = 2y - 1, cut by a
        // band of rho = max(|a|, |b|). In |a|, |b| the concentric map is uniform and rho is
        // the radial coordinate, so the measure with rho <= r is
        // A(r) = clamp(r - a_lo) clamp(r - b_lo) (each clamped to its side), a band's part is
        // an L of two rectangles, and its mean d_n = sqrt(1 - rho^2) is the integral of
        // sqrt(1 - r^2) against A'(r), linear between the sides' ends.
        class RectMeasure {
        public:
            RectMeasure(Real x0, Real x1, Real y0, Real y1) {
                const Real a0 = 2 * x0 - 1, a1 = 2 * x1 - 1;
                const Real b0 = 2 * y0 - 1, b1 = 2 * y1 - 1;
                sa_ = a0 + a1 < 0 ? -1.0 : 1.0;
                sb_ = b0 + b1 < 0 ? -1.0 : 1.0;
                alo_ = std::min(std::fabs(a0), std::fabs(a1));
                ahi_ = std::max(std::fabs(a0), std::fabs(a1));
                blo_ = std::min(std::fabs(b0), std::fabs(b1));
                bhi_ = std::max(std::fabs(b0), std::fabs(b1));
                wa_ = ahi_ - alo_;
                wb_ = bhi_ - blo_;
                rmin = std::max(alo_, blo_);
                rmax = std::max(ahi_, bhi_);
            }

            // The range of rho the rectangle holds.
            Real rmin, rmax;

            // The measure (in the disc coordinates a, b) of the rectangle with rho in [lo, hi].
            Real mass(Real lo, Real hi) const { return A(hi) - A(lo); }

            // The mean d_n over the part with rho in [lo, hi] (the part must have mass).
            Real mean_dn(Real lo, Real hi) const { return moment(lo, hi) / mass(lo, hi); }
            Real wave_dn(Real lo, Real hi) const { return moment<assembly2::BandCuts>(lo, hi) / mass(lo, hi); }

            // The part with rho in [lo, hi] as an L of at most two rectangles of the square's
            // coordinates, each with its share of the part's measure.
            struct Part {
                Rect r[2];
                int n = 0;
            };
            Part part(Real lo, Real hi) const {
                const Real m = mass(lo, hi);
                const Real A1 = alo_ + clampw(lo - alo_, wa_);
                const Real A2 = alo_ + clampw(hi - alo_, wa_);
                const Real B1 = blo_ + clampw(lo - blo_, wb_);
                const Real B2 = blo_ + clampw(hi - blo_, wb_);
                const Real s1 = (A2 - A1) * (B2 - blo_), s2 = (A1 - alo_) * (B2 - B1);
                Part out;
                for (const auto& [ua, va, ub, vb, ar] :
                     {std::array<Real, 5>{A1, A2, blo_, B2, s1}, std::array<Real, 5>{alo_, A1, B1, B2, s2}}) {
                    if (ar > 0.0) {
                        out.r[out.n++] = {std::min(to_x(ua), to_x(va)), std::max(to_x(ua), to_x(va)),
                                          std::min(to_y(ub), to_y(vb)), std::max(to_y(ub), to_y(vb)), ar / m};
                    }
                }
                return out;
            }

        private:
            Real sa_, sb_, alo_, ahi_, blo_, bhi_, wa_, wb_;

            static Real clampw(Real v, Real hi) { return std::min<Real>(std::max<Real>(v, 0.0), hi); }
            Real to_x(Real v) const { return 0.5 * (sa_ * v + 1); }
            Real to_y(Real v) const { return 0.5 * (sb_ * v + 1); }
            Real A(Real r) const { return clampw(r - alo_, wa_) * clampw(r - blo_, wb_); }
            static Real F1(Real r) {
                return 0.5 * (r * std::sqrt(std::max<Real>(0.0, 1 - r * r)) + std::asin(std::min<Real>(1.0, r)));
            }
            static Real F2(Real r) {
                const Real u = std::max<Real>(0.0, 1 - r * r);
                return -u * std::sqrt(u) / 3.0;
            }
            // The integral of sqrt(1 - r^2) A'(r) over [r1, r2]. A'(r) is linear between the
            // ends of the sides (clamp(r - a_lo) is r - a_lo inside the side, 0 below it and
            // its width above it, and A' = [r in the a side] clamp(r - b_lo) + clamp(r - a_lo)
            // [r in the b side]), so on each stretch it is alpha + beta r, found from the
            // stretch's middle.
            template <class Cuts = std::vector<Real>> Real moment(Real r1, Real r2) const {
                Cuts cuts{r1, r2};
                for (const Real e : {alo_, ahi_, blo_, bhi_}) {
                    if (e > r1 && e < r2) {
                        cuts.push_back(e);
                    }
                }
                if constexpr (std::is_same_v<Cuts, assembly2::BandCuts>)
                    cuts.sort();
                else
                    std::sort(cuts.begin(), cuts.end());
                // clamp(r - lo, w) on the stretch around `mid`: alpha + beta r.
                const auto clamp_line = [](Real mid, Real lo, Real w) {
                    return mid <= lo       ? std::array<Real, 2>{0.0, 0.0}
                           : mid >= lo + w ? std::array<Real, 2>{w, 0.0}
                                           : std::array<Real, 2>{-lo, 1.0};
                };
                Real sum = 0.0;
                for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
                    const Real u = cuts[i], v = cuts[i + 1];
                    if (!(v > u)) {
                        continue;
                    }
                    const Real mid = 0.5 * (u + v);
                    const Real fa = mid > alo_ && mid < ahi_ ? 1.0 : 0.0;
                    const Real fb = mid > blo_ && mid < bhi_ ? 1.0 : 0.0;
                    const std::array<Real, 2> la = clamp_line(mid, alo_, wa_);
                    const std::array<Real, 2> lb = clamp_line(mid, blo_, wb_);
                    const Real alpha = fa * lb[0] + fb * la[0], beta = fa * lb[1] + fb * la[1];
                    sum += alpha * (F1(v) - F1(u)) + beta * (F2(v) - F2(u));
                }
                return sum;
            }
        };

        // The most parts a node's size may stand for along a coordinate of its square
        // (x, y or d_n): a node is divided only while the parts of the square it stands for
        // stay at or below it, so the nodes of a square are at most CAP^3 and a node at the
        // cap is a node of at least 1 / CAP of the square's width. A count; the quadrature
        // error of a node left at the cap is bounded by its weight (section 4). To become a
        // Numerics member when the checks are opened again: src/backend/empty/table.cpp, 16.
        constexpr int NODE_CAP = 16;

        // A node: a rectangle of the square's coordinates cut by a band of rho, and the parts
        // of the square its size stands for along x, y and d_n.
        struct Node {
            Real x0, x1, y0, y1, lo, hi;
            int px = 1, py = 1, pd = 1;
            bool divided = false;
        };

        // What a node stands for: its weight (its share of the square's projected solid
        // angle), its direction's square point, and its part as rectangles with their shares.
        struct Leaf {
            Real weight;
            Vec2 point;
            assembly2::Rectangles<Rect> rects;
            bool divided;
            Vec3 direction{};
        };

        // The nodes of one out-entry (a piece by a direction square): the square divided by
        // the bound m <= c of section 4, from one node down. One rule is made for a piece (its
        // centroid) and asked for each square of the piece with that square's faces.
        class NodeRule {
        public:
            NodeRule(const Interface& itf, const ReceiverIndex& index, int piece, Real c, EmptyTable::Counts* counts)
                : itf_(itf), index_(index), piece_(itf.pieces[piece]), c_(c), n_(*counts) {
                frame_ = itf.regions[piece_.cell].frame(piece_.face);
                K_ = itf.K_of(piece_.cell);
                // The piece's centroid.
                const PlaneCoords pp = itf.plane(piece_.cell, piece_.face);
                // The area centroid of its polygons (each by its own area, whatever its winding):
                // the same point the moments of a landing are measured from.
                Vec2 cs{0.0, 0.0};
                Real weight = 0.0;
                for (const Polygon& poly : piece_.polygons) {
                    Vec2 c;
                    const Real a = polygon_area_centroid(poly, &c);
                    cs = cs + a * c;
                    weight += a;
                }
                if (weight > 0.0) {
                    cs = (1.0 / weight) * cs;
                } else if (!piece_.polygons.empty() && !piece_.polygons[0].empty()) {
                    cs = piece_.polygons[0][0];
                }
                centroid_ = pp.point(cs);
            }

            Vec3 origin() const { return centroid_; }
            void prepare_probes(const assembly2::Geometry* g) {
                geometry_ = g;
                probes_.prepare(itf_, centroid_);
            }

            // The nodes of square (ku, kv) among the faces `faces` of its bundle: the square cut
            // at the lines a = 0 and b = 0 (a node lies in one quadrant of the disc
            // coordinates), each part divided. The nodes left at the cap with a landing that
            // still moves by more than c are counted (at_cap) with their weight (cap_weight).
            void nodes(int ku, int kv, const std::vector<FaceRef>& faces, std::vector<Leaf>* out) {
                out->clear();
                square_ = kv * K_ + ku;
                regions_.clear();
                for (const FaceRef& f : faces) {
                    if (regions_.empty() || regions_.back() != f.cell) {
                        regions_.push_back(f.cell);
                    }
                }
                probes_.select(itf_, regions_);
                const Real x0 = static_cast<Real>(ku) / K_, x1 = static_cast<Real>(ku + 1) / K_;
                const Real y0 = static_cast<Real>(kv) / K_, y1 = static_cast<Real>(kv + 1) / K_;
                std::vector<std::array<Real, 2>> xs{{x0, x1}}, ys{{y0, y1}};
                if (x0 < 0.5 && 0.5 < x1) {
                    xs = {{x0, 0.5}, {0.5, x1}};
                }
                if (y0 < 0.5 && 0.5 < y1) {
                    ys = {{y0, 0.5}, {0.5, y1}};
                }
                for (const auto& xr : xs) {
                    for (const auto& yr : ys) {
                        Node nd{xr[0], xr[1], yr[0], yr[1], 0.0, 1.0};
                        nd.px = static_cast<int>(xs.size());
                        nd.py = static_cast<int>(ys.size());
                        divide(nd, RectMeasure(nd.x0, nd.x1, nd.y0, nd.y1), out);
                    }
                }
            }

        private:
            // The node's own line and what it enters, made once a visit: the face f0 the line
            // from the centroid along d0 first enters and the unit of m, the square root of
            // the area of the receiving piece that line meets (the face's grid cell where it
            // meets none: a part that takes no light), made when the first move needs it.
            struct Probe {
                Vec3 d0;
                int f0 = -1;
                Real unit = 0.0;
                bool unit_made = false;
            };

            const Interface& itf_;
            const ReceiverIndex& index_;
            const PositionPiece& piece_;
            Real c_;
            EmptyTable::Counts& n_;
            Frame frame_;
            int K_ = 1;
            std::vector<int> regions_;
            Vec3 centroid_;
            assembly2::Probes probes_;
            const assembly2::Geometry* geometry_ = nullptr;

            Vec3 direction(Vec2 st) const { return face_square_direction(frame_, st, true); }

            // Project the public receivers' enclosing boxes onto just the direction tiles
            // queried by this square. Work in world components, not straight edges in
            // the nonlinear square chart. A tile never chooses a winner by itself.
            struct Tile {
                int square = -1;
                std::vector<int> regions;
                Vec3 last{};
                int face = -1;
            };
            std::array<Tile, BOLT_RASTER_CONSTRUCTION ? 64 : 0> tiles_;
            int square_ = -1;

            // A sparse direction raster. Collisions evict a bin, never change its answer.
            static constexpr int UNDECIDED = -2;
            struct Bin {
                int square = -1, key = -1, face = UNDECIDED;
            };
            std::array<Bin, BOLT_RASTER_CONSTRUCTION ? 128 : 1> bins_;

            int project(const std::vector<int>& regions, Vec3 lo, Vec3 hi) {
                const Real eps = numerics().strata_plane_reach;
                Real nearest = INFINITY, winner_lo = INFINITY, rival = INFINITY;
                int result = -1;
                for (const int r : regions) {
                    Real entry_lo = 0, entry_hi = 0, exit_lo = INFINITY, exit_hi = INFINITY;
                    int face = -1;
                    for (int f = 0; f < itf_.face_count(r); ++f) {
                        ++n_.plane_bounds;
                        const auto pl = itf_.regions[r].plane(f);
                        const Vec3 m = pl.normal;
                        const Real h = dot(pl.point - centroid_, m);
                        const Real a = dot({m.x < 0 ? hi.x : lo.x, m.y < 0 ? hi.y : lo.y, m.z < 0 ? hi.z : lo.z}, m);
                        const Real b = dot({m.x < 0 ? lo.x : hi.x, m.y < 0 ? lo.y : hi.y, m.z < 0 ? lo.z : hi.z}, m);
                        if (b < -eps) {
                            if (h >= 0) {
                                continue;
                            }
                            // Only a strictly dominant entering plane can identify the face.
                            if (h / a > entry_hi) {
                                face = f;
                            } else if (h / b >= entry_lo) {
                                face = -1;
                            }
                            entry_lo = std::max(entry_lo, h / a);
                            entry_hi = std::max(entry_hi, h / b);
                        } else if (a > eps) {
                            if (h <= 0) {
                                exit_hi = 0;
                                break;
                            }
                            exit_lo = std::min(exit_lo, h / b);
                            exit_hi = std::min(exit_hi, h / a);
                        } else if (h < 0) {
                            return UNDECIDED;
                        } else if (b > eps) {
                            // May be parallel or leaving. Only a lower exit bound is certain.
                            exit_lo = std::min(exit_lo, h / b);
                        }
                    }
                    if (entry_hi == 0 || entry_lo >= exit_hi) {
                        continue;
                    }
                    if (face >= 0 && entry_hi < exit_lo && entry_hi < nearest) {
                        rival = std::min(rival, winner_lo);
                        winner_lo = entry_lo;
                        nearest = entry_hi;
                        result = r * 64 + face;
                    } else {
                        rival = std::min(rival, entry_lo);
                    }
                }
                return rival < INFINITY && !(nearest < rival) ? UNDECIDED : result;
            }

            int raster_face(const Tile& tile, int id, Vec3 w) {
                if (tile.regions.empty()) {
                    return -1;
                }
                constexpr int SIDE = 8;
                const auto cell = [](Real v) { return static_cast<int>(std::floor(v * SIDE)); };
                const int x = cell(w.x), y = cell(w.y), z = cell(w.z);
                const int address = ((x + SIDE) * (2 * SIDE + 1) + y + SIDE) * (2 * SIDE + 1) + z + SIDE;
                // Negative half-axis boundaries can share an address across two coarse tiles.
                const int key = address * 64 + id;
                Bin& bin = bins_[address % bins_.size()];
                if (bin.square != square_ || bin.key != key) {
                    const Vec3 lo{Real(x) / SIDE, Real(y) / SIDE, Real(z) / SIDE};
                    constexpr Real step = Real(1) / SIDE;
                    ++n_.bins;
                    bin = {square_, key, project(tile.regions, lo, lo + Vec3{step, step, step})};
                }
                return bin.face;
            }

            int first(Vec3 w) {
                if (n_.decision_lines++ == 0) {
                    ++n_.decision_centroids;
                }
                if constexpr (!BOLT_RASTER_CONSTRUCTION) {
                    if (!probes_.rows.empty())
                        return probes_.first(itf_, index_, regions_, centroid_, w);
                    return first_face(itf_, index_, regions_, centroid_, w);
                }
                int id = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const Real v = std::abs(w[axis]);
                    if (!(v <= 1)) {
                        return first_face(itf_, index_, regions_, centroid_, w);
                    }
                    if (w[axis] < 0) {
                        id |= 1 << axis;
                    }
                    if (v >= Real(0.5)) {
                        id |= 8 << axis;
                    }
                }
                Tile& tile = tiles_[id];
                if (tile.square != square_) {
                    tile.square = square_;
                    tile.regions.clear();
                    ++n_.decision_tiles;
                    for (const int r : regions_) {
                        ++n_.decision_projections;
                        if (index_.covers_tile(r, centroid_, id)) {
                            tile.regions.push_back(r);
                            ++n_.decision_candidates;
                        }
                    }
                } else if (w.x == tile.last.x && w.y == tile.last.y && w.z == tile.last.z) {
                    ++n_.decision_reused;
                    return tile.face;
                }
                tile.last = w;
                tile.face = raster_face(tile, id, w);
                if (tile.face >= 0) {
                    ++n_.winner_tests;
                    if (!index_.ray_meets_box(tile.face / 64, centroid_, w)) {
                        tile.face = UNDECIDED;
                    }
                }
                if (tile.face == UNDECIDED) {
                    tile.face = first_face(itf_, index_, tile.regions, centroid_, w);
                } else if (tile.face < 0) {
                    ++n_.resolved_empty;
                } else {
                    ++n_.resolved_faces;
                }
                return tile.face;
            }

            // How far the landing of the centroid moves between the directions e1 and e2, in
            // units of the receiving piece (section 4), when the line along the node's own
            // direction enters the face pr.f0; infinite where it has no bound: a line along
            // e1 or e2 enters another face than f0 (or none, or f0 and the line along d0
            // none), which includes an edge direction that does not reach f0's plane.
            Real move(Vec3 e1, Vec3 e2, Probe& pr) {
                if (first(e1) != pr.f0 || first(e2) != pr.f0) {
                    return INFINITY;
                }
                if (pr.f0 < 0) {
                    return 0.0;
                }
                const int r = pr.f0 / 64, f = pr.f0 % 64;
                const RegionFace rf = itf_.regions[r].face(f);
                const Real h = dot(rf.origin - centroid_, rf.normal);
                const Real t1 = h / dot(e1, rf.normal), t2 = h / dot(e2, rf.normal);
                if (!pr.unit_made) {
                    const Real t0 = h / dot(pr.d0, rf.normal);
                    n_.decision_finds += 1;
                    const Vec3 at = centroid_ + t0 * pr.d0;
                    const int e =
                        geometry_ ? geometry_->entry(itf_, r, f, at, pr.d0) : find_entry_at(itf_, r, f, at, pr.d0);
                    if (e >= 0) {
                        pr.unit = std::sqrt(itf_.pieces[itf_.entry_piece(e)].area);
                    } else {
                        const PlaneCoords pc = itf_.plane(r, f);
                        const int fi = itf_.face_index(r, f);
                        pr.unit = std::sqrt(length(pc.eu) * length(pc.ev) /
                                            (static_cast<Real>(itf_.face_nu[fi]) * itf_.face_nv[fi]));
                    }
                    pr.unit_made = true;
                }
                return length(t1 * e1 - t2 * e2) / pr.unit;
            }

            // The number of parts a node is divided into along a coordinate: ceil(m / c)
            // (a ratio within strata_count_tie of an integer above it counts as that integer,
            // so that rounding decides no count) at most `room`; where m is infinite (no
            // bound) the node is halved and its halves are tested in their turn; 1: not
            // divided.
            int parts(Real m, int room) const {
                const Real ratio = m / c_ * (1.0 - numerics().strata_count_tie);
                if (!(ratio > 1.0) || room < 2) {
                    return 1;
                }
                if (std::isinf(ratio)) {
                    return 2;
                }
                return ratio >= room ? room : static_cast<int>(std::ceil(ratio));
            }

            // `geo` is the measure of the node's rectangle, made once for the rectangle.
            void divide(const Node& nd, const RectMeasure& geo, std::vector<Leaf>* out) {
                const Real mass = geo.mass(nd.lo, nd.hi);
                if (!(mass > 0.0)) {
                    return;
                }
                n_.visits += 1;
                if (!probes_.rows.empty()) {
                    const auto& a = assembly2::Angular<Rect>::get(nd, geo);
                    const int rr = NODE_CAP / nd.pd, rt = NODE_CAP / (a.radial ? nd.py : nd.px);
                    Probe pr;
                    pr.d0 = a.direction(frame_, 0);
                    Real mr = 0, mt = 0;
                    auto radial = [&] { return move(a.direction(frame_, 1), a.direction(frame_, 2), pr); };
                    auto tangent = [&] { return move(a.direction(frame_, 3), a.direction(frame_, 4), pr); };
                    if (c_ > 0) {
                        pr.f0 = first(pr.d0);
                        if (rr >= 2)
                            mr = radial();
                        if (rt >= 2)
                            mt = tangent();
                    }
                    const int tr = parts(mr, rr), tt = parts(mt, rt);
                    if (tr >= 2 || tt >= 2) {
                        // Copy the bounds before recursion can evict a slot.
                        children(nd, geo, out, tr, tt, a.radial, a.lo, a.hi);
                    } else {
                        const Real weight = mass * static_cast<Real>(K_ * K_) / 4;
                        if (c_ > 0) {
                            if (rr < 2)
                                mr = radial();
                            if (rt < 2)
                                mt = tangent();
                            const Real cap = c_ * (1.0 - numerics().strata_count_tie);
                            if (mr > cap || mt > cap) {
                                ++n_.at_cap;
                                n_.cap_weight += weight;
                            }
                        }
                        out->push_back({weight, a.point, a, nd.divided, pr.d0});
                    }
                    return;
                }
                // The band the part actually holds, the part as rectangles, its centroid and
                // its box in the square's own coordinates.
                const Real lo = std::max(nd.lo, geo.rmin), hi = std::min(nd.hi, geo.rmax);
                const RectMeasure::Part part = geo.part(nd.lo, nd.hi);
                Vec2 ctr{0.0, 0.0}, box_lo{INFINITY, INFINITY}, box_hi{-INFINITY, -INFINITY};
                for (int i = 0; i < part.n; ++i) {
                    const Rect& rc = part.r[i];
                    ctr = ctr + rc.share * Vec2{Real(0.5 * (rc.x0 + rc.x1)), Real(0.5 * (rc.y0 + rc.y1))};
                    box_lo = {std::min(box_lo.x, rc.x0), std::min(box_lo.y, rc.y0)};
                    box_hi = {std::max(box_hi.x, rc.x1), std::max(box_hi.y, rc.y1)};
                }
                // The node: the part's mean d_n at the azimuth of its centroid.
                const Vec2 dc = square_to_disc(ctr);
                const Real lc = std::sqrt(dot(dc, dc));
                const auto at_rho = [&](Real r) { return lc > 0.0 ? disc_to_square((r / lc) * dc) : ctr; };
                const Real dbar = geo.mean_dn(nd.lo, nd.hi);
                const Real rho = std::sqrt(std::max<Real>(0.0, 1 - dbar * dbar));
                const Vec2 point = at_rho(rho);
                // Along which coordinate the landing is radial: the one of the larger |.|.
                const bool x_radial = std::fabs(2 * ctr.x - 1) >= std::fabs(2 * ctr.y - 1);
                const int p_tangent = x_radial ? nd.py : nd.px;
                const int room_radial = NODE_CAP / nd.pd, room_tangent = NODE_CAP / p_tangent;
                Real m_radial = 0.0, m_tangent = 0.0;
                bool have_radial = false, have_tangent = false;
                Probe pr;
                const auto radial = [&]() { return move(direction(at_rho(lo)), direction(at_rho(hi)), pr); };
                // Across the other coordinate, over the part's box, at the node's rho.
                const auto tangent = [&]() {
                    const Vec2 t1 = x_radial ? Vec2{point.x, box_lo.y} : Vec2{box_lo.x, point.y};
                    const Vec2 t2 = x_radial ? Vec2{point.x, box_hi.y} : Vec2{box_hi.x, point.y};
                    return move(direction(t1), direction(t2), pr);
                };
                if (c_ > 0.0) {
                    pr.d0 = direction(point);
                    pr.f0 = first(pr.d0);
                    // A coordinate with no room is not divided whatever its m: its m is needed
                    // only where the node is a leaf (to count the nodes left at the cap).
                    if (room_radial >= 2) {
                        m_radial = radial();
                        have_radial = true;
                    }
                    if (room_tangent >= 2) {
                        m_tangent = tangent();
                        have_tangent = true;
                    }
                }
                const int t_radial = parts(m_radial, room_radial);
                const int t_tangent = parts(m_tangent, room_tangent);
                if (t_radial < 2 && t_tangent < 2) {
                    // Its share of the square: the square's measure in a, b is 4 / K^2.
                    const Real weight = mass * static_cast<Real>(K_ * K_) / 4;
                    if (c_ > 0.0) {
                        if (!have_radial) {
                            m_radial = radial();
                        }
                        if (!have_tangent) {
                            m_tangent = tangent();
                        }
                        const Real tie = numerics().strata_count_tie;
                        if (m_radial > c_ * (1.0 - tie) || m_tangent > c_ * (1.0 - tie)) {
                            n_.at_cap += 1;
                            n_.cap_weight += weight;
                        }
                    }
                    out->push_back({weight, point, std::vector<Rect>(part.r, part.r + part.n), nd.divided});
                    return;
                }
                children(nd, geo, out, t_radial, t_tangent, x_radial, box_lo, box_hi);
            }

            void children(const Node& nd, const RectMeasure& geo, std::vector<Leaf>* out, int t_radial, int t_tangent,
                          bool x_radial, Vec2 box_lo, Vec2 box_hi) {
                assembly2::slices(nd, geo, t_radial, t_tangent, x_radial, box_lo, box_hi,
                                  [&](const Node& child, const RectMeasure& own) { divide(child, own, out); });
            }
        };

    }  // namespace

    namespace {

        // The squares a set of directions falls in on one receiving face, with the sum of
        // the directions' weights in each: sum over d of weight(d) x share(d, square), by
        // square (ascending). It depends on the face (its frame and K) and on the
        // directions only, so one landing computes it once for every piece it lands on
        // the face.
        // A sub-direction: its unit vector, its weight and its point of the SENDING square's
        // coordinates relative to the sending square's centre (the direction moment).
        struct SubDirection {
            Vec3 d;
            Real weight;
            Vec2 offset;
        };
        // By square: the sum of the weights (the table's value) and of weight x offset (the
        // direction's moment).
        using SquareWeights = std::vector<std::pair<int, std::array<Real, 3>>>;

        SquareWeights square_weights(const Frame& fr, int Kr, const std::vector<SubDirection>& dirs) {
            // Dense by square, the directions' values added in their order.
            const std::size_t squares = static_cast<std::size_t>(Kr) * Kr;
            std::vector<std::array<Real, 3>> sum(squares, std::array<Real, 3>{0.0, 0.0, 0.0});
            std::vector<char> hit(squares, 0);
            std::pair<int, Real> held[4];
            for (const SubDirection& sd : dirs) {
                const int n = squares_holding_into(fr, sd.d, Kr, held);
                for (int i = 0; i < n; ++i) {
                    std::array<Real, 3>& a = sum[static_cast<std::size_t>(held[i].first)];
                    const Real w = sd.weight * held[i].second;
                    a[0] += w;
                    a[1] += w * sd.offset.x;
                    a[2] += w * sd.offset.y;
                    hit[static_cast<std::size_t>(held[i].first)] = 1;
                }
            }
            SquareWeights out;
            for (std::size_t q = 0; q < squares; ++q) {
                if (hit[q]) {
                    out.emplace_back(static_cast<int>(q), sum[q]);
                }
            }
            return out;
        }

        // The weights by receiving face (cell, face), made when a landing first needs them.
        struct FaceWeights {
            std::map<std::pair<int, int>, SquareWeights> by_face;
            // The sub-directions looked up in a receiving face's squares (the cost table's).
            long lookups = 0;

            const SquareWeights& of(const Interface& itf, const PositionPiece& r,
                                    const std::vector<SubDirection>& dirs) {
                const auto key = std::make_pair(r.cell, r.face);
                auto it = by_face.find(key);
                if (it == by_face.end()) {
                    lookups += static_cast<long>(dirs.size());
                    it = by_face.emplace(key, square_weights(itf.regions[r.cell].frame(r.face), itf.K_of(r.cell), dirs))
                             .first;
                }
                return it->second;
            }
        };

        // One bounded table per worker and build. A collision only evicts a template:
        // the sending face and square fix the frame, K and centre; the ordered rectangles
        // (including their shares) determine every sample and weight. No landing is cached.
        struct Projection {
            int face = -1, square = -1;
            std::vector<Rect> rects;
            std::vector<SubDirection> dirs;
            Vec2 moment{};
            FaceWeights weights;
        };

        struct Projections {
            std::vector<Projection> slots;
            Projection& get(int face, int k, const assembly2::Rectangles<Rect>& rects) {
                if (slots.empty()) {
                    slots.resize(4096);
                }
                std::size_t h = k;
                for (const auto& r : rects) {
                    for (Real x : {r.x0, r.x1, r.y0, r.y1, r.share}) {
                        h = h * 31 + std::hash<Real>{}(x);
                    }
                }
                Projection& t = slots[h % slots.size()];
                if (t.face != face || t.square != k || t.rects.size() != rects.size() ||
                    (!rects.empty() && std::memcmp(t.rects.data(), rects.data(), rects.size() * sizeof(Rect)) != 0)) {
                    t.face = face;
                    t.square = k;
                    t.rects.assign(rects.begin(), rects.end());
                    t.dirs.clear();
                    t.moment = {};
                    t.weights.by_face.clear();
                }
                return t;
            }
        };

    }  // namespace

    static EmptyTable build_table(const Interface& itf, int s, Real c, bool retain_cover, bool fast) {
        static const DisabledStage gpu("BOLT_GPU_ASSEMBLY", "upstream projections reuse receiver templates");
        if (s < 1) {
            throw std::invalid_argument("empty_table: s must be at least 1");
        }
        if (!(c >= 0.0)) {
            throw std::invalid_argument("empty_table: c must not be negative");
        }
        EmptyTable t;
        t.s = s;
        t.c = c;
        const int ne = itf.entry_count();
        t.sink.assign(ne, 0.0);
        t.lost.assign(ne, 0.0);
        t.spread.assign(ne, 0.0);
        t.distance.assign(ne, 0.0);
        const int P = static_cast<int>(itf.pieces.size());
        std::vector<int> space_id;
        std::vector<HatSpace> spaces;
        if (retain_cover) {
            t.cover.resize(P);
            space_id.assign(P, -1);
            spaces = HatSpace::build_spaces(itf, space_id, &t.cover_support_tests);
        }
        std::vector<Triplets> by_piece(P);
        std::vector<std::vector<std::array<Real, 4>>> moments_by_piece(P);
        t.sink_moment.assign(ne, std::array<Real, 4>{});
        t.lost_moment.assign(ne, std::array<Real, 4>{});
        std::vector<EmptyTable::Counts> counted(P);
        const auto clock0 = std::chrono::steady_clock::now();
        const ReceiverIndex index(itf);
        const BundleReach reach(itf);
        assembly2::Context acceleration(itf, index, retain_cover, fast);
        assembly2::Templates<Node, RectMeasure, Rect> wave;
        wave.build<NodeRule>(acceleration, itf, index, reach, c, counted);
        const auto clock1 = std::chrono::steady_clock::now();
        assembly2::TableRows rows;
        rows.run(acceleration, itf, wave, s, piece_medians, polygon_area_centroid);
        Projections templates;
#pragma omp parallel for schedule(dynamic) private(templates)
        for (int p = 0; p < P; ++p) {
            const PositionPiece& piece = itf.pieces[p];
            if (itf.parts[piece.part].shared) {
                continue;
            }
            const Frame frame = itf.regions[piece.cell].frame(piece.face);
            const int K = itf.K_of(piece.cell);
            if (rows.complete(p, itf, t, counted[p], wave, by_piece[p], moments_by_piece[p]))
                continue;
            const bool reuse = K > 4 || itf.n_of(piece.cell) > 8;
            const BundleReach::OfPiece of_piece = reach.of(p);
            std::vector<FaceRef> faces, node_faces;
            std::vector<Leaf> leaves;
            EmptyTable::Counts& n = counted[p];
            NodeRule rule(itf, index, p, c, &n);
            if (!wave.active && acceleration.geometry && !BOLT_RASTER_CONSTRUCTION)
                rule.prepare_probes(acceleration.geometry.get());
            const Vec2 medians = piece_medians(itf.pieces[p].polygons);
            assembly2::Batch<Leaf> batch;
            if (wave.active)
                wave.leaves(p, frame, K, batch.squares, n, rows, rule, of_piece);
            batch.prepare(acceleration, itf, p, of_piece, rule, medians, polygon_area_centroid);
            receiver_cover::Basis basis;
            for (int k = 0; k < K * K; ++k) {
                if (rows.active &&
                    rows.emit(p, k, itf.entry(p, SIDE_OUT, k), t, n, by_piece[p], moments_by_piece[p],
                              wave.positions[wave.starts[p] + k + 1] - wave.positions[wave.starts[p] + k]))
                    continue;
                // The faces the bundle can meet, once; the nodes of the square by the bound.
                if (acceleration.geometry) {
                    leaves.swap(batch.squares[k]);
                } else {
                    of_piece.square(k, &faces);
                    rule.nodes(k % K, k / K, faces, &leaves);
                }
                assembly2::Column<SumsN<5>> column(bool(acceleration.geometry), ne);
                std::map<int, receiver_cover::Row> hats;
                // The landings by position quarter of the piece: face (-1 the sink) -> its share in each.
                std::map<int, std::array<Real, SUB_CELLS>> landed;
                Real depth_sum = 0.0, depth_weight = 0.0;
                Real sink = 0.0, lost = 0.0;
                std::array<Real, 4> sink_m{}, lost_m{};
                const Vec2 centre{Real((k % K + 0.5) / K), Real((k / K + 0.5) / K)};
                for (const Leaf& leaf : leaves) {
                    // The faces of the square's list that this node's one direction can meet.
                    Landing original;
                    const Landing& l = [&]() -> const Landing& {
                        if (acceleration.geometry)
                            return batch.consume(acceleration, itf, index, p, medians);
                        const Vec3 d_node = face_square_direction(frame, leaf.point, true);
                        of_piece.direction_among(d_node, faces, &node_faces);
                        return original = land(itf, index, node_faces, p, d_node, &medians, retain_cover);
                    }();
                    n.directions += 1;
                    depth_sum += leaf.weight * l.depth_mass;
                    depth_weight += leaf.weight * l.landed_mass;
                    for (const Landing::Class& cl : l.classes) {
                        std::array<Real, SUB_CELLS>& row = landed[cl.face];
                        for (int j = 0; j < 4; ++j) {
                            row[static_cast<std::size_t>(j)] += leaf.weight * cl.share[static_cast<std::size_t>(j)];
                        }
                    }
                    n.faces_tested += l.faces_tested;
                    n.receivers += l.receivers;
                    n.receivers_idle += l.receivers_idle;
                    n.splits += l.splits;
                    n.splits_idle += l.splits_idle;
                    n.piece_tests += l.piece_tests;
                    if (leaf.divided) {
                        n.strata += 1;
                    }
                    // The s x s rule is the rule of a whole square (a constant density of
                    // sub-directions in it): a rectangle that covers the fractions a, b of the
                    // square's two sides takes ceil(s a) x ceil(s b) of them, at least one (a
                    // ratio within strata_count_tie of an integer above it counts as that
                    // integer); at s 1 the rectangle's centre.
                    Projection local;
                    Projection& projection =
                        reuse ? templates.get(itf.face_index(piece.cell, piece.face), k, leaf.rects) : local;
                    auto& dirs = projection.dirs;
                    auto& dir_moment = projection.moment;
                    if (dirs.empty()) {
                        const Real keep = 1.0 - numerics().strata_count_tie;
                        for (const Rect& rc : leaf.rects) {
                            const int nx = std::max(1, static_cast<int>(std::ceil(s * (rc.x1 - rc.x0) * K * keep)));
                            const int ny = std::max(1, static_cast<int>(std::ceil(s * (rc.y1 - rc.y0) * K * keep)));
                            for (int j = 0; j < ny; ++j) {
                                for (int i = 0; i < nx; ++i) {
                                    const Vec2 u{Real(rc.x0 + (rc.x1 - rc.x0) * (i + 0.5) / nx),
                                                 Real(rc.y0 + (rc.y1 - rc.y0) * (j + 0.5) / ny)};
                                    const Real w = rc.share / static_cast<Real>(nx * ny);
                                    dirs.push_back({face_square_direction(frame, u, true), w, u - centre});
                                    dir_moment = dir_moment + w * (u - centre);
                                }
                            }
                        }
                    }
                    FaceWeights& weights = projection.weights;
                    weights.lookups = 0;
                    for (size_t i = 0; i < l.entries.size(); ++i) {
                        const int rp = itf.entry_piece(l.entries[i]);
                        const PositionPiece& r = itf.pieces[rp];
                        for (const auto& [sq, sw] : weights.of(itf, r, dirs)) {
                            // The value, the position moment (the fraction of the piece landing
                            // here moves with its centroid; the sub-directions are independent of
                            // it) and the direction moment (the sub-directions that fall in this
                            // square, times the fraction landing here).
                            column.add(itf.entry(rp, SIDE_IN, sq),
                                       {leaf.weight * sw[0] * l.shares[i], leaf.weight * sw[0] * l.pos[i][0],
                                        leaf.weight * sw[0] * l.pos[i][1], leaf.weight * l.shares[i] * sw[1],
                                        leaf.weight * l.shares[i] * sw[2]});
                        }
                    }
                    if (retain_cover) {
                        auto& cv = t.cover[p];
                        for (const auto& patch : l.overlaps) {
                            const int space = space_id[patch.piece];
                            if (space < 0 || !basis.integrate(spaces[space], patch.receiver, cv)) {
                                cv.invalid = true;
                                continue;
                            }
                            for (const auto& [sq, sw] : weights.of(itf, itf.pieces[patch.piece], dirs)) {
                                auto& row = hats[itf.entry(patch.piece, SIDE_IN, sq)];
                                const Real w = leaf.weight * sw[0] * patch.share;
                                cv.moment_terms += basis.active.size();
                                receiver_cover::accumulate(row, basis, w);
                            }
                        }
                    }
                    n.sub_directions += weights.lookups;
                    sink += leaf.weight * l.sink;
                    lost += leaf.weight * l.lost;
                    sink_m[0] += leaf.weight * l.sink_pos[0];
                    sink_m[1] += leaf.weight * l.sink_pos[1];
                    sink_m[2] += leaf.weight * l.sink * dir_moment.x;
                    sink_m[3] += leaf.weight * l.sink * dir_moment.y;
                    lost_m[0] += leaf.weight * l.lost_pos[0];
                    lost_m[1] += leaf.weight * l.lost_pos[1];
                    lost_m[2] += leaf.weight * l.lost * dir_moment.x;
                    lost_m[3] += leaf.weight * l.lost * dir_moment.y;
                }
                n.strata_samples += static_cast<long>(
                    std::count_if(leaves.begin(), leaves.end(), [](const Leaf& lf) { return lf.divided; }) > 0);
                const int col = itf.entry(p, SIDE_OUT, k);
                t.sink[col] = sink;
                t.lost[col] = lost;
                t.sink_moment[col] = sink_m;
                t.lost_moment[col] = lost_m;
                {
                    std::vector<Real> table;
                    table.reserve(landed.size() * 4);
                    for (int s = 0; s < 4; ++s) {
                        for (const auto& [face, row] : landed) {
                            table.push_back(row[static_cast<std::size_t>(s)]);
                        }
                    }
                    t.distance[col] = depth_weight > 0.0 ? depth_sum / depth_weight : 0.0;
                    t.spread[col] = table_effect(table, 4, static_cast<int>(landed.size()), false, nullptr);
                }
                for (const auto& [row, v] : column.done()) {
                    if (retain_cover)
                        receiver_cover::emit(hats[row], v, t.cover[p]);
                    by_piece[p].rows.push_back(row);
                    by_piece[p].cols.push_back(col);
                    by_piece[p].vals.push_back(v[0]);
                    moments_by_piece[p].push_back({v[1], v[2], v[3], v[4]});
                }
            }
        }
        const auto clock2 = std::chrono::steady_clock::now();
        for (const EmptyTable::Counts& n : counted) {
            t.counts.directions += n.directions;
            t.counts.faces_tested += n.faces_tested;
            t.counts.receivers += n.receivers;
            t.counts.receivers_idle += n.receivers_idle;
            t.counts.splits += n.splits;
            t.counts.splits_idle += n.splits_idle;
            t.counts.strata_samples += n.strata_samples;
            t.counts.strata += n.strata;
            t.counts.at_cap += n.at_cap;
            t.counts.cap_weight += n.cap_weight;
            t.counts.piece_tests += n.piece_tests;
            t.counts.sub_directions += n.sub_directions;
            t.counts.visits += n.visits;
            t.counts.decision_lines += n.decision_lines;
            t.counts.decision_finds += n.decision_finds;
            t.counts.decision_centroids += n.decision_centroids;
            t.counts.decision_tiles += n.decision_tiles;
            t.counts.decision_projections += n.decision_projections;
            t.counts.decision_candidates += n.decision_candidates;
            t.counts.decision_reused += n.decision_reused;
            t.counts.bins += n.bins;
            t.counts.plane_bounds += n.plane_bounds;
            t.counts.resolved_faces += n.resolved_faces;
            t.counts.resolved_empty += n.resolved_empty;
            t.counts.winner_tests += n.winner_tests;
        }
        if (rows.direct) {
            rows.merge(itf, t, by_piece, moments_by_piece);
        } else {
            if (acceleration.residual) {
                std::size_t size = 0;
                for (const auto& b : by_piece)
                    size += b.vals.size();
                t.G.rows.reserve(size);
                t.G.cols.reserve(size);
                t.G.vals.reserve(size);
                t.M.reserve(size);
            }
            for (const std::vector<std::array<Real, 4>>& m : moments_by_piece) {
                t.M.insert(t.M.end(), m.begin(), m.end());
            }
            for (const Triplets& b : by_piece) {
                t.G.rows.insert(t.G.rows.end(), b.rows.begin(), b.rows.end());
                t.G.cols.insert(t.G.cols.end(), b.cols.begin(), b.cols.end());
                t.G.vals.insert(t.G.vals.end(), b.vals.begin(), b.vals.end());
            }
        }
        t.counts.values = static_cast<long>(t.G.vals.size());
        const auto clock3 = std::chrono::steady_clock::now();
        t.counts.set_up_seconds = std::chrono::duration<Real>(clock1 - clock0).count();
        t.counts.loop_seconds = std::chrono::duration<Real>(clock2 - clock1).count();
        t.counts.merge_seconds = std::chrono::duration<Real>(clock3 - clock2).count();
        if (fast)
            acceleration.report();
        return t;
    }

    // The table through the snapshot store: every member, once.
    template <class A, class T>
        requires std::is_same_v<std::remove_const_t<T>, Triplets>
    void describe(A& a, T& t) {
        a(t.rows, t.cols, t.vals);
    }
    template <class A, class T>
        requires std::is_same_v<std::remove_const_t<T>, EmptyTable::Cover>
    void describe(A& a, T& t) {
        a(t.end, t.node, t.fraction, t.patches, t.clips, t.polygon_tests, t.fan_triangles, t.moment_terms, t.max_error,
          t.invalid);
    }
    template <class A, class T>
        requires std::is_same_v<std::remove_const_t<T>, EmptyTable>
    void describe(A& a, T& t) {
        a(t.cover, t.cover_support_tests, t.s, t.c, t.G, t.M, t.sink_moment, t.lost_moment, t.sink, t.lines,
          t.landing_enabled, t.retained, t.geometric_sink, t.lines_moment, t.spread, t.distance, t.lost, t.counts);
    }
    // A member added to the table changes its size: name it in describe() above, then update the size here.
    static_assert(sizeof(Real) == 4 ? sizeof(EmptyTable) == 624 && sizeof(EmptyTable::Cover) == 120
                                    : sizeof(EmptyTable) == 640 && sizeof(EmptyTable::Cover) == 128,
                  "a member of EmptyTable changed: name it in describe()");
    static_assert(std::is_trivially_copyable_v<EmptyTable::Counts> && sizeof(Triplets) == 72);

    EmptyTable empty_table(const Interface& itf, int s, Real c, bool retain_cover) {
        const auto make = [&] {
            auto result = build_table(itf, s, c, retain_cover, assembly2::enabled());
            if (assembly2::check())
                assembly2::verify(result, build_table(itf, s, c, retain_cover, false));
            return result;
        };
        if (snapshot::mode() == snapshot::Mode::OFF) {
            return make();
        }
#ifdef BOLT_CUDA_ASSEMBLY
        // The table's device path makes the CUDA context before every later stage: a replayed table does too.
        if (snapshot::mode() == snapshot::Mode::REPLAY && assembly2::enabled() && !assembly2::host() && !retain_cover &&
            sizeof(Real) == sizeof(float)) {
            assembly2::touch_context();
        }
#endif
        const std::string item = "empty-table-" + std::to_string(s) + "-" + std::to_string(c) + "-" +
                                 std::to_string(int(retain_cover)) + "-" + std::to_string(itf.pieces.size()) + "-" +
                                 std::to_string(itf.entry_count());
        return snapshot::recall<EmptyTable>(snapshot::item_name(item), make);
    }

}  // namespace bolt
