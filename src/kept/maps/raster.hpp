// Adapted from pencil/raster.cpp and pencil.hpp. One owner per lattice point
// preserves plane, group and tie order. View has no host keep-mask pointer.
#pragma once
#include "bolt/backend/pencil/visibility_map.hpp"
#include <algorithm>
#include <cmath>

namespace bolt::read2 {
    struct View {
        PencilKind kind;
        Vec3 origin, forward, ax, ay;
        int width, height;
        Real b_lo, b_hi, shift_a, shift_b;
        bool border;
        explicit View(const PencilView& v)
            : kind(v.kind), origin(v.origin), forward(v.forward), ax(v.ax), ay(v.ay), width(v.width), height(v.height),
              b_lo(v.b_lo), b_hi(v.b_hi), shift_a(v.shift_a), shift_b(v.shift_b), border(v.border) {}
        BOLT_HOST_DEVICE int nominal_width() const { return width - (border ? 1 : 0); }
        BOLT_HOST_DEVICE int nominal_height() const { return height - (border ? 1 : 0); }
        BOLT_HOST_DEVICE Real step_a() const { return Real(2.0) / static_cast<Real>(nominal_width()); }
        BOLT_HOST_DEVICE Real step_b() const { return (b_hi - b_lo) / static_cast<Real>(nominal_height()); }
        // Half a cell along each coordinate.
        BOLT_HOST_DEVICE Real half_a() const { return Real(0.5) * step_a(); }
        BOLT_HOST_DEVICE Real half_b() const { return Real(0.5) * step_b(); }
        // Whether lattice coordinates lie on the face.
        BOLT_HOST_DEVICE bool in_face(Real a, Real b) const {
            return a >= -Real(1.0) && a <= Real(1.0) && b >= b_lo && b <= b_hi;
        }

        // The lattice coordinates of the (real) lattice index i, j; integers are the
        // lattice's points (cell centres; with the border the first point is at the face's
        // edge, else half a step inside it).
        BOLT_HOST_DEVICE Real coord_a(Real i) const {
            return -Real(1.0) + step_a() * (i + (border ? Real(0.0) : Real(0.5))) + shift_a;
        }
        BOLT_HOST_DEVICE Real coord_b(Real j) const {
            return b_lo + step_b() * (j + (border ? Real(0.0) : Real(0.5))) + shift_b;
        }
        // The lattice index of lattice coordinates (the inverse; not rounded).
        BOLT_HOST_DEVICE Real index_i(Real a) const {
            return (a - shift_a + Real(1.0)) / step_a() - (border ? Real(0.0) : Real(0.5));
        }
        BOLT_HOST_DEVICE Real index_j(Real b) const {
            return (b - shift_b - b_lo) / step_b() - (border ? Real(0.0) : Real(0.5));
        }
    };

    struct Setup {
        // The edge functions E_k(a, b) = e0 + a ex + b ey (not made positive by the
        // orientation), and which edge owns a lattice point it passes through.
        Real e0[3]{}, ex[3]{}, ey[3]{};
        bool owned[3]{};
        // The sign the edge functions have inside the triangle.
        Real sign = Real(1.0);
        // The triangle's normal n = (p1 - p0) x (p2 - p0), and the distance's
        // numerator and denominator: PERSPECTIVE dist = |D| n0 / S(a, b) with
        // S = s0 + a sx + b sy = n . D; PARALLEL t = (n0 - a nx - b ny) / s0.
        Vec3 normal{};
        // The triangle's plane: the unit normal and n . x = off, and the scale its
        // rounding is taken against (the largest coordinate of its first corner).
        Vec3 unit{};
        Real off = Real(0.0), scale = Real(0.0);
        Real n0 = Real(0.0), nx = Real(0.0), ny = Real(0.0), s0 = Real(0.0), sx = Real(0.0), sy = Real(0.0);
        int cell = -1;
        std::uint64_t key = 0;
        bool two_sided = false;
        Real cover = Real(1.0);
        bool varies = false;
        // The side of its plane the origin (or the direction) is on, +1 or -1, or 0
        // for a triangle edge-on to it; the surface (connected same-facing
        // component) it belongs to; and which of its edges are a boundary or a
        // silhouette.
        signed char facing = 0;
        int comp = -1;
        std::uint8_t cut = 0;
        // The lattice points whose lines can meet it (inclusive).
        int i0 = 0, i1 = -1, j0 = 0, j1 = -1;
        bool valid = false;
    };

    struct Flat {
        int cell = -1;
        std::uint64_t key = 0;
        bool two_sided = false;
        // The partial coverage of the lent triangle (LentTriangle::cover, cover_varies).
        Real cover = Real(1.0);
        bool varies = false;
        std::array<Vec3, 3> w;
    };

    // The tie rule: a lattice point on the edge function's zero belongs to the
    // triangle whose edge function increases along the lattice's first axis (the
    // second where it does not move along the first). Of the two triangles that
    // share an edge the gradients are opposite, so exactly one owns it.
    BOLT_HOST_DEVICE inline bool owns(Real ex, Real ey) {
        return ex > Real(0.0) || (ex == Real(0.0) && ey > Real(0.0));
    }

    // The index range of lattice coordinates [lo, hi], widened by one point so that
    // no rounding of the bound decides a point, clamped to the lattice.
    BOLT_HOST_DEVICE inline void index_range(Real lo, Real hi, int count, int* first, int* last) {
        const Real top = static_cast<Real>(count);
        const Real f = std::clamp<Real>(std::floor(lo) - Real(1.0), Real(0.0), top);
        const Real l = std::clamp<Real>(std::ceil(hi) + Real(1.0), -Real(1.0), top - Real(1.0));
        *first = static_cast<int>(f);
        *last = static_cast<int>(l);
    }

    BOLT_HOST_DEVICE inline Setup make_setup(const View& v, const Flat& t) {
        Setup s;
        s.cell = t.cell;
        s.key = t.key;
        s.two_sided = t.two_sided;
        s.cover = t.cover;
        s.varies = t.varies;
        const std::array<Vec3, 3>& p = t.w;
        s.normal = cross(p[1] - p[0], p[2] - p[0]);
        if (length(s.normal) > Real(0.0)) {
            s.unit = (Real(1.0) / length(s.normal)) * s.normal;
            s.off = dot(s.unit, p[0]);
            s.scale = std::max(length(p[0]), length(p[0] - v.origin));
        }
        const bool perspective = v.kind == PencilKind::PERSPECTIVE;
        Vec3 rel[3];
        for (int k = 0; k < 3; ++k) {
            rel[k] = p[static_cast<std::size_t>(k)] - v.origin;
        }
        if (perspective) {
            s.n0 = dot(s.normal, rel[0]);
            s.s0 = dot(s.normal, v.forward);
            s.sx = dot(s.normal, v.ax);
            s.sy = dot(s.normal, v.ay);
            if (s.n0 == Real(0.0)) {
                return s;
            }
            s.sign = s.n0 > Real(0.0) ? Real(1.0) : -Real(1.0);
            s.facing = s.n0 > Real(0.0) ? 1 : -1;
        } else {
            s.s0 = dot(s.normal, v.forward);
            s.n0 = dot(s.normal, rel[0]);
            s.nx = dot(s.normal, v.ax);
            s.ny = dot(s.normal, v.ay);
            if (s.s0 == Real(0.0)) {
                return s;
            }
            s.sign = s.s0 > Real(0.0) ? Real(1.0) : -Real(1.0);
            s.facing = s.s0 > Real(0.0) ? 1 : -1;
        }
        for (int k = 0; k < 3; ++k) {
            const int m = (k + 1) % 3;
            if (perspective) {
                const Vec3 c = cross(rel[k], rel[m]);
                s.e0[k] = dot(c, v.forward);
                s.ex[k] = dot(c, v.ax);
                s.ey[k] = dot(c, v.ay);
            } else {
                const Vec3 edge = p[static_cast<std::size_t>(m)] - p[static_cast<std::size_t>(k)];
                const Vec3 across = cross(v.forward, edge);
                s.e0[k] = dot(v.forward, cross(rel[k], rel[m]));
                s.ex[k] = dot(v.ax, across);
                s.ey[k] = dot(v.ay, across);
            }
            s.owned[k] = owns(s.ex[k], s.ey[k]);
        }
        // The lattice points the triangle's projection reaches.
        if (perspective) {
            Real lambda[3];
            bool all_behind = true, any_behind = false;
            for (int k = 0; k < 3; ++k) {
                lambda[k] = dot(rel[k], v.forward);
                all_behind = all_behind && !(lambda[k] > Real(0.0));
                any_behind = any_behind || !(lambda[k] > Real(0.0));
            }
            if (all_behind) {
                return s;
            }
            if (any_behind) {
                s.i0 = 0;
                s.i1 = v.width - 1;
                s.j0 = 0;
                s.j1 = v.height - 1;
            } else {
                const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
                Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo, blo = alo, bhi = -alo;
                for (int k = 0; k < 3; ++k) {
                    const Real a = dot(rel[k], v.ax) / (lambda[k] * xx);
                    const Real b = dot(rel[k], v.ay) / (lambda[k] * yy);
                    alo = std::min(alo, a);
                    ahi = std::max(ahi, a);
                    blo = std::min(blo, b);
                    bhi = std::max(bhi, b);
                }
                index_range(v.index_i(alo), v.index_i(ahi), v.width, &s.i0, &s.i1);
                index_range(v.index_j(blo), v.index_j(bhi), v.height, &s.j0, &s.j1);
            }
        } else {
            const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
            Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo, blo = alo, bhi = -alo;
            for (int k = 0; k < 3; ++k) {
                const Real a = dot(rel[k], v.ax) / xx, b = dot(rel[k], v.ay) / yy;
                alo = std::min(alo, a);
                ahi = std::max(ahi, a);
                blo = std::min(blo, b);
                bhi = std::max(bhi, b);
            }
            index_range(v.index_i(alo), v.index_i(ahi), v.width, &s.i0, &s.i1);
            index_range(v.index_j(blo), v.index_j(bhi), v.height, &s.j0, &s.j1);
        }
        s.valid = s.i0 <= s.i1 && s.j0 <= s.j1;
        return s;
    }

    // The nearest kept: nearer wins. Of two at one distance (a line through an
    // edge, or two surfaces in contact in one plane) the back side wins, because
    // the line reaches it from inside the cell it travels in, before the cell
    // behind it; then the lower cell and key, so that the result does not depend on
    // the order the triangles come in.
    BOLT_HOST_DEVICE inline bool nearer(Real distance, bool back, const Setup& s, const PencilHit& best) {
        if (distance != best.distance) {
            return distance < best.distance;
        }
        if (best.kind == PencilHit::Kind::NONE) {
            return true;
        }
        const bool best_back = best.side < 0;
        if (back != best_back) {
            return back;
        }
        return s.cell < best.cell || (s.cell == best.cell && s.key < best.key);
    }

    // Whether the triangle lies in the plane (either way up).
    BOLT_HOST_DEVICE inline bool coplanar(const PencilCell::Plane& c, const Setup& s, Real round) {
        Vec3 n = s.unit;
        Real off = s.off;
        if (dot(n, c.normal) < Real(0.0)) {
            n = -n;
            off = -off;
        }
        return length(n - c.normal) <= round && std::abs(off - c.offset) <= round * std::max(s.scale, std::abs(off));
    }

    // Puts the triangle, which overlaps the cell, among the cell's planes.
    BOLT_HOST_DEVICE inline void put_in_cell(PencilCell* cell, const Setup& s, bool covers, Real round) {
        const bool partial = s.cover < Real(1.0) || s.varies;
        cell->partial = cell->partial || partial;
        // After overflow, a new plane cannot be inserted. A matching
        // plane's only possible update is OR-ing in the coverage bit.
        if (cell->overflow && !covers)
            return;
        for (int k = 0; k < cell->count; ++k) {
            // Triangles of one plane share an entry only when they are covered alike: an opaque
            // one is not hidden behind a partly covered one, nor the reverse.
            if (coplanar(cell->plane[k], s, round) && cell->plane[k].cover == s.cover &&
                cell->plane[k].varies == s.varies) {
                cell->plane[k].covered = cell->plane[k].covered || covers;
                return;
            }
        }
        if (cell->count >= PENCIL_CELL_PLANES) {
            cell->overflow = true;
            return;
        }
        PencilCell::Plane& p = cell->plane[cell->count++];
        p.normal = s.unit;
        p.offset = s.off;
        p.covered = covers;
        p.cover = s.cover;
        p.varies = s.varies;
    }

    // Bounds on the distance along the lines through the cell (a +- half_a, b +-
    // half_b) at which they meet the triangle's plane: never narrower than the
    // truth. Where the plane is not met ahead by every corner line, (0, infinity).
    BOLT_HOST_DEVICE inline void cell_bounds(const View& v, const Setup& s, Real a, Real b, Real half_a, Real half_b,
                                             Real* nearest, Real* farthest) {
        constexpr Real inf = std::numeric_limits<Real>::infinity();
        *nearest = Real(0.0);
        *farthest = inf;
        const Real as[4] = {a - half_a, a + half_a, a + half_a, a - half_a};
        const Real bs[4] = {b - half_b, b - half_b, b + half_b, b + half_b};
        if (v.kind == PencilKind::PARALLEL) {
            Real lo = inf, hi = -inf;
            for (int c = 0; c < 4; ++c) {
                const Real t = (s.n0 - as[c] * s.nx - bs[c] * s.ny) / s.s0;
                if (!(t > Real(0.0))) {
                    return;
                }
                lo = std::min(lo, t);
                hi = std::max(hi, t);
            }
            *nearest = lo;
            *farthest = hi;
            return;
        }
        // The meeting points as vectors from the origin: (n0 / S) D.
        Vec3 x[4];
        Real hi = Real(0.0);
        for (int c = 0; c < 4; ++c) {
            const Real denominator = s.s0 + as[c] * s.sx + bs[c] * s.sy;
            if (!(s.sign * denominator > Real(0.0))) {
                return;
            }
            x[c] = (s.n0 / denominator) * (v.forward + as[c] * v.ax + bs[c] * v.ay);
            hi = std::max(hi, length(x[c]));
        }
        // The nearest point of the quadrangle to the origin: the foot of the plane
        // if its direction lies in the cell, else the nearest point of its sides.
        const Real h = std::abs(s.n0) / length(s.normal);
        const Vec3 u = (s.n0 > Real(0.0) ? Real(1.0) : -Real(1.0)) * s.unit;
        const Real along = dot(u, v.forward);
        Real lo = inf;
        if (along > Real(0.0)) {
            const Real fa = dot(u, v.ax) / (along * dot(v.ax, v.ax));
            const Real fb = dot(u, v.ay) / (along * dot(v.ay, v.ay));
            if (std::abs(fa - a) <= half_a && std::abs(fb - b) <= half_b) {
                lo = h;
            }
        }
        for (int c = 0; c < 4 && !(lo == h); ++c) {
            const Vec3& p = x[c];
            const Vec3 d = x[(c + 1) % 4] - p;
            const Real dd = dot(d, d);
            const Real t = dd > Real(0.0) ? std::clamp<Real>(-dot(p, d) / dd, Real(0.0), Real(1.0)) : Real(0.0);
            lo = std::min(lo, length(p + t * d));
        }
        *nearest = lo;
        *farthest = hi;
    }

    // The cell's group of the component (made if there is room).
    BOLT_HOST_DEVICE inline PencilCell::Group* group_for(PencilCell* cell, int comp) {
        for (int k = 0; k < cell->groups; ++k) {
            if (cell->group[k].component == comp) {
                return &cell->group[k];
            }
        }
        if (cell->groups >= PENCIL_CELL_GROUPS) {
            cell->group_overflow = true;
            return nullptr;
        }
        PencilCell::Group* g = &cell->group[cell->groups++];
        g->component = comp;
        return g;
    }


    BOLT_HOST_DEVICE inline void test(const View& v, const Setup& s, int i, int j, Real round, PencilCell& cell,
                                      PencilHit& best, int& covered) {
        const bool perspective = v.kind == PencilKind::PERSPECTIVE;
        const Real a = v.coord_a(i), b = v.coord_b(j), half_a = v.half_a(), half_b = v.half_b();
        const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
        Real e[3], reach[3], slack[3];
        // The cell: does the triangle overlap it (some line through
        // the cell meets the triangle: a bound that never misses),
        // and does it cover its four corners.
        bool overlaps = true, covers = true;
        for (int k = 0; k < 3; ++k) {
            e[k] = s.e0[k] + a * s.ex[k] + b * s.ey[k];
            reach[k] = std::abs(s.ex[k]) * half_a + std::abs(s.ey[k]) * half_b;
            slack[k] = round * (std::abs(s.e0[k]) + std::abs(s.ex[k]) + std::abs(s.ey[k]));
            overlaps = overlaps && s.sign * e[k] + reach[k] + slack[k] >= Real(0.0);
            covers = covers && s.sign * e[k] - reach[k] > slack[k];
        }
        PencilCell::Group* group = nullptr;
        if (overlaps) {
            put_in_cell(&cell, s, covers, round);
            group = group_for(&cell, s.comp);
            if (group != nullptr) {
                // An edge of the surface that is a boundary or a
                // silhouette crosses the cell: the line of its
                // plane through the origin passes within the cell's
                // reach.
                for (int k = 0; k < 3; ++k) {
                    if (((s.cut >> k) & 1u) != 0 && std::abs(e[k]) <= reach[k] + slack[k]) {
                        group->open = true;
                    }
                }
                Real nearest, farthest;
                cell_bounds(v, s, a, b, half_a, half_b, &nearest, &farthest);
                group->nearest = std::min(group->nearest, nearest);
                group->farthest = std::max(group->farthest, farthest);
            }
        }
        bool inside = true;
        for (int k = 0; k < 3 && inside; ++k) {
            inside = e[k] == Real(0.0) ? s.owned[k] : s.sign * e[k] > Real(0.0);
        }
        if (!inside) {
            return;
        }
        Real distance, denominator;
        if (perspective) {
            denominator = s.s0 + a * s.sx + b * s.sy;
            if (!(s.sign * denominator > Real(0.0))) {
                return;
            }
            distance = std::sqrt(Real(1.0) + a * a * xx + b * b * yy) * (s.n0 / denominator);
        } else {
            denominator = s.s0;
            const Real t = (s.n0 - a * s.nx - b * s.ny) / denominator;
            if (!(t > Real(0.0))) {
                return;
            }
            distance = t;
        }
        ++covered;
        if (group != nullptr && group->sheets < 2) {
            group->sheets += 1;
        }

        // The line runs against the normal (denominator below 0):
        // the front side is met.
        const bool front = denominator < Real(0.0);
        if (!nearer(distance, !front, s, best)) {
            return;
        }
        const Vec3 n = (Real(1.0) / length(s.normal)) * s.normal;
        best.kind = front || s.two_sided ? PencilHit::Kind::SURFACE : PencilHit::Kind::ABSORBED;
        best.cell = s.cell;
        best.key_known = true;
        best.key = s.key;
        best.distance = distance;
        best.side = front ? 1 : -1;
        best.normal = front ? n : -n;
    }
}  // namespace bolt::read2
