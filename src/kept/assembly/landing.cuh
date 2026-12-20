// One independent landing per adaptive leaf. Bounds are capacity limits only.
// On any overflow the caller discards the entire leaf and uses unrestricted land().
#pragma once
#include "candidate.cuh"
#include "src/kept/table/overlap.cuh"

namespace bolt::assembly2 {
#define HD BOLT_HOST_DEVICE inline
    using assembly_gpu::Point;
    HD Point pt(Vec2 a) {
        return {float(a.x), float(a.y)};
    }
    HD Vec2 vec(Point a) {
        return {float(a.x), float(a.y)};
    }
    constexpr int vertices = 12, fragments = 32, hits = 4096, classes = 65;
    struct Face {
        Vec3 o, u, v, n;
        int first, count, grid, nu, nv;
        HD Vec3 point(Vec2 p) const { return o + p.x * u + p.y * v; }
        HD Vec2 coords(Vec3 p) const { return {dot(p - o, u) / dot(u, u), dot(p - o, v) / dot(v, v)}; }
    };
    struct Scene {
        assembly_gpu::Geometry geo;
        const Face* faces;
        const Vec3* corners;
        const int *offsets, *ids;
        Real merge, sliver, touch;
    };
    struct Sender {
        int piece, face;
        Vec2 centre, median;
        Frame frame;
        Real pad;
    };
    struct Query {
        Vec3 d;
        int begin, end;
    };
    struct Hit {
        int piece;
        Real mass;
        Vec2 offset;
    };
    // Interleave the first hits across lanes. Only dense leaves claim
    // additional blocks from the spare half of the chunk's scratch.
    struct HitList {
        static constexpr int common = 128;
        Hit *head, *tail;
        int stride;
        int* allocated;
        int available;
        int blocks[hits / common - 1];
        HD int offset(int i) const {
#ifdef __CUDA_ARCH__
            return blocks[i / common - 1] + i % common;
#else
            return i - common;
#endif
        }
        HD bool push(int i, Hit hit) {
            if (i < common)
                head[i * stride] = hit;
            else {
                if (i == hits)
                    return false;
#ifdef __CUDA_ARCH__
                if (i % common == 0) {
                    int start = atomicAdd(allocated, common);
                    if (start + common > available)
                        return false;
                    blocks[i / common - 1] = start;
                }
#endif
                tail[offset(i)] = hit;
            }
            return true;
        }
        HD Hit operator[](int i) const { return i < common ? head[i * stride] : tail[offset(i)]; }
    };
    struct Group {
        int face;
        Real quarter[4];
    };
    enum Retry { OK, SOURCE, SHADOW, RECEIVERS, FRAGMENTS, CUT, GROUPS, OVERLAP, HITS, RETRY_TYPES };
    struct Result {
        int tested;
        Retry reason;
        int count, groups, receivers, idle, splits, empty, tests;
        Real sink, lost, mass, depth;
        Vec2 sink_pos, lost_pos;
        int groupStart;
        int start;
    };
    struct Plane {
        Vec2 n, q;
        HD Real value(Vec2 p) const { return dot(n, p - q); }
    };
    struct Depth {
        Real h;
        Vec2 g;
        HD Plane plane(Vec2 at) const { return {g, at - (h / dot(g, g)) * g}; }
        HD Real value(Vec2 at, Vec2 p) const { return h + dot(g, p - at); }
    };
    struct Bounds {
        Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
        HD void add(Vec2 p) {
            if (p.x < lo.x)
                lo.x = p.x;
            if (p.y < lo.y)
                lo.y = p.y;
            if (p.x > hi.x)
                hi.x = p.x;
            if (p.y > hi.y)
                hi.y = p.y;
        }
        HD bool misses(Vec2 a, Vec2 b) const { return hi.x < a.x || hi.y < a.y || lo.x > b.x || lo.y > b.y; }
    };
    HD bool close(Vec2 a, Vec2 b, Real eps) {
        return fabsf(a.x - b.x) <= eps && fabsf(a.y - b.y) <= eps;
    }
    struct Poly {
        Point p[vertices];
        int n = 0;
        HD Vec2 operator[](int i) const { return vec(p[i]); }
        HD bool push(Vec2 x) {
            if (n == vertices)
                return false;
            p[n++] = pt(x);
            return true;
        }
        HD Real area() const {
            Real s = 0;
            for (int i = 1; i + 1 < n; i++)
                s += cross(vec(p[i]) - vec(p[0]), vec(p[i + 1]) - vec(p[0]));
            return 0.5f * s;
        }
        HD Bounds bounds() const {
            Bounds b;
            for (int i = 0; i < n; i++)
                b.add(vec(p[i]));
            return b;
        }
        HD void reverse() {
            for (int i = 0; i < n / 2; i++) {
                Point q = p[i];
                p[i] = p[n - 1 - i];
                p[n - 1 - i] = q;
            }
        }
        HD void tidy(Real merge) {
            Bounds b = bounds();
            const Real eps = merge * fmaxf(b.hi.x - b.lo.x, b.hi.y - b.lo.y);
            int m = 0;
            for (int i = 0; i < n; i++)
                if (!m || !close(vec(p[i]), vec(p[m - 1]), eps))
                    p[m++] = p[i];
            while (m > 1 && close(vec(p[m - 1]), vec(p[0]), eps))
                --m;
            n = m < 3 ? 0 : m;
        }
        HD bool clip(Plane h, Real merge, Poly& out) const {
            out.n = 0;
            for (int i = 0; i < n; i++) {
                Vec2 a = vec(p[i]), b = vec(p[(i + 1) % n]);
                Real fa = h.value(a), fb = h.value(b);
                if (fa >= 0 && !out.push(a))
                    return false;
                if ((fa >= 0) != (fb >= 0) && !out.push(a + (fa / (fa - fb)) * (b - a)))
                    return false;
            }
            out.tidy(merge);
            return true;
        }
        HD Vec2 centroid() const {
            Vec2 m{};
            Real twice = 0;
            for (int i = 0; i < n; i++) {
                Vec2 a = vec(p[i]), b = vec(p[(i + 1) % n]);
                Real s = cross(a, b);
                twice += s;
                m = m + s * (a + b);
            }
            return twice == 0 ? vec(p[0]) : (1.f / (3.f * twice)) * m;
        }
    };
    struct Fragment {
        Poly poly;
        int face = -1, owner = -1;
        Depth depth{};
    };
    struct List {
        Fragment items[fragments];
        int n = 0;
        HD bool add(const Poly& p, const Fragment& owner) {
            if (n == fragments)
                return false;
            auto& f = items[n++];
            f.poly = p;
            f.face = owner.face;
            f.owner = owner.owner;
            f.depth = owner.depth;
            return true;
        }
    };
    // Preserve the original plane order, including the first no-cut tidy.
    template<class Destination>
    HD bool split(const Fragment& f, const Fragment& r, Vec2 at, Real merge, Destination& dst, Result& out) {
        Depth nearer{f.depth.h - r.depth.h, f.depth.g - r.depth.g};
        bool cut = false;
        if (f.owner >= 0) {
            if (dot(nearer.g, nearer.g) == 0) {
                if (nearer.h <= 0)
                    return dst.add(f.poly, f);
            } else {
                for (int i = 0; i < f.poly.n; i++)
                    cut = cut || nearer.value(at, f.poly[i]) > 0;
                if (!cut)
                    return dst.add(f.poly, f);
            }
        }
        ++out.splits;
        Poly rest = f.poly;
        bool front = dot(r.depth.g, r.depth.g) != 0;
        for (int i = 0; i < r.poly.n + front + cut && rest.n; i++) {
            Plane h;
            if (i < r.poly.n) {
                Vec2 a = r.poly[i], e = r.poly[(i + 1) % r.poly.n] - a;
                h = {{-e.y, e.x}, a};
            } else
                h = (i == r.poly.n && front ? r.depth : nearer).plane(at);
            Real lo = INFINITY, hi = -INFINITY;
            for (int j = 0; j < rest.n; j++) {
                Real x = h.value(rest[j]);
                lo = fminf(lo, x);
                hi = fmaxf(hi, x);
            }
            if (lo >= 0) {
                if (!i)
                    rest.tidy(merge);
                continue;
            }
            Poly outside;
            if (hi < 0) {
                outside = rest;
                outside.tidy(merge);
                rest.n = 0;
            } else {
                out.reason = CUT;
                if (!rest.clip({-1.f * h.n, h.q}, merge, outside))
                    return false;
                Poly inside;
                if (!rest.clip(h, merge, inside))
                    return false;
                rest = inside;
            }
            out.reason = FRAGMENTS;
            if (outside.area() > 0 && !dst.add(outside, f))
                return false;
        }
        if (rest.area() > 0)
            return dst.add(rest, r);
        ++out.empty;
        return true;
    }
    HD bool quarters(const Fragment& f, Vec2 m, Real merge, Real area, Result& out, Group* group) {
        int j = 0;
        while (j < out.groups && group[j].face != f.face)
            ++j;
        if (j == classes) {
            out.reason = GROUPS;
            return false;
        }
        if (j == out.groups)
            group[out.groups++] = {f.face, {}};
        Bounds b = f.poly.bounds();
        for (int k = 0; k < 4; k++) {
            bool x = k & 1, y = k & 2;
            if ((x ? b.hi.x <= m.x : b.lo.x >= m.x) || (y ? b.hi.y <= m.y : b.lo.y >= m.y))
                continue;
            Poly a, c;
            const Poly* p = &f.poly;
            if (!(x ? b.lo.x >= m.x : b.hi.x <= m.x)) {
                if (!p->clip({{x ? 1.f : -1.f, 0}, {m.x, 0}}, merge, a))
                    return false;
                p = &a;
            }
            if (!(y ? b.lo.y >= m.y : b.hi.y <= m.y)) {
                if (!p->clip({{0, y ? 1.f : -1.f}, {0, m.y}}, merge, c))
                    return false;
                p = &c;
            }
            group[j].quarter[k] += fabsf(p->area()) / area;
        }
        return true;
    }
    HD int interval(Real v, int n) {
        return v <= 0 ? 0 : v >= 1 ? n - 1 : static_cast<int>(floorf(v * n));
    }
    template <bool tiled, bool defer = false, class Output>
    HD bool distribute(Scene s, const Face& from, Vec2 at, Vec2 centre, Vec3 d, Real area, const Fragment& f,
                       Result& out, Output& output) {
        const Poly& p = f.poly;
        Real share = fabsf(p.area()) / area;
        Vec2 moment = share * (p.centroid() - centre);
        if (f.owner < 0) {
            out.sink += share;
            out.sink_pos = out.sink_pos + moment;
            return true;
        }
        if (share < s.sliver) {
            out.lost += share;
            out.lost_pos = out.lost_pos + moment;
            return true;
        }
        const Face& to = s.faces[f.face];
        Real depth = 0;
        Poly there;
        for (int j = 0; j < p.n; j++) {
            Real t = f.depth.value(at, p[j]);
            depth += t;
            there.push(to.coords(from.point(p[j]) + t * d));
        }
        out.mass += share;
        out.depth += share * (depth / p.n);
        int ia = 1, ib = 2;
        Real best = 0;
        for (int i = 1; i < p.n; i++)
            for (int j = i + 1; j < p.n; j++) {
                Real a = fabsf(cross(p[i] - p[0], p[j] - p[0]));
                if (a > best) {
                    best = a;
                    ia = i;
                    ib = j;
                }
            }
        assembly_gpu::Projection q;
        q.x0 = pt(p[0]);
        q.xu = pt(p[ia] - p[0]);
        q.xv = pt(p[ib] - p[0]);
        q.y0 = pt(there[0]);
        q.yu = pt(there[ia] - there[0]);
        q.yv = pt(there[ib] - there[0]);
        q.determinant = assembly_gpu::cross(q.yu, q.yv);
        if (there.area() < 0)
            there.reverse();
        q.area = fabsf(there.area());
        if (q.area <= 0 || !(best > 0) || q.determinant == 0) {
            out.lost += share;
            out.lost_pos = out.lost_pos + moment;
            return true;
        }
        Bounds b = there.bounds();
        q.lo = pt(b.lo);
        q.hi = pt(b.hi);
        q.size = there.n;
        for (int j = 0; j < q.size; j++)
            q.vertices[j] = there.p[j];
        if constexpr (defer)
            return output.queue(s, to, q, moment);
        Real landed = 0;
        Vec2 moved{};
        for (int v = interval(b.lo.y, to.nv); v <= interval(b.hi.y, to.nv); v++) {
            for (int u = interval(b.lo.x, to.nu); u <= interval(b.hi.x, to.nu); u++) {
                int g = to.grid + v * to.nu + u;
                for (int j = s.offsets[g]; j < s.offsets[g + 1]; j++) {
                    int id = s.ids[j];
#if defined(BOLT_ASSEMBLY_TELEMETRY) && defined(__CUDA_ARCH__)
                    telemetry::sample(1);
#endif
                    auto h = assembly_gpu::evaluate<tiled ? 16 : 64, tiled>(s.geo, q, id);
                    if (h.tested < 0) {
                        out.reason = OVERLAP;
                        return false;
                    }
                    out.tests += h.tested;
                    if (h.area <= s.touch * fminf(s.geo.pieces[id].area, q.area))
                        continue;
                    landed += h.area;
                    Real fraction = share * (h.area / q.area);
                    Vec2 offset = (1.f / h.area) * vec(h.moment) - centre;
                    moved = moved + fraction * offset;
                    if (!output.push(out.count, {id, fraction, offset})) {
                        out.reason = HITS;
                        return false;
                    }
                    ++out.count;
                }
            }
        }
        out.lost += share * (1.f - landed / q.area);
        out.lost_pos = out.lost_pos + (moment - moved);
        return true;
    }

    // Return -1 on vertex overflow, 0 for a rejected receiver and 1 on success.
    HD int project(Scene s, const Face& from, Vec3 d, Vec3 at3, Real dne, Fragment& r) {
        const Face& to = s.faces[r.face];
        Real dn = dot(d, to.n);
        if (!(dn < 0))
            return 0;
        Real ahead = -INFINITY;
        for (int j = 0; j < to.count; j++) {
            Vec3 x = s.corners[to.first + j];
            Real back = dot(x - at3, from.n) / dne;
            if (back > ahead)
                ahead = back;
            if (!r.poly.push(from.coords(x - back * d)))
                return -1;
        }
        if (!(ahead > 0))
            return 0;
        if (r.poly.area() < 0)
            r.poly.reverse();
        r.depth = {dot(to.o - at3, to.n) / dn, {-dot(from.u, to.n) / dn, -dot(from.v, to.n) / dn}};
        return !(dot(r.depth.g, r.depth.g) == 0 && r.depth.h <= 0);
    }

    template <bool tiled = false, class Output>
    HD bool evaluate(Scene s, Sender src, Query query, const Candidate* candidates, Result& out, Output& output,
                     Group* group) {
        out.reason = SOURCE;
        const Cone cone(src.frame, query.d, src.pad);
        out.count = out.groups = out.receivers = out.idle = out.splits = out.empty = out.tests = 0;
        out.sink = out.lost = out.mass = out.depth = 0;
        out.sink_pos = out.lost_pos = {};
        const auto& piece = s.geo.pieces[src.piece];
        if (piece.begin == piece.end || s.geo.polygons[piece.begin] == s.geo.polygons[piece.begin + 1])
            return false;
        // Receiver projection depends on the first vertex of the piece,
        // not on which of its source polygons is being subdivided.
        const Vec2 at = vec(s.geo.vertices[s.geo.polygons[piece.begin]]);
        const Face& from = s.faces[src.face];
        const Vec3 at3 = from.point(at), d = query.d;
        const Real dne = dot(d, from.n);
        if (!dne)
            return false;
        constexpr int cached = 16;
        Fragment shadows[cached];
        Bounds boxes[64];
        int faces[64];
        out.tested = 0;
        for (int i = query.begin; i < query.end; i++) {
            if (!cone.keeps(candidates[i]))
                continue;
            ++out.tested;
            Fragment r;
            r.face = candidates[i].face;
            out.reason = SHADOW;
            const int accepted = project(s, from, d, at3, dne, r);
            if (accepted < 0)
                return false;
            if (!accepted)
                continue;
            Bounds b = r.poly.bounds();
            if (b.misses(vec(piece.lo), vec(piece.hi)))
                continue;
            out.reason = RECEIVERS;
            if (out.receivers == 64)
                return false;
            r.owner = out.receivers++;
            boxes[r.owner] = b;
            faces[r.owner] = r.face;
            if (r.owner < cached)
                shadows[r.owner] = r;
        }

        // Each pass replaces each fragment by a contiguous ordered list.
        // Walking that tree in depth-first order emits the very same sequence
        // of terminal fragments, but only pending siblings occupy storage.
        unsigned long long took = 0;
        List todo;
        int resume[fragments];
        for (auto poly = piece.begin; poly < piece.end; ++poly) {
            todo.n = 1;
            resume[0] = 0;
            auto& start = todo.items[0];
            start = Fragment{};
            out.reason = SOURCE;
            for (auto j = s.geo.polygons[poly]; j < s.geo.polygons[poly + 1]; j++)
                if (!start.poly.push(vec(s.geo.vertices[j])))
                    return false;
            if (start.poly.n < 3)
                return false;
            while (todo.n) {
                Fragment f = todo.items[--todo.n];
                Bounds b = f.poly.bounds();
                int j = resume[todo.n];
                for (; j < out.receivers; ++j) {
                    if (b.misses(boxes[j].lo, boxes[j].hi))
                        continue;
                    Fragment extra;
                    if (j >= cached) {
                        extra.face = faces[j];
                        extra.owner = j;
                        out.reason = SHADOW;
                        if (project(s, from, d, at3, dne, extra) != 1)
                            return false;
                    }
                    const int base = todo.n;
                    out.reason = FRAGMENTS;
#if defined(BOLT_ASSEMBLY_TELEMETRY) && defined(__CUDA_ARCH__)
                    telemetry::sample(1);
#endif
                    if (!split(f, j < cached ? shadows[j] : extra, at, s.merge, todo, out))
                        return false;
                    if (base == todo.n)
                        break;
                    // Continue with the first child. Stack the others last to first.
                    f = todo.items[base];
                    b = f.poly.bounds();
                    --todo.n;
                    if (base != todo.n) {
                        todo.items[base] = todo.items[todo.n];
                        for (int l = base + 1, h = todo.n - 1; l < h; ++l, --h) {
                            Fragment tmp = todo.items[l];
                            todo.items[l] = todo.items[h];
                            todo.items[h] = tmp;
                        }
                        for (int k = base; k < todo.n; ++k)
                            resume[k] = j + 1;
                    }
                }
                if (j != out.receivers)
                    continue;
                if (f.owner >= 0)
                    took |= 1ull << f.owner;
                out.reason = CUT;
                if (!quarters(f, src.median, s.merge, piece.area, out, group))
                    return false;
                if (!distribute<tiled>(s, from, at, src.centre, d, piece.area, f, out, output))
                    return false;
            }
        }
        out.reason = OK;
        out.idle = out.receivers;
        for (; took; took &= took - 1)
            --out.idle;
        return true;
    }
#undef HD
}  // namespace bolt::assembly2
