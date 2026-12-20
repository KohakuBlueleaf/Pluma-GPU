#pragma once
#include "landing.cuh"

namespace bolt::assembly2 {
#define WD BOLT_HOST_DEVICE inline
    struct Zone {
        Vec3 lo, hi;
        int begin, end;
    };
    struct Wall {
        Vec3 normal, point;
    };
    struct Root {
        Vec3 origin;
        Frame frame;
        unsigned long long regions;
        int piece;
    };
    struct Patch {
        Vec3 local[5];
        int radial, tangent, slot;
        WD Vec3 direction(Frame frame, int i) const {
            auto d = local[i];
            return d.x * frame.t1 + d.y * frame.t2 + d.z * frame.m;
        }
    };
    struct Item {
        int square, patch;
    };
    struct Run {
        int first, count;
    };
    struct Rays {
        int visits, lines, finds;
    };
    struct Decision {
        Scene scene;
        const Zone* zones;
        const Wall* walls;
        const Real* units;
        Real c, tie, reach, settle;

        WD bool box(const Zone& z, Vec3 x, Vec3 w) const {
            Real enter = 0, leave = INFINITY;
            for (int i = 0; i < 3; ++i) {
                if (w[i] == 0) {
                    if (x[i] < z.lo[i] || x[i] > z.hi[i])
                        return false;
                    continue;
                }
                Real a = (z.lo[i] - x[i]) / w[i], b = (z.hi[i] - x[i]) / w[i];
                enter = fmaxf(enter, fminf(a, b));
                leave = fminf(leave, fmaxf(a, b));
                if (enter > leave)
                    return false;
            }
            return true;
        }

        WD int first(const Root& root, Vec3 w, Rays& n) const {
            ++n.lines;
            int best = -1;
            Real distance = INFINITY;
            for (auto mask = root.regions; mask; mask &= mask - 1) {
#ifdef __CUDA_ARCH__
                int r = __ffsll(mask) - 1;
#else
                int r = __builtin_ctzll(mask);
#endif
                const auto& z = zones[r];
                if (!box(z, root.origin, w))
                    continue;
                Real enter = 0, leave = INFINITY;
                int face = -1;
                for (int i = z.begin; i < z.end; ++i) {
                    const auto& p = walls[i];
                    Real dn = dot(w, p.normal);
                    Vec3 delta = p.point - root.origin;
                    Real h = dot(delta, p.normal);
                    if (fabsf(dn) <= reach) {
                        if (h < -reach * length(delta)) {
                            face = -1;
                            break;
                        }
                    } else if (dn < 0) {
                        if (h / dn > enter) {
                            enter = h / dn;
                            face = i;
                        }
                    } else
                        leave = fminf(leave, h / dn);
                    if (enter >= leave || enter >= distance)
                        break;
                }
                if (face >= 0 && enter < leave && enter < distance) {
                    best = face;
                    distance = enter;
                }
            }
            return best;
        }

        // find_entry's closed, half-open and rounding-gap tie rules. Only
        // the piece area is needed here, independent of the angular index.
        WD int locate(const Face& f, Vec2 st, Vec3 d) const {
            if (!(st.x >= 0 && st.x <= 1 && st.y >= 0 && st.y <= 1) || dot(d, f.n) == 0)
                return -1;
            int g = f.grid + interval(st.y, f.nv) * f.nu + interval(st.x, f.nu);
            int begin = scene.offsets[g], end = scene.offsets[g + 1];
            int closed = 0, found = -1, open = 0, half = -1, nearest = -1;
            Real best = -INFINITY;
            for (int j = begin; j < end; ++j) {
                int id = scene.ids[j];
                const auto& p = scene.geo.pieces[id];
                if (end == begin + 1 && units[id] > 0 && st.x >= p.lo.x && st.x <= p.hi.x && st.y >= p.lo.y &&
                    st.y <= p.hi.y)
                    return id;
                Real margin = -INFINITY;
                bool holds = false;
                for (auto k = p.begin; k < p.end; ++k) {
                    auto start = scene.geo.polygons[k], stop = scene.geo.polygons[k + 1];
                    bool ok = stop - start >= 3;
                    Real m = INFINITY;
                    for (auto l = start; l < stop; ++l) {
                        Vec2 a = vec(scene.geo.vertices[l]);
                        Vec2 b = vec(scene.geo.vertices[l + 1 == stop ? start : l + 1]);
                        Vec2 e = b - a;
                        if (e.x == 0 && e.y == 0)
                            continue;
                        Real o = a.x < b.x || (a.x == b.x && a.y < b.y) ? cross(e, st - a) : -cross(a - b, st - b);
                        Real len = sqrtf(dot(e, e));
                        if (len)
                            m = fminf(m, o / len);
                        ok = ok && (o > 0 || (o == 0 && (e.y < 0 || (e.y == 0 && e.x > 0))));
                    }
                    margin = fmaxf(margin, m);
                    holds |= ok;
                }
                if (margin >= 0) {
                    ++closed;
                    found = id;
                }
                if (holds) {
                    ++open;
                    half = id;
                }
                if (margin > best) {
                    best = margin;
                    nearest = id;
                }
            }
            if (closed == 1)
                return found;
            if (closed > 1 && open == 1)
                return half;
            return best >= -settle / (f.nu > f.nv ? f.nu : f.nv) ? nearest : -1;
        }

        WD Real move(const Root& root, const Patch& a, int i, Vec3 d, int face, Real& unit, Rays& n) const {
            Vec3 v = a.direction(root.frame, i), w = a.direction(root.frame, i + 1);
            if (first(root, v, n) != face || first(root, w, n) != face)
                return INFINITY;
            if (face < 0)
                return 0;
            const auto& f = scene.faces[face];
            Real h = dot(f.o - root.origin, f.n);
            if (unit < 0) {
                ++n.finds;
                Vec3 at = root.origin + (h / dot(d, f.n)) * d;
                int p = locate(f, f.coords(at), d);
                unit = p >= 0 ? fabsf(units[p]) : sqrtf(length(f.u) * length(f.v) / (Real(f.nu) * f.nv));
            }
            return length((h / dot(v, f.n)) * v - (h / dot(w, f.n)) * w) / unit;
        }
        WD int parts(Real m, int room) const {
            Real ratio = m / c * (1.f - tie);
            if (!(ratio > 1) || room < 2)
                return 1;
            if (ratio == INFINITY)
                return 2;
            return ratio >= room ? room : int(ceilf(ratio));
        }
        // A terminal is the complement of twice its template ID plus
        // the cap flag. A split names one ordered range of child templates.
        WD int choose(const Root& root, const Patch& a, int id, Rays& n) const {
            n = {1, 0, 0};
            if (!(c > 0))
                return ~(2 * id);
            Vec3 d = a.direction(root.frame, 0);
            int f = first(root, d, n);
            Real unit = -1;
            Real mr = a.radial > 1 ? move(root, a, 1, d, f, unit, n) : 0;
            Real mt = a.tangent > 1 ? move(root, a, 3, d, f, unit, n) : 0;
            int tr = parts(mr, a.radial), tt = parts(mt, a.tangent);
            if (tr > 1 || tt > 1)
                return a.slot + (tr - 1) * a.tangent + tt - 1;
            if (a.radial < 2)
                mr = move(root, a, 1, d, f, unit, n);
            if (a.tangent < 2)
                mt = move(root, a, 3, d, f, unit, n);
            Real cap = c * (1.f - tie);
            return ~(2 * id + int(mr > cap || mt > cap));
        }
    };
#undef WD
}  // namespace bolt::assembly2
