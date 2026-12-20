// Shared by the CUDA kernel and the host-only geometry verification build.
// Preserve channels.cpp, PieceTree and RegionContent operation and tie order.
// Uncertain hits (partial coverage, channel near misses) go to the original walk.
#pragma once

#include <cmath>
#include <cfloat>
#include "bolt/core/keyed.hpp"
#include "bolt/backend/carry/region_interval.hpp"
#include "geometry.hpp"

#ifdef __CUDACC__
#define WALK __device__ inline
#else
#define WALK inline
#endif

namespace bolt::kept_gpu {
    WALK Vec3 local(const Cell& c, Vec3 v) {
        return {dot(v, c.x), dot(v, c.y), dot(v, c.z)};
    }
    WALK Vec2 coords(const Face& f, Vec3 p) {
        const Vec3 v = p - f.origin;
        return {dot(v, f.u) / dot(f.u, f.u), dot(v, f.v) / dot(f.v, f.v)};
    }
    WALK Real margin(const Geometry& g, const Face& f, Vec2 p) {
        Real m = INFINITY;
        for (int i = f.polygon; i < f.end; ++i) {
            const Vec2 a = g.polygons[i], b = g.polygons[i + 1 == f.end ? f.polygon : i + 1];
            const Vec2 e = b - a;
            const Real len = sqrtf(dot(e, e));
            if (len == 0)
                continue;
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            const Real d = (forward ? cross(e, p - a) : -cross(a - b, p - b)) / len;
            if (d < m)
                m = d;
        }
        return m;
    }
    // A pass in the read uses Carrier::across before Carrier::first_region.
    // A shared face is closed, including the keyed tie at a shared edge. A
    // region touched tangentially in empty space has no interval and loses.
    WALK void cross_region(const Geometry& g, const Query& q, Bundle b, Hit& result) {
        std::uint64_t rank = 0;
        for (int i = b.first; i < b.end; ++i) {
            const Face& f = g.faces[g.listed[i]];
            const Cell& c = g.cells[f.cell];
            const Vec2 st = coords(f, local(c, q.point - c.origin));
            const auto r = mix64(q.key ^ mix64(static_cast<std::uint64_t>(f.cell) + 1));
            if (margin(g, f, st) >= 0 && (result.cell < 0 || r < rank)) {
                rank = r;
                result.cell = f.cell;
                result.face = f.local;
                result.point = q.point;
                result.st = st;
            }
        }
        if (result.cell >= 0) {
            return;
        }
        result.empty = true;
        Real best = INFINITY;
        for (int i = 0; i < b.regions; ++i) {
            if (i == q.cell) {
                continue;
            }
            const Cell& c = g.cells[i];
            RegionInterval interval;
            bool inside = true;
            for (int j = c.face; j < c.end; ++j) {
                const Face& f = g.faces[j];
                if (!interval.clip(f.local, f.world, f.outward, q.point, q.direction)) {
                    inside = false;
                    break;
                }
            }
            if (!inside || !interval.enters() || interval.distance() > best) {
                continue;
            }
            const auto r = mix64(q.key ^ mix64(static_cast<std::uint64_t>(i) + 1));
            if (interval.distance() < best || r < rank) {
                rank = r;
                best = interval.distance();
                result.cell = i;
                result.face = interval.face;
            }
        }
        if (result.cell >= 0) {
            const Cell& c = g.cells[result.cell];
            result.distance = best;
            result.point = q.point + best * q.direction;
            result.st = coords(g.faces[c.face + result.face], local(c, result.point - c.origin));
        }
    }

    WALK bool next(const Geometry& g, const Query& q, Hit& result) {
        const Bundle b = g.bundles[q.bundle];
        if (b.regions >= 0) {
            cross_region(g, q, b, result);
            return true;
        }
        if (b.twin >= 0) {
            const Face& f = g.faces[b.twin];
            const Cell& c = g.cells[f.cell];
            result.cell = f.cell;
            result.face = f.local;
            result.point = q.point;
            result.st = coords(f, local(c, q.point - c.origin));
            return true;
        }
        Real best = INFINITY, miss = INFINITY;
        std::uint64_t rank = 0;
        for (int i = b.first; i < b.end; ++i) {
            const Face& f = g.faces[g.listed[i]];
            const Real dn = dot(q.direction, f.outward);
            if (!(dn < 0))
                continue;
            const Real t = dot(f.world - q.point, f.outward) / dn;
            if (!(t >= 0) || t > best)
                continue;
            const Cell& c = g.cells[f.cell];
            const Vec3 p = q.point + t * q.direction;
            const Vec2 st = coords(f, local(c, p - c.origin));
            const Real m = margin(g, f, st);
            if (m < 0) {
                if (m >= -g.channel_pad && t < miss)
                    miss = t;
                continue;
            }
            const auto r = mix64(q.key ^ mix64(static_cast<std::uint64_t>(f.cell) + 1));
            if (t < best || r < rank) {
                best = t;
                rank = r;
                result.cell = f.cell;
                result.face = f.local;
                result.point = p;
                result.st = st;
            }
        }
        return !(miss < best);
    }

    WALK bool inside(Vec2 q, const Vec2* p) {
        const Real area = cross(p[1] - p[0], p[2] - p[0]);
        const Real sign = area > 0 ? 1 : -1;
        for (int i = 0; i < 3; ++i)
            if (sign * cross(p[(i + 1) % 3] - p[i], q - p[i]) < 0)
                return false;
        return area != 0;
    }

    WALK Real distance_to(Vec3 o, Vec3 d, const Vec3* p) {
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0], h = cross(d, e2);
        const Real det = dot(e1, h);
        if (det == 0)
            return 0;
        const Real inv = 1.0f / det;
        const Vec3 s = o - p[0];
        const Real u = dot(s, h) * inv;
        if (u < 0 || u > 1)
            return 0;
        const Vec3 q = cross(s, e1);
        const Real v = dot(d, q) * inv;
        if (v < 0 || u + v > 1)
            return 0;
        return dot(e2, q) * inv;
    }

    WALK bool reaches(const TraceNode& n, Vec3 o, Vec3 inv, Real best) {
        Real lo = -INFINITY, hi = INFINITY;
        for (int i = 0; i < 3; ++i) {
            Real a = (n.lo[i] - o[i]) * inv[i], b = (n.hi[i] - o[i]) * inv[i];
            if (a != a || b != b)
                continue;
            if (a > b) {
                const Real t = a;
                a = b;
                b = t;
            }
            if (a > lo)
                lo = a;
            if (b < hi)
                hi = b;
        }
        return lo <= hi && hi >= 0 && lo <= best;
    }

    WALK bool on_face(const Geometry& g, const Cell& c, const Face& f, bool back, LineMeeting& m) {
        for (int i = f.first; i < f.last; ++i) {
            const int index = g.in_face[i];
            const TracePiece& p = g.pieces[c.piece + index];
            if ((back && p.back_across) || !inside(m.st, p.st))
                continue;
            if (p.partial)
                return false;
            if (back && !p.two_sided) {
                const Real t = m.distance;
                m = {};
                m.distance = t;
            } else {
                m.kind = LineMeeting::Kind::SURFACE;
                m.piece = index;
                m.back = back;
            }
            break;
        }
        return true;
    }

    WALK bool content(const Geometry& g, const Cell& c, int face, Vec2 st, int piece, Vec3 o, Vec3 d, LineMeeting& m) {
        int skip = -1;
        if (face >= 0) {
            const Face& f = g.faces[c.face + face];
            o = f.origin + st.x * f.u + st.y * f.v;
            m.face = face;
            m.st = st;
            m.point = o;
            if (!on_face(g, c, f, false, m))
                return false;
            if (m.piece >= 0)
                return true;
            m = {};
        } else if (piece >= 0) {
            const TracePiece& p = g.pieces[c.piece + piece];
            skip = p.plane;
            if (p.face >= 0) {
                const Face& f = g.faces[c.face + p.face];
                if (dot(d, f.normal) > 0) {
                    m.kind = LineMeeting::Kind::EXIT;
                    m.point = o;
                    m.face = p.face;
                    m.st = coords(f, o);
                    return true;
                }
                if (!p.two_sided)
                    return true;
            }
        }
        Real leave = INFINITY;
        int exit = -1;
        for (int i = c.face; i < c.end; ++i) {
            const Face& f = g.faces[i];
            const Real dn = dot(d, f.normal);
            if (!(dn > 0))
                continue;
            const Real t = dot(f.origin - o, f.normal) / dn;
            if (t < leave) {
                leave = t;
                exit = i;
            }
        }
        if (exit < 0)
            return true;
        Real best = leave > 0 ? leave : 0;
        int found = -1;
        if (c.tree) {
            const Vec3 inv{Real(1.0f / d.x), Real(1.0f / d.y), Real(1.0f / d.z)};
            // Median split, four members per leaf, signed 32-bit member count.
            int stack[32], top = 1;
            stack[0] = 0;
            while (top > 0) {
                const TraceNode& n = g.nodes[c.node + stack[--top]];
                if (!reaches(n, o, inv, best))
                    continue;
                if (n.count == 0) {
                    if (top > 30)
                        return false;
                    stack[top++] = n.first;
                    stack[top++] = n.second;
                } else {
                    for (int k = 0; k < n.count; ++k) {
                        const int i = g.members[c.member + n.first + k];
                        const TracePiece& p = g.pieces[c.piece + i];
                        if (p.plane == skip || p.plane == -1)
                            continue;
                        const Real t = distance_to(o, d, p.p);
                        if (t > 0 && (t < best || (t == best && i < found))) {
                            found = i;
                            best = t;
                        }
                    }
                }
            }
        }
        m.distance = best;
        if (found >= 0) {
            const TracePiece& p = g.pieces[c.piece + found];
            if (p.partial)
                return false;
            const bool back = dot(d, p.normal) > 0;
            if (back && !p.two_sided)
                return true;
            m.kind = LineMeeting::Kind::SURFACE;
            m.piece = found;
            m.back = back;
            m.point = o + best * d;
            return true;
        }
        const Face& f = g.faces[exit];
        m.kind = LineMeeting::Kind::EXIT;
        m.point = o + leave * d;
        m.face = f.local;
        m.st = coords(f, m.point);
        return on_face(g, c, f, true, m);
    }

    // The ray slot of an opaque, unshaded, one-sided flat mirror. Reproduce
    // pack_surface/met_surface: round trip the arrival through the handle's
    // 2^31-step grid and the point through barycentric coordinates. Leave
    // rank-deficient triangles and the two-sided encoding to the callback.
    WALK Real arrival(Real x) {
        constexpr Real steps = 2147483648.0f;
        const Real t = x < -1 ? -1 : (x > 1 ? 1 : x);
        return Real(llround((t + 1.0f) * 0.5f * steps)) / steps * 2.0f - 1.0f;
    }

    WALK void reflect(const TracePiece& p, Vec3 d, Hit& h) {
        if (p.mirror < 0 || p.two_sided || p.partial || h.meeting.back)
            return;
        const Vec3 e1 = p.p[1] - p.p[0], e2 = p.p[2] - p.p[0], n = cross(e1, e2);
        const Real nn = dot(n, n);
        if (!(nn > 36.0f * FLT_EPSILON * FLT_EPSILON * dot(e1, e1) * dot(e2, e2)))
            return;
        const Vec3 r = h.meeting.point - p.p[0];
        const Real u = dot(cross(r, e2), n) / nn, v = dot(cross(e1, r), n) / nn;
        const Real a = arrival(dot(d, p.tangent)), b = arrival(dot(d, p.bitangent));
        const Real z2 = 1.0f - a * a - b * b;
        const Real z = sqrtf(z2 > 0 ? z2 : 0);
        const Vec3 along = a * p.tangent + b * p.bitangent + (-z) * p.normal;
        h.mirror = p.mirror;
        h.origin = p.p[0] + u * e1 + v * e2;
        h.reflected = along - Real(2.0f * dot(along, p.normal)) * p.normal;
    }

    WALK Hit walk(const Geometry& g, const Query& q) {
        Hit h{};
        if (q.bundle >= 0) {
            h.channel = next(g, q, h);
            if (!h.channel || h.cell < 0)
                return h;
            const Cell& c = g.cells[h.cell];
            h.content = c.lends && content(g, c, h.face, h.st, -1, {}, local(c, q.direction), h.meeting);
        } else if (q.cell >= 0) {
            const Cell& c = g.cells[q.cell];
            h.content = c.lends && content(g, c, q.face, q.st, q.piece, q.point, q.direction, h.meeting);
        }
        if (h.content && h.meeting.kind == LineMeeting::Kind::SURFACE) {
            const Cell& c = g.cells[h.channel ? h.cell : q.cell];
            reflect(g.pieces[c.piece + h.meeting.piece], h.channel ? local(c, q.direction) : q.direction, h);
        }
        return h;
    }
}  // namespace bolt::kept_gpu
#undef WALK
