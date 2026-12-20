// Opaque visibility for a straight connection. Work in each cell's
// original frame and keep the endpoint, shared-face and plane rules of
// segment_transmittance and RegionContent::passes. A negative answer
// requests the original callbacks, including for alpha and media.
#pragma once

#include "connect_scene.hpp"
#include "src/kept/relation/walk.cuh"

#ifdef __CUDACC__
#define CONNECT_FN __device__ inline
#else
#define CONNECT_FN inline
#endif

namespace bolt::read_connect {
    using kept_gpu::Cell;
    using kept_gpu::Face;
    using kept_gpu::Geometry;

    CONNECT_FN Vec3 world(const Cell& c, Vec3 p) {
        return c.origin + (p.x * c.x + p.y * c.y + p.z * c.z);
    }

    CONNECT_FN bool endpoint(const TracePiece& p, Vec3 o, Vec3 end, Real tol) {
        return fabsf(dot(p.normal, o - p.p[0])) <= tol || fabsf(dot(p.normal, end - p.p[0])) <= tol;
    }

    CONNECT_FN int face_pass(const Geometry& g, const Cell& c, int face, bool back, Vec3 point, Vec3 o, Vec3 end,
                             Real tol) {
        const Face& f = g.faces[face];
        const auto st = coords(f, point);
        for (int i = f.first; i < f.last; ++i) {
            const TracePiece& p = g.pieces[c.piece + g.in_face[i]];
            if (!(back && p.back_across) && kept_gpu::inside(st, p.st) && !endpoint(p, o, end, tol)) {
                return p.partial ? -1 : 0;
            }
        }
        return 1;
    }

    CONNECT_FN int passes(const SceneView& s, int id, Vec3 o, Vec3 d, Real len) {
        const Geometry& g = s.g;
        const Cell& c = g.cells[id];
        if (!c.lends) {
            return -1;
        }
        Real enter = -INFINITY, exit = INFINITY;
        int first = -1, last = -1;
        for (int i = c.face; i < c.end; ++i) {
            const Face& f = g.faces[i];
            const Real dn = dot(d, f.normal), num = dot(f.origin - o, f.normal);
            if (dn < 0) {
                const Real t = num / dn;
                if (t > enter) {
                    enter = t;
                    first = i;
                }
            } else if (dn > 0) {
                const Real t = num / dn;
                if (t < exit) {
                    exit = t;
                    last = i;
                }
            } else if (num < 0) {
                return 1;
            }
        }
        if (!(enter < exit) || enter >= len || exit <= 0) {
            return 1;
        }
        const Vec3 end = o + len * d;
        const Real tol = s.limits[id].tolerance;
        if (enter > 0) {
            const int pass = face_pass(g, c, first, false, o + enter * d, o, end, tol);
            if (pass != 1) {
                return pass;
            }
        }
        if (exit < len) {
            const int pass = face_pass(g, c, last, true, o + exit * d, o, end, tol);
            if (pass != 1) {
                return pass;
            }
        }
        if (!c.tree) {
            return 1;
        }
        // The nearest hit can lie on either endpoint's plane. Restart
        // with that plane excluded, at most twice, in PieceTree order.
        const Vec3 inv{Real(1.0 / d.x), Real(1.0 / d.y), Real(1.0 / d.z)};
        int skip_a = -1, skip_b = -1;
        for (int n = 0; n < 3; ++n) {
            Real best = len < exit ? len : exit;
            int hit = -1;
            int stack[32], top = 1;
            stack[0] = 0;
            while (top) {
                const TraceNode& node = g.nodes[c.node + stack[--top]];
                if (!kept_gpu::reaches(node, o, inv, best)) {
                    continue;
                }
                if (!node.count) {
                    if (top > 30) {
                        return -1;
                    }
                    stack[top++] = node.first;
                    stack[top++] = node.second;
                    continue;
                }
                for (int k = 0; k < node.count; ++k) {
                    const int i = g.members[c.member + node.first + k];
                    const TracePiece& p = g.pieces[c.piece + i];
                    if (p.plane == skip_a || p.plane == skip_b) {
                        continue;
                    }
                    const Real t = kept_gpu::distance_to(o, d, p.p);
                    if (t > 0 && (t < best || (t == best && i < hit))) {
                        hit = i;
                        best = t;
                    }
                }
            }
            if (hit < 0) {
                return 1;
            }
            const TracePiece& p = g.pieces[c.piece + hit];
            if (!endpoint(p, o, end, tol)) {
                return p.partial ? -1 : 0;
            }
            (skip_a < 0 ? skip_a : skip_b) = p.plane;
        }
        return 0;
    }

    CONNECT_FN bool inside_target(const SceneView& s, Vec3 point, int target) {
        for (int id = 0; id <= target; ++id) {
            const Cell& c = s.g.cells[id];
            bool in = c.face < c.end;
            for (int i = c.face; i < c.end; ++i) {
                const Face& f = s.g.faces[i];
                if (!(dot(point - f.world, f.outward) < -s.limits[id].inside)) {
                    in = false;
                    break;
                }
            }
            if (in) {
                return id == target;
            }
        }
        return false;
    }

    CONNECT_FN int trace(const SceneView& s, const Ray& ray) {
        if (!(ray.length < INFINITY)) {
            return -1;
        }
        int pass = passes(s, ray.cell, ray.origin, ray.direction, ray.length);
        if (pass != 1 || ray.face < 0) {
            return pass;
        }
        const Geometry& g = s.g;
        const Cell& event = g.cells[ray.cell];
        int face = event.face + ray.face;
        const Face& f = g.faces[face];
        Vec3 pos = world(event, f.origin + ray.st.x * f.u + ray.st.y * f.v);
        const Vec3 start = world(event, ray.origin);
        const Vec3 d = normalize(ray.target - start);
        const Real full = length(ray.target - start);
        int skip = ray.cell;
        for (int guard = 0; guard <= 2 * s.count; ++guard) {
            kept_gpu::Query q{};
            q.point = pos;
            q.direction = d;
            q.key = ray.key;
            q.cell = skip;
            kept_gpu::Hit h{};
            kept_gpu::cross_region(g, q, g.bundles[face], h);
            const int id = h.cell;
            if (id < 0 || (h.empty && id != ray.source && h.distance >= length(ray.target - pos))) {
                return 1;
            }
            pos = h.point;
            const Cell& c = g.cells[id];
            const Vec3 origin = local(c, start - c.origin), dir = local(c, d);
            if (id == ray.source) {
                return inside_target(s, ray.target, id) ? passes(s, id, origin, dir, full) : 1;
            }
            const Vec3 o = local(c, pos - c.origin);
            Real best = INFINITY;
            face = -1;
            for (int i = c.face; i < c.end; ++i) {
                const Face& plane = g.faces[i];
                const Real dn = dot(dir, plane.normal);
                if (dn > 0) {
                    const Real t = dot(plane.origin - o, plane.normal) / dn;
                    if (t < best) {
                        best = t;
                        face = i;
                    }
                }
            }
            if (face < 0) {
                return 0;
            }
            pass = passes(s, id, origin, dir, full);
            if (pass != 1) {
                return pass;
            }
            pos = world(c, o + best * dir);
            skip = id;
        }
        return 0;
    }

    struct Visibility {
        SceneView scene;
        CONNECT_FN bool operator()(const Ray& ray, Colour& t) const {
            const int pass = trace(scene, ray);
            const Real a = static_cast<Real>(pass);
            t = {a, a, a};
            return pass >= 0;
        }
    };
}  // namespace bolt::read_connect
#undef CONNECT_FN
