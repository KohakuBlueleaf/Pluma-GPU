// The cells' geometry and the region carrier as the device reads them (backend/carry/carrier.cpp,
// unified/geometry.cpp, frontend/triangles/region_content.cpp). No trace call is made here: what needs the
// nearest piece of a cell is in programs/walk.cu.
#pragma once
#include "src/read/physics/polygon.cuh"
#include "src/read/physics/face_tables.cuh"
#include "src/read/physics/scene.cuh"

namespace bcu {

    // A cell's frame: world = origin + sum axis_k * local_k (unified/geometry.hpp Placement).
    struct Placement {
        float3 axis[3];
        float3 origin;
    };

    BCU_FN Placement load_placement(const SceneView& s, int cell) {
        const float* p = s.cell_placement + 12 * cell;
        Placement r;
        for (int k = 0; k < 3; ++k) {
            r.axis[k] = make3(p[3 * k], p[3 * k + 1], p[3 * k + 2]);
        }
        r.origin = make3(p[9], p[10], p[11]);
        return r;
    }
    // The cell whose pieces hold the piece row (piece.first is non-decreasing: the last cell that starts at or before the row).
    BCU_FN int cell_of_row(const SceneView& s, int row) {
        int lo = 0, hi = s.cells;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (s.piece_first[mid] <= row) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
    BCU_FN float3 to_world_direction(const Placement& c, float3 d) { return d.x * c.axis[0] + d.y * c.axis[1] + d.z * c.axis[2]; }
    BCU_FN float3 to_local_direction(const Placement& c, float3 d) { return make3(dot(d, c.axis[0]), dot(d, c.axis[1]), dot(d, c.axis[2])); }
    BCU_FN float3 to_world(const Placement& c, float3 p) { return c.origin + to_world_direction(c, p); }
    BCU_FN float3 to_local(const Placement& c, float3 p) { return to_local_direction(c, p - c.origin); }

    // A face of a cell: the plane point origin + s eu + t ev, and the hand of (eu, ev, outward normal).
    struct FaceFrame {
        float3 origin, eu, ev;
        int hand;
    };

    BCU_FN int face_count(const SceneView& s, int cell) { return s.face_first[cell + 1] - s.face_first[cell]; }

    BCU_FN FaceFrame load_face(const SceneView& s, int cell, int face) {
        const int row = s.face_first[cell] + face;
        const float* f = s.face_f + 9 * row;
        return {make3(f[0], f[1], f[2]), make3(f[3], f[4], f[5]), make3(f[6], f[7], f[8]), s.face_i[3 * row]};
    }
    BCU_FN float3 face_normal(const FaceFrame& f) { return static_cast<float>(f.hand) * normalize(cross(f.eu, f.ev)); }
    BCU_FN float3 face_point(const FaceFrame& f, float2 st) { return f.origin + st.x * f.eu + st.y * f.ev; }
    BCU_FN float2 face_coords(const FaceFrame& f, float3 x) {
        const float3 r = x - f.origin;
        return make2(dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev));
    }

    // ---- The cell a point or a line is in (world coordinates).

    // The world face of a cell: a plane point and outward normal, and the box of the face.
    struct WorldFace {
        float3 point, normal;
    };
    BCU_FN WorldFace load_world_face(const SceneView& s, int cell, int face) {
        const float* f = s.world_face + 12 * (s.world_face_first[cell] + face);
        return {make3(f[0], f[1], f[2]), make3(f[3], f[4], f[5])};
    }

    // Where a line from o along d enters the cell's region: the entry distance (not below 0) and the face it enters by
    // (carrier.cpp Carrier::enter, by the planes of the world faces).
    BCU_FN bool region_enter(const SceneView& s, int cell, float3 o, float3 d, float* t, int* face) {
        float t_in = -INF, t_out = INF;
        int f_in = -1;
        const int n = s.world_face_first[cell + 1] - s.world_face_first[cell];
        for (int f = 0; f < n; ++f) {
            const WorldFace wf = load_world_face(s, cell, f);
            const float dn = dot(d, wf.normal);
            const float ahead = dot(wf.point - o, wf.normal);
            if (dn == 0.0f) {
                if (ahead < 0.0f) {
                    return false;
                }
                continue;
            }
            const float x = ahead / dn;
            if (dn < 0.0f) {
                if (x > t_in) {
                    t_in = x;
                    f_in = f;
                }
            } else {
                t_out = fminf(t_out, x);
            }
        }
        if (f_in < 0 || !(t_out > fmaxf(t_in, 0.0f))) {
            return false;
        }
        *t = fmaxf(t_in, 0.0f);
        *face = f_in;
        return true;
    }

    // Where a line from o along d (o inside the cell's region or on its boundary) leaves the region: the distance (not below 0) and the face it leaves by, the nearest of the world
    // faces the line moves out of (the planes of the faces; the regions of the scenes that use this are boxes).
    BCU_FN bool region_leave(const SceneView& s, int cell, float3 o, float3 d, float* t, int* face) {
        float best = INF;
        int at = -1;
        const int n = s.world_face_first[cell + 1] - s.world_face_first[cell];
        for (int f = 0; f < n; ++f) {
            const WorldFace wf = load_world_face(s, cell, f);
            const float dn = dot(d, wf.normal);
            if (dn > 0.0f) {
                const float x = dot(wf.point - o, wf.normal) / dn;
                if (x < best) {
                    best = x;
                    at = f;
                }
            }
        }
        if (at < 0) {
            return false;
        }
        *t = fmaxf(best, 0.0f);
        *face = at;
        return true;
    }

    // The first region a line meets after `skip` (carrier.cpp Carrier::first_region: the least entry distance over the cells, ties by the keyed rank): the cell, the face it is entered by and
    // the distance. The cells' boxes (a little larger than the regions) are tested first.
    BCU_FN bool first_region(const SceneView& s, float3 o, float3 d, int skip, std::uint64_t key, int* cell, int* face, float* t) {
        float best = INF;
        int best_cell = -1, best_face = -1;
        std::uint64_t best_rank = 0;
        // (the slab test of a cell's box needs the direction's inverse: made once; an axis the line does not move along is tested by the origin alone)
        const float oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
        float inv[3];
        for (int k = 0; k < 3; ++k) {
            inv[k] = dd[k] == 0.0f ? INF : 1.0f / dd[k];
        }
        for (int c = 0; c < s.cells; ++c) {
            if (c == skip || s.world_face_first[c + 1] == s.world_face_first[c]) {
                continue;
            }
            const float* w = s.world_cell + 7 * c;
            const float slack = 1.0e-4f * w[6];
            float lo = 0.0f, hi = INF;
            bool miss = false;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float a = w[k] - slack, b = w[3 + k] + slack;
                if (dd[k] == 0.0f) {
                    miss = miss || oo[k] < a || oo[k] > b;
                } else {
                    const float t0 = (a - oo[k]) * inv[k], t1 = (b - oo[k]) * inv[k];
                    lo = fmaxf(lo, fminf(t0, t1));
                    hi = fminf(hi, fmaxf(t0, t1));
                }
            }
            if (miss || lo > hi || lo > best) {
                continue;
            }
            float x = 0.0f;
            int f = -1;
            if (!region_enter(s, c, o, d, &x, &f)) {
                continue;
            }
            const std::uint64_t rank = keyed_rank(key, c);
            if (x < best || (x == best && rank < best_rank)) {
                best = x;
                best_cell = c;
                best_face = f;
                best_rank = rank;
            }
        }
        if (best_cell < 0) {
            return false;
        }
        *cell = best_cell;
        *face = best_face;
        *t = best;
        return true;
    }

    // The cell a world point is inside by more than camera_inside of its scale, the lowest numbered; -1 none
    // (carrier.cpp Carrier::inside; the world boxes stand in for the tree's overlap test).
    BCU_FN int cell_inside(const SceneView& s, float3 p) {
        for (int c = 0; c < s.cells; ++c) {
            const int n = s.world_face_first[c + 1] - s.world_face_first[c];
            if (n == 0) {
                continue;
            }
            const float* w = s.world_cell + 7 * c;
            if (p.x < w[0] || p.y < w[1] || p.z < w[2] || p.x > w[3] || p.y > w[4] || p.z > w[5]) {
                continue;
            }
            bool in = true;
            for (int f = 0; f < n && in; ++f) {
                const WorldFace wf = load_world_face(s, c, f);
                in = dot(p - wf.point, wf.normal) < -s.camera_inside * w[6];
            }
            if (in) {
                return c;
            }
        }
        return -1;
    }

}  // namespace bcu
