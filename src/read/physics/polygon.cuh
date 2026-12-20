// The convex polygons' tests of geometry/polygon.cpp: orientation, margin and the half-open rule. A polygon is n vertices
// (s t) stored as 2 n floats.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // cross(b - a, p - a), taken from the end point that comes first so that the polygons on either side of an edge get
    // exactly opposite values.
    BCU_FN float orient(float2 a, float2 b, float2 p) {
        const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
        if (forward) {
            return cross(b - a, p - a);
        }
        return -cross(a - b, p - b);
    }

    BCU_FN float2 vertex_of(const float* v, int i) { return make2(v[2 * i], v[2 * i + 1]); }

    // The least signed distance of p to an edge of the convex polygon: positive inside.
    BCU_FN float inside_margin(const float* v, int n, float2 p) {
        float m = INF;
        for (int i = 0; i < n; ++i) {
            const float2 a = vertex_of(v, i), b = vertex_of(v, i + 1 < n ? i + 1 : 0);
            const float2 e = b - a;
            const float len = sqrtf(e.x * e.x + e.y * e.y);
            if (len == 0.0f) {
                continue;
            }
            m = fminf(m, orient(a, b, p) / len);
        }
        return m;
    }

    // Whether p is in the polygon with the half-open rule: a point on an edge belongs to it only on edges whose direction
    // points down (or along +x at equal y), so a point on a shared edge belongs to one polygon.
    BCU_FN bool holds_half_open(const float* v, int n, float2 p) {
        if (n < 3) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            const float2 a = vertex_of(v, i), b = vertex_of(v, i + 1 < n ? i + 1 : 0);
            const float2 e = b - a;
            if (e.x == 0.0f && e.y == 0.0f) {
                continue;
            }
            const float o = orient(a, b, p);
            if (o > 0.0f) {
                continue;
            }
            if (o < 0.0f) {
                return false;
            }
            if (!(e.y < 0.0f || (e.y == 0.0f && e.x > 0.0f))) {
                return false;
            }
        }
        return true;
    }

    // inside_margin and holds_half_open of one polygon in one pass over its edges (the orientation of an edge is computed once).
    BCU_FN void polygon_tests(const float* v, int n, float2 p, float* margin, bool* half_open) {
        float m = INF;
        bool holds = n >= 3;
        for (int i = 0; i < n; ++i) {
            const float2 a = vertex_of(v, i), b = vertex_of(v, i + 1 < n ? i + 1 : 0);
            const float2 e = b - a;
            const float len = sqrtf(e.x * e.x + e.y * e.y);
            if (len == 0.0f && e.x == 0.0f && e.y == 0.0f) {
                continue;
            }
            const float o = orient(a, b, p);
            if (len != 0.0f) {
                m = fminf(m, o / len);
            }
            if (o < 0.0f || (o == 0.0f && !(e.y < 0.0f || (e.y == 0.0f && e.x > 0.0f)))) {
                holds = false;
            }
        }
        *margin = m;
        *half_open = holds;
    }

    // Whether p is on or inside the convex polygon (inside_margin >= 0), and then whether the half-open rule holds it; stops at the first edge p is outside.
    BCU_FN bool polygon_closed(const float* v, int n, float2 p, bool* half_open) {
        bool holds = n >= 3;
        for (int i = 0; i < n; ++i) {
            const float2 a = vertex_of(v, i), b = vertex_of(v, i + 1 < n ? i + 1 : 0);
            const float2 e = b - a;
            if (e.x == 0.0f && e.y == 0.0f) {
                continue;
            }
            const float o = orient(a, b, p);
            if (o < 0.0f) {
                *half_open = false;
                return false;
            }
            if (o == 0.0f && !(e.y < 0.0f || (e.y == 0.0f && e.x > 0.0f))) {
                holds = false;
            }
        }
        *half_open = holds;
        return true;
    }

}  // namespace bcu
