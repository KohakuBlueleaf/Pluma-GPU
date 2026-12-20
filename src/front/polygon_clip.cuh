// geometry's tidy and clip of a polygon (geometry/polygon.cpp) on the device, operation by operation (private to
// frontend/triangles/optix).
#pragma once
#include "empty/table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        // geometry's tidy, in place: the number of vertices left (0 under 3).
        __device__ int tidy(V2* p, int n, Real merge) {
            if (n < 3) {
                return 0;
            }
            V2 lo, hi;
            bounds(p, n, lo, hi);
            const Real tol = merge * most(hi.x - lo.x, hi.y - lo.y);
            const auto close = [tol](V2 a, V2 b) { return magnitude(a.x - b.x) <= tol && magnitude(a.y - b.y) <= tol; };
            int m = 0;
            for (int i = 0; i < n; ++i) {
                if (m == 0 || !close(p[m - 1], p[i])) {
                    p[m++] = p[i];
                }
            }
            while (m > 1 && close(p[m - 1], p[0])) {
                --m;
            }
            return m < 3 ? 0 : m;
        }
        // geometry's clip: the part of `p` inside h (the other side of it with `flip`), tidied; `room` too small sets
        // *over.
        __device__ int clip(const V2* p, int n, const HalfPlane& h, bool flip, V2* out, int room, Real merge,
                            bool* over) {
            int m = 0;
            const HalfPlane k = flip ? HalfPlane{Real(-1) * h.n, h.q} : h;
            for (int i = 0; i < n; ++i) {
                const V2 a = p[i], b = p[i + 1 == n ? 0 : i + 1];
                const Real fa = k.value(a), fb = k.value(b);
                if (m + 2 > room) {
                    *over = true;
                    return 0;
                }
                if (fa >= 0) {
                    out[m++] = a;
                }
                if ((fa >= 0) != (fb >= 0)) {
                    const Real t = fa / (fa - fb);
                    out[m++] = a + t * (b - a);
                }
            }
            return tidy(out, m, merge);
        }

    }  // namespace

}  // namespace bolt::device_table
