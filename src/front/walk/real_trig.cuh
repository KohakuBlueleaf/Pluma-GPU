// The cosine and sine of a Real on the device (private to frontend/triangles/optix): the starting lines' and the walks'
// direction maps and azimuths, and the table's direction squares. The library's sinf and cosf hold a path for huge
// arguments that computes in double precision; the angles here are within a few turns, so the argument is brought to
// [-pi/4, pi/4] in single precision (the quadrant's multiple of pi/2 taken off in three parts, each product fused) and
// the two functions are the polynomials of Cephes' sinf and cosf (an error of about one unit in the last place).
#pragma once
#include <cuda_runtime.h>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        // The sine and cosine of x for |x| up to some thousands of radians.
        __device__ __forceinline__ void real_sin_cos(Real x, Real* sine, Real* cosine) {
            const Real q = rintf(x * 0.63661977236758134308f);
            Real r = fmaf(-q, 1.5703125f, x);
            r = fmaf(-q, 4.837512969970703125e-4f, r);
            r = fmaf(-q, 7.549789948768648e-8f, r);
            const Real z = r * r;
            const Real s = fmaf(r * z, fmaf(z, fmaf(z, -1.9515295891e-4f, 8.3321608736e-3f), -1.6666654611e-1f), r);
            const Real c =
                fmaf(z * z, fmaf(z, fmaf(z, 2.443315711809948e-5f, -1.388731625493765e-3f), 4.166664568298827e-2f),
                     fmaf(-0.5f, z, 1.0f));
            const int quarter = static_cast<int>(q) & 3;
            const Real a = (quarter & 1) ? c : s, b = (quarter & 1) ? s : c;
            *sine = (quarter & 2) ? -a : a;
            *cosine = ((quarter + 1) & 2) ? -b : b;
        }
        __device__ __forceinline__ Real real_cos(Real x) {
            Real s, c;
            real_sin_cos(x, &s, &c);
            return c;
        }
        __device__ __forceinline__ Real real_sin(Real x) {
            Real s, c;
            real_sin_cos(x, &s, &c);
            return s;
        }

    }  // namespace

}  // namespace bolt::device_walk
