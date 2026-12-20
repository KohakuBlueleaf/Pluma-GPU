// Sine, cosine and arctangent in single precision, ONE routine for the host and the device (the
// squares' maps, the visible normals of the rough law and the law's azimuths use it on both sides): the squares' maps
// (core/squares.hpp square_to_disc and disc_to_square) that tau's line directions and moments use are computed with
// these on both sides, so that the moments are equal and not only near. The model is the other group's real_trig.cuh
// (the polynomials of Cephes' sinf, cosf and atanf), written here with every operation separate (no fused multiply-add:
// the tree is built with -ffp-contract=off and --fmad=false), in a fixed order.
#pragma once

#ifdef __CUDACC__
#define FORMULA_TRIG __host__ __device__ __forceinline__
#else
#define FORMULA_TRIG inline
#endif

namespace bolt {

    namespace trig {

        // sin and cos of x for |x| up to some thousands of radians (the angles here are within a few turns).
        FORMULA_TRIG void sin_cos(float x, float* sine, float* cosine) {
            const float t = x * 0.63661977236758134308f;
            const float q = static_cast<float>(static_cast<int>(t + (t < 0.0f ? -0.5f : 0.5f)));
            float r = x - q * 1.5703125f;
            r = r - q * 4.837512969970703125e-4f;
            r = r - q * 7.549789948768648e-8f;
            const float z = r * r;
            const float s = r + (r * z) * (((z * -1.9515295891e-4f + 8.3321608736e-3f) * z) + -1.6666654611e-1f);
            const float c = (1.0f + -0.5f * z) + (z * z) * (((z * 2.443315711809948e-5f + -1.388731625493765e-3f) * z) +
                                                            4.166664568298827e-2f);
            const int quarter = static_cast<int>(q) & 3;
            const float a = (quarter & 1) ? c : s, b = (quarter & 1) ? s : c;
            *sine = (quarter & 2) ? -a : a;
            *cosine = ((quarter + 1) & 2) ? -b : b;
        }

        FORMULA_TRIG float atan_f(float x) {
            const float sign = x < 0.0f ? -1.0f : 1.0f;
            x = x < 0.0f ? -x : x;
            float y = 0.0f;
            if (x > 2.414213562373095f) {
                y = 1.5707963267948966f;
                x = -1.0f / x;
            } else if (x > 0.4142135623730950f) {
                y = 0.7853981633974483f;
                x = (x - 1.0f) / (x + 1.0f);
            }
            const float z = x * x;
            const float p =
                (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f);
            y = y + ((p * z) * x + x);
            return sign * y;
        }

        FORMULA_TRIG float atan2_f(float y, float x) {
            if (x == 0.0f) {
                return y > 0.0f ? 1.5707963267948966f : (y < 0.0f ? -1.5707963267948966f : 0.0f);
            }
            const float a = atan_f(y / x);
            if (x > 0.0f) {
                return a;
            }
            return y >= 0.0f ? a + 3.14159265358979323846f : a - 3.14159265358979323846f;
        }

    } // namespace trig

} // namespace bolt
