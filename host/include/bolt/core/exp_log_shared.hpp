// The exponential, the logarithm and expm1 of the formula kind's balance, in single precision, ONE routine for the host
// and the device (the formula kind's balance and the glass body's volume factor use it). The balance's choice between
// the raw table and a checkpoint is a strict comparison of sums of these functions' results, so a result that decides
// something: the library's expf/logf differ in the last place between the host's libm and the device's, and turn
// near-ties the other way. Here every operation is IEEE single (no fused multiply-add on either side: the tree is built
// with -ffp-contract=off and --fmad=false), in a fixed order, from the polynomials below; the bit patterns are read by
// a union of the same size. The model is the other group's real_trig.cuh (sine and cosine the same way).
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define FORMULA_XL __host__ __device__ __forceinline__
#else
#define FORMULA_XL inline
#endif

namespace bolt {

    namespace exp_log {

        FORMULA_XL std::uint32_t bits_of(float x) {
            std::uint32_t u;
            std::memcpy(&u, &x, sizeof u);
            return u;
        }
        FORMULA_XL float float_of(std::uint32_t u) {
            float x;
            std::memcpy(&x, &u, sizeof x);
            return x;
        }
        // 2^k for k in [-126, 127]
        FORMULA_XL float pow2(int k) {
            return float_of(static_cast<std::uint32_t>(k + 127) << 23);
        }

        // The natural logarithm of a positive float; +infinity for +infinity; NaN for a negative or NaN; -infinity for
        // 0.
        FORMULA_XL float log_f(float x) {
            if (!(x == x) || x < 0.0f) {
                return float_of(0x7fc00000u);
            }
            if (x == 0.0f) {
                return float_of(0xff800000u);
            }
            if (bits_of(x) == 0x7f800000u) {
                return x;
            }
            int e = 0;
            if (x < 1.17549435e-38f) { // a denormal: scale by 2^24
                x = x * 16777216.0f;
                e = -24;
            }
            std::uint32_t u = bits_of(x);
            e += static_cast<int>(u >> 23) - 127;
            float m = float_of((u & 0x007fffffu) | 0x3f800000u); // [1, 2)
            if (m > 1.41421356f) {
                m = m * 0.5f;
                e += 1;
            }
            const float s = (m - 1.0f) / (m + 1.0f);
            const float s2 = s * s;
            // 2 atanh(s) = 2 s (1 + s^2/3 + s^4/5 + ... + s^10/11)
            float p = 1.0f / 11.0f;
            p = p * s2 + 1.0f / 9.0f;
            p = p * s2 + 1.0f / 7.0f;
            p = p * s2 + 1.0f / 5.0f;
            p = p * s2 + 1.0f / 3.0f;
            p = p * s2 + 1.0f;
            const float r = 2.0f * s * p;
            const float ef = static_cast<float>(e);
            // ln 2 in two parts (the high part has trailing zero bits, so e * hi is exact for |e| < 2^9)
            return ef * 0.693359375f + (r + ef * -2.12194440e-4f);
        }

        // e^x; 0 below -103.9, +infinity above 88; NaN for NaN.
        FORMULA_XL float exp_f(float x) {
            if (!(x == x)) {
                return x;
            }
            if (x < -103.9f) {
                return 0.0f;
            }
            if (x > 88.0f) {
                return float_of(0x7f800000u);
            }
            const float t = x * 1.44269504f;
            // round to the nearest integer (ties up), as a float operation in a fixed order
            const float kf = static_cast<float>(static_cast<int>(t + (t < 0.0f ? -0.5f : 0.5f)));
            const int k = static_cast<int>(kf);
            const float r = (x - kf * 0.693359375f) - kf * -2.12194440e-4f;
            // e^r for |r| <= 0.3466: Horner of the Taylor terms to r^8
            float p = 1.0f / 40320.0f;
            p = p * r + 1.0f / 5040.0f;
            p = p * r + 1.0f / 720.0f;
            p = p * r + 1.0f / 120.0f;
            p = p * r + 1.0f / 24.0f;
            p = p * r + 1.0f / 6.0f;
            p = p * r + 0.5f;
            p = p * r + 1.0f;
            p = p * r + 1.0f;
            if (k >= -126) {
                return p * pow2(k);
            }
            return (p * pow2(k + 100)) * pow2(-100);
        }

        // e^x - 1, accurate for small |x|.
        FORMULA_XL float expm1_f(float x) {
            if (!(x == x)) {
                return x;
            }
            const float a = x < 0.0f ? -x : x;
            if (a < 0.5f) {
                // x (1 + x/2 (1 + x/3 (1 + ... x/10)))
                float p = 1.0f + x / 10.0f;
                p = 1.0f + (x / 9.0f) * p;
                p = 1.0f + (x / 8.0f) * p;
                p = 1.0f + (x / 7.0f) * p;
                p = 1.0f + (x / 6.0f) * p;
                p = 1.0f + (x / 5.0f) * p;
                p = 1.0f + (x / 4.0f) * p;
                p = 1.0f + (x / 3.0f) * p;
                p = 1.0f + (x / 2.0f) * p;
                return x * p;
            }
            return exp_f(x) - 1.0f;
        }

    } // namespace exp_log

} // namespace bolt
