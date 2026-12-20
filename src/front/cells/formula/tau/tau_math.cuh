// Vectors and the squares of the formula kind on the device, as core/vec.hpp
// and core/squares.hpp do them on the host (private to
// frontend/formula/device/tau). Single precision, no fused multiply-add
// (--fmad=false), the same order of operations as the host's. The operators are
// in the GLOBAL namespace on CUDA's float3 and float2: every file of tau
// includes this header and no other vector helper.
#pragma once

#include <cuda_runtime.h>
#include <math.h>

#include "frontend/formula/formula_trig.hpp"

#define TAU_DEV __host__ __device__ __forceinline__

TAU_DEV float3 make3(float x, float y, float z) {
    return make_float3(x, y, z);
}
TAU_DEV float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
TAU_DEV float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
TAU_DEV float3 operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
TAU_DEV float3 operator*(float s, float3 a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
TAU_DEV float3 operator*(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
TAU_DEV float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
TAU_DEV float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
TAU_DEV float length(float3 a) {
    return sqrtf(dot(a, a));
}
// The host's normalize: (1 / length) * a.
TAU_DEV float3 normalize(float3 a) {
    return (1.0f / length(a)) * a;
}
TAU_DEV float comp(float3 a, int i) {
    return i == 0 ? a.x : i == 1 ? a.y : a.z;
}

TAU_DEV float2 make2(float x, float y) {
    return make_float2(x, y);
}
TAU_DEV float2 operator+(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
TAU_DEV float2 operator-(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
TAU_DEV float2 operator*(float s, float2 a) {
    return make_float2(s * a.x, s * a.y);
}
TAU_DEV float dot(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}
TAU_DEV float cross(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

namespace bolt::tau {

    constexpr float TAU_PI = 3.14159265358979323846f;

    // core/squares.hpp
    TAU_DEV float2 square_to_disc(float2 s) {
        const float a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
        if (a == 0.0f && b == 0.0f) {
            return make_float2(0.0f, 0.0f);
        }
        float r, phi;
        if (fabsf(a) > fabsf(b)) {
            r = a;
            phi = (TAU_PI / 4.0f) * (b / a);
        } else {
            r = b;
            phi = TAU_PI / 2.0f - (TAU_PI / 4.0f) * (a / b);
        }
        float sn, cs;
        bolt::trig::sin_cos(phi, &sn, &cs);
        return make_float2(r * cs, r * sn);
    }
    // the shared arctangent of bolt/core/trig_shared.hpp (the host's core disc_to_square is the same arithmetic)
    TAU_DEV float2 disc_to_square(float2 d) {
        const float r = sqrtf(d.x * d.x + d.y * d.y);
        if (r == 0.0f) {
            return make_float2(0.5f, 0.5f);
        }
        float phi = bolt::trig::atan2_f(d.y, d.x);
        if (phi < -TAU_PI / 4.0f) {
            phi += 2.0f * TAU_PI;
        }
        float a, b;
        if (phi < TAU_PI / 4.0f) {
            a = r;
            b = phi * a / (TAU_PI / 4.0f);
        } else if (phi < 3.0f * TAU_PI / 4.0f) {
            b = r;
            a = -(phi - TAU_PI / 2.0f) * b / (TAU_PI / 4.0f);
        } else if (phi < 5.0f * TAU_PI / 4.0f) {
            a = -r;
            b = (phi - TAU_PI) * a / (TAU_PI / 4.0f);
        } else {
            b = -r;
            a = -(phi - 3.0f * TAU_PI / 2.0f) * b / (TAU_PI / 4.0f);
        }
        return make_float2(0.5f * (a + 1.0f), 0.5f * (b + 1.0f));
    }
    TAU_DEV int interval_of(float t, int n) {
        const int i = static_cast<int>(floorf(t * static_cast<float>(n)));
        return i < 0 ? 0 : (i > n - 1 ? n - 1 : i);
    }
    // A frame as three vectors (Frame{t1, t2, m}).
    struct F3Frame {
        float3 t1, t2, m;
    };
    TAU_DEV int face_square_of(const F3Frame& f, float3 w, int K) {
        const float2 s = disc_to_square(make_float2(dot(w, f.t1), dot(w, f.t2)));
        return interval_of(s.x, K) + K * interval_of(s.y, K);
    }
    TAU_DEV float3 face_square_direction(const F3Frame& f, float2 s, bool out) {
        const float2 d = square_to_disc(s);
        const float q = 1.0f - d.x * d.x - d.y * d.y;
        const float z = sqrtf(q > 0.0f ? q : 0.0f);
        return d.x * f.t1 + d.y * f.t2 + (out ? z : -z) * f.m;
    }
    TAU_DEV int reversed_square(int k, int K) {
        return (K - 1 - k % K) + K * (K - 1 - k / K);
    }

    // geometry/polygon.cpp: orientation, the half-open and the margin tests of a
    // convex polygon (counter-clockwise) over `n` corners.
    TAU_DEV float orient2(float2 a, float2 b, float2 p) {
        const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
        if (forward) {
            return cross(b - a, p - a);
        }
        return -cross(a - b, p - b);
    }
    TAU_DEV bool holds_half_open(const float2* v, int n, float2 p) {
        if (n < 3) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            const float2 a = v[i], b = v[(i + 1) % n];
            const float2 e = b - a;
            if (e.x == 0.0f && e.y == 0.0f) {
                continue;
            }
            const float o = orient2(a, b, p);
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
    TAU_DEV float inside_margin(const float2* v, int n, float2 p) {
        float m = INFINITY;
        for (int i = 0; i < n; ++i) {
            const float2 a = v[i], b = v[(i + 1) % n];
            const float2 e = b - a;
            const float len = sqrtf(dot(e, e));
            if (len == 0.0f) {
                continue;
            }
            const float q = orient2(a, b, p) / len;
            m = q < m ? q : m;
        }
        return m;
    }

} // namespace bolt::tau
