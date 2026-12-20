// Direction squares (core/squares.hpp): the concentric map of the unit square onto the unit disc.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    constexpr float PI = 3.14159265358979323846f;

    // The square point of the disc point d (the inverse of the concentric map).
    BCU_FN float2 disc_to_square(float2 d) {
        const float r = sqrtf(d.x * d.x + d.y * d.y);
        if (r == 0.0f) {
            return make2(0.5f, 0.5f);
        }
        float phi = atan2f(d.y, d.x);
        if (phi < -PI / 4.0f) {
            phi += 2.0f * PI;
        }
        float a, b;
        if (phi < PI / 4.0f) {
            a = r;
            b = phi * a / (PI / 4.0f);
        } else if (phi < 3.0f * PI / 4.0f) {
            b = r;
            a = -(phi - PI / 2.0f) * b / (PI / 4.0f);
        } else if (phi < 5.0f * PI / 4.0f) {
            a = -r;
            b = (phi - PI) * a / (PI / 4.0f);
        } else {
            b = -r;
            a = -(phi - 3.0f * PI / 2.0f) * b / (PI / 4.0f);
        }
        return make2(0.5f * (a + 1.0f), 0.5f * (b + 1.0f));
    }

    // The index of the interval of [0, 1] cut into n that holds t: half-open, the last closed.
    BCU_FN int interval_of(float t, int n) {
        const int i = static_cast<int>(floorf(t * static_cast<float>(n)));
        return i < 0 ? 0 : (i > n - 1 ? n - 1 : i);
    }

    // The square (iu + K iv) of the direction w through a face of axes t1, t2.
    BCU_FN int face_square_of(float3 t1, float3 t2, float3 w, int K) {
        const float2 s = disc_to_square(make2(dot(w, t1), dot(w, t2)));
        return interval_of(s.x, K) + K * interval_of(s.y, K);
    }

}  // namespace bcu
