// Frames and the squares of directions (core/frame.hpp, core/squares.hpp, material/shading.cpp, frontend/triangles/primitive.cpp).
#pragma once
#include "src/read/physics/squares.cuh"

namespace bcu {

    struct Frame {
        float3 t1, t2, m;
    };

    BCU_FN float3 to_world(const Frame& f, float3 v) { return v.x * f.t1 + v.y * f.t2 + v.z * f.m; }
    BCU_FN float3 to_local(const Frame& f, float3 v) { return make3(dot(v, f.t1), dot(v, f.t2), dot(v, f.m)); }

    // The frame of the side met: the front, or for the back the one with the normal reversed (right-handed).
    BCU_FN Frame side_frame(const Frame& front, bool back) {
        return back ? Frame{front.t1, -1.0f * front.t2, -1.0f * front.m} : front;
    }

    // A frame whose normal is n (unit): the frame a lobe is taken in about its normal.
    BCU_FN Frame frame_about_normal(float3 n) {
        const float3 helper = fabsf(n.x) < 0.5f ? make3(1.0f, 0.0f, 0.0f) : make3(0.0f, 1.0f, 0.0f);
        const float3 t1 = normalize(cross(helper, n));
        return Frame{t1, cross(n, t1), n};
    }

    // The unit direction of the square point s about the frame's m (density cos / pi over the square).
    BCU_FN float2 square_to_disc(float2 s) {
        const float a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
        if (a == 0.0f && b == 0.0f) {
            return make2(0.0f, 0.0f);
        }
        float r, phi;
        if (fabsf(a) > fabsf(b)) {
            r = a;
            phi = (PI / 4.0f) * (b / a);
        } else {
            r = b;
            phi = PI / 2.0f - (PI / 4.0f) * (a / b);
        }
        float cphi, sphi;
        cos_sin(phi, &cphi, &sphi);
        return make2(r * cphi, r * sphi);
    }

    BCU_FN float3 square_direction(const Frame& f, float2 s) {
        const float2 d = square_to_disc(s);
        const float z = sqrtf(fmaxf(0.0f, 1.0f - d.x * d.x - d.y * d.y));
        return d.x * f.t1 + d.y * f.t2 + z * f.m;
    }

    BCU_FN float3 lambert_direction(const Frame& f, bool back, float2 u) { return square_direction(side_frame(f, back), u); }

    // The square of a direction through a face of this frame (core/squares.hpp face_square_of).
    BCU_FN int frame_square_of(const Frame& f, float3 w, int K) { return face_square_of(f.t1, f.t2, w, K); }

    // Whether the direction w lies on the side of the geometric normal n_g that the lobe's normal n_lobe puts it on.
    BCU_FN bool same_side(float3 n_g, float3 n_lobe, float3 w) { return (dot(w, n_g) > 0.0f) == (dot(w, n_lobe) > 0.0f); }

}  // namespace bcu
