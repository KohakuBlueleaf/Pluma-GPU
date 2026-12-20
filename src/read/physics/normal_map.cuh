// The shading normal a normal map gives at a hit (material/normal_map.cpp tangent_frame, mapped_normal), as pure functions.
#pragma once
#include "src/read/physics/material.cuh"

namespace bcu {

    struct TangentFrame {
        float3 t, b, n;
        bool valid;
    };

    // The frame a tangent-space texel is read in; `tangent` the interpolated vertex tangent (zero: none) with its sign, else derived
    // from the triangle's positions p (9 floats) and texture coordinates uv (6 floats).
    BCU_FN TangentFrame tangent_frame(float3 n, float3 tangent, float sign, const float* p, const float* uv) {
        TangentFrame f{make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f), n, false};
        float3 t;
        float handed = 1.0f;
        if (dot(tangent, tangent) > 0.0f) {
            t = tangent;
            handed = sign < 0.0f ? -1.0f : 1.0f;
        } else {
            const float3 p0 = make3(p[0], p[1], p[2]);
            const float3 e1 = make3(p[3], p[4], p[5]) - p0, e2 = make3(p[6], p[7], p[8]) - p0;
            const float d1x = uv[2] - uv[0], d1y = uv[3] - uv[1], d2x = uv[4] - uv[0], d2y = uv[5] - uv[1];
            const float det = d1x * d2y - d2x * d1y;
            if (det == 0.0f) {
                return f;
            }
            t = (1.0f / det) * (d2y * e1 - d1y * e2);
            const float3 up = (-1.0f / det) * (-d2x * e1 + d1x * e2);
            const float3 across = cross(n, t - dot(n, t) * n);
            handed = dot(across, up) < 0.0f ? -1.0f : 1.0f;
        }
        const float3 along = t - dot(n, t) * n;
        const float l2 = dot(along, along);
        if (!(l2 > 0.0f)) {
            return f;
        }
        f.t = (1.0f / sqrtf(l2)) * along;
        f.b = handed * cross(n, f.t);
        f.valid = true;
        return f;
    }

    // The shading normal of the texel (linear rgb in [0, 1]) with the material's scale (glTF: 2 rgb - 1, x and y times the scale).
    BCU_FN float3 mapped_normal(const TangentFrame& frame, float3 texel, float scale) {
        if (!frame.valid) {
            return frame.n;
        }
        const float x = (2.0f * texel.x - 1.0f) * scale, y = (2.0f * texel.y - 1.0f) * scale, z = 2.0f * texel.z - 1.0f;
        if (x == 0.0f && y == 0.0f) {
            return z < 0.0f ? -1.0f * frame.n : frame.n;
        }
        const float3 v = x * frame.t + y * frame.b + z * frame.n;
        const float l2 = dot(v, v);
        return l2 > 0.0f ? (1.0f / sqrtf(l2)) * v : frame.n;
    }

}  // namespace bcu
