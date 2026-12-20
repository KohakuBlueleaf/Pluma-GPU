// The scene's textures on the device: scene/texture.cpp texture_colour (sRGB decoded before the filter) and
// frontend/triangles/texture_channel.cpp (the plain codes over 255), the base colour of a point of a piece
// (scene/base_colour.cpp) and the barycentric weights (frontend/common/triangle_barycentric.hpp). The same operations
// in the same order as the host's, in single precision; the sRGB decode is the host's own table, uploaded.
#pragma once

#include "tau_math.cuh"
#include "tau_static.hpp"

namespace bolt::tau {

    // frontend/common/triangle_barycentric.hpp
    __device__ inline float2 triangle_barycentric(const float3* p, float3 x, float eps) {
        const float3 e1 = p[1] - p[0], e2 = p[2] - p[0], r = x - p[0];
        const float3 n = cross(e1, e2);
        const float nn = dot(n, n), d11 = dot(e1, e1), d22 = dot(e2, e2);
        if (nn > 36.0f * eps * eps * d11 * d22) {
            return make2(dot(cross(r, e2), n) / nn, dot(cross(e1, r), n) / nn);
        }
        if (d11 >= d22) {
            if (!(d11 > 0.0f)) {
                return make2(0.0f, 0.0f);
            }
            const float t = dot(r, e1) / d11, lambda = dot(e2, e1) / d11, s = 1.0f / (1.0f + lambda * lambda);
            return make2(t * s, lambda * t * s);
        }
        const float t = dot(r, e2) / d22, lambda = dot(e1, e2) / d22, s = 1.0f / (1.0f + lambda * lambda);
        return make2(lambda * t * s, t * s);
    }

    __device__ inline int tex_wrapped(int i, int n, int mode) {
        if (mode == 1) {
            return i < 0 ? 0 : (i >= n ? n - 1 : i);
        }
        if (mode == 2) {
            const int m = ((i % (2 * n)) + 2 * n) % (2 * n);
            return m < n ? m : 2 * n - 1 - m;
        }
        return ((i % n) + n) % n;
    }

    __device__ inline float3 tex_texel(const TauStatic& S, int t, int i, int j) {
        const long long* rec = S.tex_rec + 7 * t;
        const int width = static_cast<int>(rec[0]), height = static_cast<int>(rec[1]),
                  channels = static_cast<int>(rec[2]);
        const int x = tex_wrapped(i, width, static_cast<int>(rec[3])),
                  y = tex_wrapped(j, height, static_cast<int>(rec[4]));
        const unsigned char* px =
            S.tex_bytes + rec[6] + static_cast<long long>(channels) * (static_cast<long long>(y) * width + x);
        const float r = S.srgb[px[0]];
        return channels < 3 ? make3(r, r, r) : make3(r, S.srgb[px[1]], S.srgb[px[2]]);
    }

    __device__ inline float3 texture_colour(const TauStatic& S, int t, float2 uv) {
        const long long* rec = S.tex_rec + 7 * t;
        const float x = uv.x * static_cast<float>(rec[0]), y = uv.y * static_cast<float>(rec[1]);
        if (rec[5] != 0) {
            return tex_texel(S, t, static_cast<int>(floorf(x)), static_cast<int>(floorf(y)));
        }
        const float fx = x - 0.5f, fy = y - 0.5f;
        const int i = static_cast<int>(floorf(fx)), j = static_cast<int>(floorf(fy));
        const float ax = fx - static_cast<float>(i), ay = fy - static_cast<float>(j);
        const float3 a = tex_texel(S, t, i, j), b = tex_texel(S, t, i + 1, j), c = tex_texel(S, t, i, j + 1),
                     d = tex_texel(S, t, i + 1, j + 1);
        return ((1.0f - ay) * (1.0f - ax)) * a + ((1.0f - ay) * ax) * b + (ay * (1.0f - ax)) * c + (ay * ax) * d;
    }

    // One channel of a texture at uv as a fraction of 255 (channel 0 red, 1 green, 2 blue, 3 alpha).
    __device__ inline float texture_channel(const TauStatic& S, int t, float2 uv, int channel) {
        const long long* rec = S.tex_rec + 7 * t;
        const int width = static_cast<int>(rec[0]), height = static_cast<int>(rec[1]),
                  channels = static_cast<int>(rec[2]);
        int c;
        if (channel == 0) {
            c = 0;
        } else if (channel == 1) {
            c = channels >= 3 ? 1 : 0;
        } else if (channel == 2) {
            c = channels >= 3 ? 2 : 0;
        } else {
            c = channels == 4 ? 3 : (channels == 2 ? 1 : -1);
        }
        if (c < 0) {
            return 1.0f;
        }
        const auto at = [&](int i, int j) {
            const int x = tex_wrapped(i, width, static_cast<int>(rec[3])),
                      y = tex_wrapped(j, height, static_cast<int>(rec[4]));
            return static_cast<float>(
                       S.tex_bytes[rec[6] + static_cast<long long>(channels) * (static_cast<long long>(y) * width + x) +
                                   c]) /
                   255.0f;
        };
        const float x = uv.x * static_cast<float>(width), y = uv.y * static_cast<float>(height);
        if (rec[5] != 0) {
            return at(static_cast<int>(floorf(x)), static_cast<int>(floorf(y)));
        }
        const float fx = x - 0.5f, fy = y - 0.5f;
        const int i = static_cast<int>(floorf(fx)), j = static_cast<int>(floorf(fy));
        const float ax = fx - static_cast<float>(i), ay = fy - static_cast<float>(j);
        return (1.0f - ay) * ((1.0f - ax) * at(i, j) + ax * at(i + 1, j)) +
               ay * ((1.0f - ax) * at(i, j + 1) + ax * at(i + 1, j + 1));
    }

    // base_of / albedo_at: the material's rho, times its base texture's linear colour at the point (a point of the
    // cell's frame; the world point adds the origin).
    __device__ inline float3 base_colour_at(const TauStatic& S, const TauPiece& pc, float3 world_origin, float3 point) {
        if (pc.base_texture < 0) {
            return pc.albedo;
        }
        const float2 b = triangle_barycentric(pc.tp, point + world_origin, S.law.eps);
        const float w0 = 1.0f - b.x - b.y;
        const float2 uv = w0 * pc.tuv[0] + b.x * pc.tuv[1] + b.y * pc.tuv[2];
        const float3 t = texture_colour(S, pc.base_texture, uv);
        return pc.albedo * t;
    }

} // namespace bolt::tau
