// The materials as the row reads them: the base colour of a triangle's point with its texture (scene/base_colour.cpp,
// scene/texture.cpp), and the emission of a surface with its coverage (frontend/triangles/surface_event.cpp).
#pragma once
#include "src/read/physics/cell.cuh"

namespace bcu {

    namespace material_col {
        // material.f: rho(3) emitted(3) metallic roughness transmission ior attenuation(3) opacity_cutoff opacity_factor ...
        constexpr int RHO = 0, EMITTED = 3, METALLIC = 6, ROUGHNESS = 7, TRANSMISSION = 8, IOR = 9, OPACITY_CUTOFF = 13, OPACITY_FACTOR = 14, COAT_FACTOR = 15, COAT_ROUGHNESS = 16, NORMAL_SCALE = 17, F = 18;
        // material.i: mirror gltf base_texture opacity_mode opacity_texture coat_factor_texture coat_roughness_texture normal_texture
        constexpr int MIRROR = 0, GLTF = 1, BASE_TEXTURE = 2, OPACITY_MODE = 3, OPACITY_TEXTURE = 4, COAT_FACTOR_TEXTURE = 5, COAT_ROUGHNESS_TEXTURE = 6, NORMAL_TEXTURE = 7, I = 8;
    }  // namespace material_col

    // The barycentric weights (b1, b2) of the corners 1 and 2 of the triangle p at x (frontend/common/triangle_barycentric.hpp).
    BCU_FN float2 triangle_barycentric(const float* p, float3 x) {
        const float3 p0 = make3(p[0], p[1], p[2]), p1 = make3(p[3], p[4], p[5]), p2 = make3(p[6], p[7], p[8]);
        const float3 e1 = p1 - p0, e2 = p2 - p0, r = x - p0;
        const float3 n = cross(e1, e2);
        const float nn = dot(n, n), d11 = dot(e1, e1), d22 = dot(e2, e2);
        const float eps = EPSILON;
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

    // The texel index for a position i on an axis of n texels (scene/texture.cpp wrapped): mode 0 repeat, 1 clamp, 2 mirror.
    BCU_FN int wrapped(int i, int n, int mode) {
        if (mode == 1) {
            return i < 0 ? 0 : (i >= n ? n - 1 : i);
        }
        if (mode == 2) {
            const int m = ((i % (2 * n)) + 2 * n) % (2 * n);
            return m < n ? m : 2 * n - 1 - m;
        }
        return ((i % n) + n) % n;
    }

    BCU_FN float srgb_to_linear(int code) {
        const float c = static_cast<float>(code) / 255.0f;
        return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
    }

    // The texel (i, j) of texture `t`, wrapped, as a linear colour.
    // `decode`: the sRGB colours of a base colour; else the plain codes over 255 (a normal, a coverage, a factor: texture_channel.cpp).
    BCU_FN float3 texel(const SceneView& s, int t, int i, int j, bool decode = true) {
        const std::int64_t* rec = s.texture_i + 7 * t;
        const int width = static_cast<int>(rec[0]), height = static_cast<int>(rec[1]), channels = static_cast<int>(rec[2]);
        const int x = wrapped(i, width, static_cast<int>(rec[3])), y = wrapped(j, height, static_cast<int>(rec[4]));
        const std::uint8_t* px = s.texture_bytes + rec[6] + static_cast<std::int64_t>(channels) * (static_cast<std::int64_t>(y) * width + x);
        if (!decode) {
            const float r = static_cast<float>(px[0]) / 255.0f;
            return channels < 3 ? make3(r, r, r) : make3(r, static_cast<float>(px[1]) / 255.0f, static_cast<float>(px[2]) / 255.0f);
        }
        const float r = srgb_to_linear(px[0]);
        return channels < 3 ? make3(r, r, r) : make3(r, srgb_to_linear(px[1]), srgb_to_linear(px[2]));
    }

    BCU_FN float3 texture_colour(const SceneView& s, int t, float2 uv, bool decode = true) {
        const std::int64_t* rec = s.texture_i + 7 * t;
        const float x = uv.x * static_cast<float>(rec[0]), y = uv.y * static_cast<float>(rec[1]);
        if (rec[5] != 0) {
            return texel(s, t, static_cast<int>(floorf(x)), static_cast<int>(floorf(y)), decode);
        }
        const float fx = x - 0.5f, fy = y - 0.5f;
        const int i = static_cast<int>(floorf(fx)), j = static_cast<int>(floorf(fy));
        const float ax = fx - static_cast<float>(i), ay = fy - static_cast<float>(j);
        const float3 a = texel(s, t, i, j, decode), b = texel(s, t, i + 1, j, decode), c = texel(s, t, i, j + 1, decode),
                     d = texel(s, t, i + 1, j + 1, decode);
        return ((1.0f - ay) * (1.0f - ax)) * a + ((1.0f - ay) * ax) * b + (ay * (1.0f - ax)) * c + (ay * ax) * d;
    }

    // One channel of a texture at uv, as a fraction of 255 (frontend/triangles/texture_channel.cpp): channel 0 red, 1 green, 2 blue,
    // 3 alpha (the alpha of an image of 4 channels, or the second of 2; 1 where it has none).
    BCU_FN float texture_channel(const SceneView& s, int t, float2 uv, int channel) {
        const std::int64_t* rec = s.texture_i + 7 * t;
        const int width = static_cast<int>(rec[0]), height = static_cast<int>(rec[1]), channels = static_cast<int>(rec[2]);
        int c = channel;
        if (channel == 3) {
            c = channels == 4 ? 3 : (channels == 2 ? 1 : -1);
        } else if (channel > 0 && channels < 3) {
            c = 0;
        }
        if (c < 0) {
            return 1.0f;
        }
        const auto at = [&](int i, int j) {
            const int x = wrapped(i, width, static_cast<int>(rec[3])), y = wrapped(j, height, static_cast<int>(rec[4]));
            return static_cast<float>(s.texture_bytes[rec[6] + static_cast<std::int64_t>(channels) * (static_cast<std::int64_t>(y) * width + x) + c]) /
                   255.0f;
        };
        const float x = uv.x * static_cast<float>(width), y = uv.y * static_cast<float>(height);
        if (rec[5] != 0) {
            return at(static_cast<int>(floorf(x)), static_cast<int>(floorf(y)));
        }
        const float fx = x - 0.5f, fy = y - 0.5f;
        const int i = static_cast<int>(floorf(fx)), j = static_cast<int>(floorf(fy));
        const float ax = fx - static_cast<float>(i), ay = fy - static_cast<float>(j);
        return (1.0f - ay) * ((1.0f - ax) * at(i, j) + ax * at(i + 1, j)) + ay * ((1.0f - ax) * at(i, j + 1) + ax * at(i + 1, j + 1));
    }

    // The coverage of a material's surface (scene/material opacity.cpp, triangle_region coverage_at) at a triangle's point `world`:
    // 1 for an opaque material, 1 or 0 for a mask against the cutoff, the alpha for a blend.
    BCU_FN float coverage_at(const SceneView& s, int triangle, int material, float3 world) {
        const int mode = s.material_i[material_col::I * material + material_col::OPACITY_MODE];
        if (mode == 0) {
            return 1.0f;
        }
        const float* m = s.material_f + material_col::F * material;
        float alpha = m[material_col::OPACITY_FACTOR];
        const int texture = s.material_i[material_col::I * material + material_col::OPACITY_TEXTURE];
        if (texture >= 0) {
            const float2 b = triangle_barycentric(s.tri_p + 9 * triangle, world);
            const float* uv = s.tri_uv + 6 * triangle;
            const float w0 = 1.0f - b.x - b.y;
            alpha = alpha * texture_channel(s, texture, make2(w0 * uv[0] + b.x * uv[2] + b.y * uv[4], w0 * uv[1] + b.x * uv[3] + b.y * uv[5]), 3);
        }
        if (mode == 1) {
            return alpha >= m[material_col::OPACITY_CUTOFF] ? 1.0f : 0.0f;
        }
        return fminf(1.0f, fmaxf(0.0f, alpha));
    }

    // The coverage of a surface met at piece row `prow` (surface_cover): 0 at the back of a triangle that is not two-sided (its own flag, not the
    // piece's, which a partly covered material also sets) unless the material transmits.
    BCU_FN float surface_cover(const SceneView& s, int prow, int material, bool back, bool transmits, float3 world) {
        const int triangle = s.piece_tri[prow];
        if (back && s.tri_i[3 * triangle + 1] == 0 && !transmits) {
            return 0.0f;
        }
        return coverage_at(s, triangle, material, world);
    }

    // The material's base colour at the barycentric weights w of a triangle's point.
    BCU_FN float3 base_colour(const SceneView& s, int triangle, int material, float3 w) {
        const float* m = s.material_f + material_col::F * material;
        const float3 rho = make3(m[material_col::RHO], m[material_col::RHO + 1], m[material_col::RHO + 2]);
        const int texture = s.material_i[material_col::I * material + material_col::BASE_TEXTURE];
        if (texture < 0) {
            return rho;
        }
        const float* uv = s.tri_uv + 6 * triangle;
        const float2 q = make2(w.x * uv[0] + w.y * uv[2] + w.z * uv[4], w.x * uv[1] + w.y * uv[3] + w.z * uv[5]);
        const float3 t = texture_colour(s, texture, q);
        return make3(rho.x * t.x, rho.y * t.y, rho.z * t.z);
    }

}  // namespace bcu
