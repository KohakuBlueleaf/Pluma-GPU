// The kind of a surface and the layout of its ray lines (surface_event.cpp surface_kind, line_layout): the base's lines, the coat's lobe, the
// straight pass, then the field-law line n. Compiles for the host and the device.
#pragma once
#include "src/read/physics/material.cuh"

namespace bcu {

    enum SurfaceKindD : int { SK_LAMBERT = 0, SK_MIRROR = 1, SK_GLASS = 2, SK_FROSTED = 3, SK_ROUGH = 4 };

    // The kind of a material (surface_kind): a transmitting glTF material is a smooth (roughness 0) or a frosted dielectric.
    BCU_FN int sharp_kind(const SceneView& s, int material) {
        const float* mf = s.material_f + material_col::F * material;
        const int* mi = s.material_i + material_col::I * material;
        const bool gltf = mi[material_col::GLTF] != 0;
        if (gltf && mf[material_col::TRANSMISSION] > 0.0f) {
            return mf[material_col::ROUGHNESS] == 0.0f ? SK_GLASS : SK_FROSTED;
        }
        return gltf ? SK_ROUGH : (mi[material_col::MIRROR] != 0 ? SK_MIRROR : SK_LAMBERT);
    }

    // The layout of an event's ray lines (line_layout): the base's, the coat's lobe, the straight pass.
    struct LineLayoutD {
        int base, coat_index, straight_index, n;
        bool coat, straight;
    };

    BCU_FN LineLayoutD sharp_layout(const SceneView& s, int material) {
        const int kind = sharp_kind(s, material);
        const float* mf = s.material_f + material_col::F * material;
        LineLayoutD l{};
        l.base = kind == SK_LAMBERT ? 0 : (kind == SK_GLASS ? 2 : 1);
        l.coat = mf[material_col::COAT_FACTOR] > 0.0f || s.material_i[material_col::I * material + material_col::COAT_FACTOR_TEXTURE] >= 0;
        // The opacity is partial where the mode is not opaque (material/opacity.hpp OpacityLaw::partial).
        l.straight = s.material_i[material_col::I * material + material_col::OPACITY_MODE] != 0;
        int next = l.base;
        l.coat_index = l.coat ? next++ : -1;
        l.straight_index = l.straight ? next++ : -1;
        l.n = next;
        return l;
    }

    // The clear coat at a point: its factor and roughness, each times its texture's channel there (surface_event.cpp coat_of).
    struct Coat {
        float factor, roughness;
    };

    BCU_FN Coat coat_at(const SceneView& s, int triangle, int material, float3 world) {
        const float* mf = s.material_f + material_col::F * material;
        const int* mi = s.material_i + material_col::I * material;
        Coat c{mf[material_col::COAT_FACTOR], mf[material_col::COAT_ROUGHNESS]};
        if (mi[material_col::COAT_FACTOR_TEXTURE] >= 0 || mi[material_col::COAT_ROUGHNESS_TEXTURE] >= 0) {
            const float2 b = triangle_barycentric(s.tri_p + 9 * triangle, world);
            const float* uv = s.tri_uv + 6 * triangle;
            const float w0 = 1.0f - b.x - b.y;
            const float2 q = make2(w0 * uv[0] + b.x * uv[2] + b.y * uv[4], w0 * uv[1] + b.x * uv[3] + b.y * uv[5]);
            if (mi[material_col::COAT_FACTOR_TEXTURE] >= 0) {
                c.factor *= texture_channel(s, mi[material_col::COAT_FACTOR_TEXTURE], q, 0);
            }
            if (mi[material_col::COAT_ROUGHNESS_TEXTURE] >= 0) {
                c.roughness *= texture_channel(s, mi[material_col::COAT_ROUGHNESS_TEXTURE], q, 1);
            }
        }
        return c;
    }

    // Whether a material's event gives nothing but the branches of a smooth glass or a mirror: no coat, no partial cover.
    BCU_FN bool smooth_material(const SceneView& scene, int material) {
        const int kind = sharp_kind(scene, material);
        const LineLayoutD layout = sharp_layout(scene, material);
        return (kind == SK_MIRROR || kind == SK_GLASS) && !layout.coat && !layout.straight;
    }

    // Whether the event of the slot q has to be spawned by a warp (the straight pass of a partly covered surface, a clear coat on a mirror or a glass), where
    // the lobes' mask does not decide it (that is, the other events that have lines: a rough surface or a coat, whose mask is made at the step).
    BCU_FN bool spawn_by_warp_always(const SceneView& scene, int material) {
        const LineLayoutD layout = sharp_layout(scene, material);
        const int kind = sharp_kind(scene, material);
        return layout.straight || (layout.coat && (kind == SK_MIRROR || kind == SK_GLASS));
    }

}  // namespace bcu
