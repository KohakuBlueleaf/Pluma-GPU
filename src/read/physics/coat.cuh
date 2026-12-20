// The clear coat's law (material/clearcoat.cpp, docs 13.6): a dielectric layer of index 1.5 over a base. The coat's lobe alone, what the coat leaves
// of the base between two directions, and the lobe's own draw. Compiles for the host and the device.
#pragma once
#include "src/read/physics/law.cuh"
#include "src/read/physics/layout.cuh"

namespace bcu {

    // F_c(x) = 0.04 + 0.96 (1 - x)^5, the coat's Fresnel term at x = wo.h.
    BCU_FN float coat_fresnel(float x) {
        const float m = 1.0f - fminf(1.0f, fmaxf(0.0f, x));
        const float m2 = m * m;
        return 0.04f + 0.96f * m2 * m2 * m;
    }

    // The albedo of the coat's lobe alone for a factor 1, E_c(mu) = 0.04 A1 + 0.96 A5, at the coat's roughness.
    BCU_FN float coat_lobe_albedo(const SceneView& s, float roughness, float mu) {
        const LayerAlbedo a = layer_albedo(s, mu, roughness);
        return 0.04f * a.a1 + 0.96f * a.a5;
    }

    // What the coat leaves of the base between two directions: 1 - k max(E_c(mu_o), E_c(mu_i)).
    BCU_FN float coat_attenuation(const SceneView& s, const Coat& coat, float cos_o, float cos_i) {
        return 1.0f - coat.factor * fmaxf(coat_lobe_albedo(s, coat.roughness, cos_o), coat_lobe_albedo(s, coat.roughness, cos_i));
    }

    // The coat's lobe alone, k F_c D V (a channel's one value) and the density of the visible normal's reflection; both 0 below the side.
    BCU_FN LawResponse coat_lobe(const SceneView& s, const Coat& coat, const Frame& side, float3 wo, float3 wi) {
        LawResponse r{};
        const float co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0f) || !(ci > 0.0f) || !(coat.factor > 0.0f)) {
            return r;
        }
        const float alpha = alpha_of(s, coat.roughness);
        const float a2 = alpha * alpha;
        const float3 h = normalize(wo + wi);
        const float oh = dot(wo, h);
        const float D = ggx_d(side.m, h, a2);
        const float f = coat.factor * coat_fresnel(oh) * D * smith_v(co, ci, a2);
        r.f = make3(f, f, f);
        r.pdf = smith_g1(co, a2) * D / (4.0f * co);
        return r;
    }

    // Draws wi from the coat's visible normals at the square point u: weight k F_c G2 / G1, the density the lobe's; weight 0 where the reflection
    // falls below the side.
    BCU_FN LawSample coat_lobe_sample(const SceneView& s, const Coat& coat, const Frame& side, float3 wo, float2 u) {
        LawSample out{};
        const float co = dot(side.m, wo);
        if (!(co > 0.0f) || !(coat.factor > 0.0f)) {
            return out;
        }
        const float alpha = alpha_of(s, coat.roughness);
        const float3 h = to_world(side, visible_normal(alpha, to_local(side, wo), u));
        const float3 wi = (2.0f * dot(wo, h)) * h - wo;
        out.direction = wi;
        const LawResponse r = coat_lobe(s, coat, side, wo, wi);
        out.pdf = r.pdf;
        if (r.pdf > 0.0f) {
            out.weight = (dot(side.m, wi) / r.pdf) * r.f;
        }
        return out;
    }

}  // namespace bcu
