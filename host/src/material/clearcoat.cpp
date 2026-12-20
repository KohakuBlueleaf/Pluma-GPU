#include "bolt/material/clearcoat.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"
#include "bolt/material/ggx.hpp"

namespace bolt {

    namespace {

        // The probability of the coat's technique in the law's own draw.
        Real coat_share(const Coat& coat) {
            return 0.5 * coat.factor;
        }

    }  // namespace

    Real coat_fresnel(Real x) {
        const Real m = 1.0 - std::clamp<Real>(x, 0.0, 1.0);
        const Real m2 = m * m;
        return 0.04 + 0.96 * m2 * m2 * m;
    }

    Real coat_lobe_albedo(Real roughness, Real mu) {
        const LayerAlbedo a = layer_albedo(mu, roughness);
        return 0.04 * a.a1 + 0.96 * a.a5;
    }

    Real coat_attenuation(const Coat& coat, Real cos_o, Real cos_i) {
        return 1.0 -
               coat.factor * std::max(coat_lobe_albedo(coat.roughness, cos_o), coat_lobe_albedo(coat.roughness, cos_i));
    }

    Colour base_response(const Material& base, const Frame& side, Vec3 wo, Vec3 wi) {
        if (base.gltf) {
            return rough_response(base, side, wo, wi).f;
        }
        if (!(dot(side.m, wo) > 0.0) || !(dot(side.m, wi) > 0.0)) {
            return {};
        }
        return (1.0 / PI) * base.rho;
    }

    Real base_density(const Material& base, const Frame& side, Vec3 wo, Vec3 wi) {
        if (base.gltf) {
            return rough_response(base, side, wo, wi).pdf;
        }
        const Real ci = dot(side.m, wi);
        return dot(side.m, wo) > 0.0 && ci > 0.0 ? ci / PI : Real(0.0);
    }

    LawResponse coat_lobe(const Coat& coat, const Frame& side, Vec3 wo, Vec3 wi) {
        LawResponse r;
        const Real co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0) || !(ci > 0.0) || !(coat.factor > 0.0)) {
            return r;
        }
        const Real coat_alpha = ggx::alpha_of(coat.roughness);
        const Real a2 = coat_alpha * coat_alpha;
        const Vec3 h = normalize(wo + wi);
        const Real oh = dot(wo, h);
        const Real D = ggx::ggx_d(side.m, h, a2);
        const Real f = coat.factor * coat_fresnel(oh) * D * ggx::smith_v(co, ci, a2);
        r.f = {f, f, f};
        r.pdf = ggx::smith_g1(co, a2) * D / (4.0 * co);
        return r;
    }

    LawSample coat_lobe_sample(const Coat& coat, const Frame& side, Vec3 wo, Vec2 u) {
        LawSample out;
        const Real co = dot(side.m, wo);
        if (!(co > 0.0) || !(coat.factor > 0.0)) {
            return out;
        }
        const Real alpha = ggx::alpha_of(coat.roughness);
        const Vec3 h = ggx::to_world(side, ggx::visible_normal(alpha, ggx::to_local(side, wo), u));
        const Vec3 wi = (2.0 * dot(wo, h)) * h - wo;
        out.direction = wi;
        const LawResponse r = coat_lobe(coat, side, wo, wi);
        out.pdf = r.pdf;
        if (r.pdf > 0.0) {
            out.weight = (dot(side.m, wi) / r.pdf) * r.f;
        }
        return out;
    }

    LawResponse coated_response(const Material& base, const Coat& coat, const Frame& side, Vec3 wo, Vec3 wi) {
        LawResponse r;
        const Real co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0) || !(ci > 0.0)) {
            return r;
        }
        const LawResponse c = coat_lobe(coat, side, wo, wi);
        r.f = coat_attenuation(coat, co, ci) * base_response(base, side, wo, wi) + c.f;
        const Real p = coat_share(coat);
        r.pdf = p * c.pdf + (1.0 - p) * base_density(base, side, wo, wi);
        return r;
    }

    LawSample coated_sample(const Material& base, const Coat& coat, const Frame& side, Vec3 wo, Real u_technique,
                            Real u_lobe, Vec2 u) {
        LawSample out;
        if (!(dot(side.m, wo) > 0.0)) {
            return out;
        }
        Vec3 wi;
        if (u_technique < coat_share(coat)) {
            wi = coat_lobe_sample(coat, side, wo, u).direction;
        } else if (base.gltf) {
            wi = rough_sample(base, side, wo, u_lobe, u).direction;
        } else {
            wi = square_direction(side, u);
        }
        out.direction = wi;
        const LawResponse r = coated_response(base, coat, side, wo, wi);
        out.pdf = r.pdf;
        if (r.pdf > 0.0) {
            out.weight = (dot(side.m, wi) / r.pdf) * r.f;
        }
        return out;
    }

}  // namespace bolt
