// The law of a surface of the glTF 2.0 model (docs/implementation.md 13), as pure
// functions of the material, the side met and two directions: no cell, no scene, no
// tracer. `side` is the frame of the side met (its `m` the normal facing the line);
// `wo` points toward the viewer and `wi` toward the light, both unit.
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // A drawn direction: its weight f cos / p (0 where the draw falls below the side
    // met) and the density p of drawing it.
    struct LawSample {
        Vec3 direction;
        Colour weight;
        Real pdf = 0.0;
    };

    // f(wo, wi) and the density with which the law draws wi from wo. f is the sum of its
    // two parts, each non-negative as made (no difference of terms): `reflected`, the
    // single-scattering reflections and their multiple scattering (what the ray lines carry),
    // and `diffuse`, the diffuse base under the layer (what the field-law line carries).
    struct LawResponse {
        Colour f;
        Colour reflected, diffuse;
        Real pdf = 0.0;
    };

    // The frame of the side met of a surface whose front frame is `front`: the frame
    // itself, or for the back side the one with the normal reversed (right-handed).
    inline Frame side_frame(const Frame& front, bool back) {
        return back ? Frame{front.t1, -1.0 * front.t2, -1.0 * front.m} : front;
    }

    // The metallic-roughness surface (13.1): f and the mixture's density; both 0 if
    // either direction is below the side.
    LawResponse rough_response(const Material& m, const Frame& side, Vec3 wo, Vec3 wi);

    // The supremum, over every direction wi, of `rough_response(m, side, wo, wi).pdf` for a viewer at cos_o = side.m .
    // wo: the sum of the three techniques' own suprema, each weighted by its share as the law draws it: the
    // reflections' G1(mu_o) / (4 pi alpha^2 mu_o) (D's maximum at h = n), the scatter technique's exact supremum over
    // its tabulated shape, the cosine technique's 1 / pi. Exact arithmetic: the caller rounds up. 0 where cos_o <= 0.
    Real rough_density_bound(const Material& m, Real cos_o);

    // Draws wi by the mixture of 13.1: u_lobe chooses the technique, u the direction.
    LawSample rough_sample(const Material& m, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u);

    // The bound of the draw's weight at cos_o (13.1, "Drawing a direction"): no weight
    // of rough_sample from a viewer at cos_o exceeds it, in any channel. Each term of the
    // law is drawn by a density proportional to it (the reflections by the visible
    // normals, the multiple scattering by its own, the diffuse base by the cosine), mixed
    // by the terms' albedos; the bound is the largest ratio of a term's own weight to its
    // share.
    Real rough_weight_bound(const Material& m, Real cos_o);

    // The directional albedo (the integral of f cos over wi) at cos_o of the law as the
    // tables of 13.1 give it, closed form.
    Colour rough_albedo(const Material& m, Real cos_o);

    // The BUDGETS of the law's two parts at cos_o, a channel each: `reflected`, the flux of the
    // single-scattering reflections and their multiple scattering (the part the ray line i = 0
    // carries) and `diffuse`, the flux of the diffuse base under the layer (the field-law line).
    // They are the albedos of the law's terms (13.1) and their sum is `rough_albedo`: at most 1 in
    // every channel BY CONSTRUCTION (the tables' A1 and A5 are means of one set of draws with the same
    // non-negative weights, so 0 <= A5 <= A1 <= 1, and the same weights interpolate them; the
    // dielectric layer's reflected share E <= 1 leaves the base colour 1 - E; F_ms <= 1), not by
    // measurement.
    struct RoughBudgets {
        Colour reflected, diffuse;
    };
    RoughBudgets rough_budgets(const Material& m, Real cos_o);

    // The BUDGETS of the same two parts under a clear coat of factor k and roughness rc (13.6): the law's
    // integral of f (1 - k max(E_c(mu_o), E_c(mu_i))) cos over the hemisphere, the coat's attenuation inside
    // the integral (not the bound 1 - k E_c(mu_o) outside it). Each term of the law keeps its own weight: the
    // single-scattering reflections by the tables M1 and M5 (the integrals of the draws' weights 1 and
    // (1 - o.h)^5 times max(E_c(mu_o), E_c(mu_i)), made once over cos_o, roughness and rc like A1 and A5,
    // looked up trilinearly), the multiple scattering and the diffuse base by the mean of the max over
    // their own density in mu_i, exact over the interpolation of the albedos. k = 0 is `rough_budgets`.
    RoughBudgets rough_budgets_coated(const Material& m, Real cos_o, Real factor, Real coat_roughness);
    // The share of its own albedo a Lambert base keeps under the coat: 1 - k 2 integral
    // max(E_c(mu_o), E_c(mu)) mu dmu, exact over the interpolation of E_c.
    Real lambert_coated_retained(Real cos_o, Real factor, Real coat_roughness);
    // Makes the tables of the coated budgets (at the first call otherwise: call it outside a parallel region).
    void make_coat_tables();

    // The largest albedo a material's walk may carry in a channel: rho for a Lambert
    // reflector or a mirror, the largest rough_albedo over a grid of cosines for the
    // glTF surface. It sets the walk's cut.
    Real albedo_bound(const Material& m);

    // The GGX lobe's albedo tables of 13.1 (the dielectric layer's and the metal's
    // shared part): A1 the albedo for F = 1 and A5 the part of it weighted (1 - o.h)^5,
    // at cosine cos_o and roughness r, read bilinearly between the nodes. The tables
    // are made once, at the first call (call it outside a parallel region).
    struct LayerAlbedo {
        Real a1 = 0.0, a5 = 0.0;
    };
    LayerAlbedo layer_albedo(Real cos_o, Real roughness);
    // Their cosine-weighted means over cos_o at the roughness, 2 integral of A mu dmu,
    // exact over the interpolation.
    LayerAlbedo layer_mean(Real roughness);

    // The material's constants of the law (13.1): what `rough_response` and the rest read of the material alone.
    struct RoughLayers {
        Real metallic = 0.0;
        Colour base;
        Colour f0_dielectric;
        Real roughness = 0.0;
        Real a2 = 0.0;
        LayerAlbedo mean;
        // Kulla and Conty's F_ms of the metal lobe and of the dielectric layer.
        Colour fms_metal, fms_dielectric;
    };

    // THE LAW PREPARED for one (material, side, viewer wo): exactly what `rough_response`, `rough_sample` and
    // `rough_density_bound` compute from the material and the viewer alone, made once (not per direction asked), in
    // the same operations in the same order as the functions made them: every value of the overloads below is the one
    // the signatures with (m, side, wo) give, bit for bit. The viewer must be above the law's normal (`above`): a
    // prepared form of a viewer at or below it holds nothing and the overloads return what the plain functions return
    // there (a zero response, a zero draw, a zero bound). Holds no cache across events: a new event, a new form.
    struct RoughPrepared {
        bool above = false;
        // cos_o = side.m . wo, and wo in the side's frame (the draw's visible normals).
        Real co = 0.0;
        Vec3 wo_local{};
        RoughLayers l;
        // alpha_of(roughness) and the scatter density's normaliser at the roughness.
        Real alpha = 0.0, total = 0.0;
        // The viewer's albedos A1, A5 (layer_albedo(co, roughness)) and the dielectric layer's E at them and at the
        // means (layer_e).
        LayerAlbedo ao;
        Colour eo, e_mean;
        // The multiple scattering: 1 - A1(co), pi (1 - A1_avg) (a denominator not above 0 gives k = 0), and the
        // colour k multiplies.
        Real one_minus_ao = 0.0;
        Real pi_denominator = 0.0;
        bool has_k = false;
        Colour ms_colour;
        // The diffuse base under the layer, per channel: (1 - metallic) c (1 - E(co)), and pi (1 - E_avg) with its
        // positivity.
        Real diffuse_prefix[3] = {0.0, 0.0, 0.0};
        Real diffuse_denominator[3] = {0.0, 0.0, 0.0};
        bool has_diffuse[3] = {false, false, false};
        // The techniques' shares at co and the reflections' G1(co) times theirs, 4 co.
        Real share_specular = 1.0, share_scatter = 0.0, share_diffuse = 0.0;
        Real specular_g1 = 0.0;
        Real four_co = 0.0;
    };

    // The law prepared for the viewer wo above the side (all that `rough_response` and `rough_sample` need of it).
    RoughPrepared rough_prepare(const Material& m, const Frame& side, Vec3 wo);
    // The law prepared for a cosine alone (what `rough_density_bound` needs): `wo_local` is not set.
    RoughPrepared rough_prepare(const Material& m, Real cos_o);
    // The same values as the signatures with (m, side, wo, ...), from the prepared form of (m, side, wo).
    LawResponse rough_response(const RoughPrepared& p, const Frame& side, Vec3 wo, Vec3 wi);
    LawSample rough_sample(const RoughPrepared& p, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u);
    // Individual terms for the two lattices of a formula event. The reflected draw uses the
    // same mixture density as rough_sample, with just the reflected part of its response.
    LawSample rough_reflected_sample(const RoughPrepared& p, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u);
    Colour rough_diffuse(const RoughPrepared& p, LayerAlbedo incoming);
    RoughBudgets rough_budgets(const RoughPrepared& p);
    Real rough_density_bound(const RoughPrepared& p);

    // The law's tables as the law reads them (13.1), for a realisation that holds its own copy: 48 x 48 values A1 and
    // A5 (row j the roughness node (j / 47)^2, column i the cosine node (i / 47)^2), their means over the cosine by
    // roughness node, the scatter density's cumulative by node (48 x 48) and its total by roughness node.
    struct RoughTableData {
        int nodes;
        const Real *a1, *a5, *mean1, *mean5, *cumulative, *total;
    };
    RoughTableData rough_table_data();

    // The coat tables of the coated budgets (13.6), as the law reads them: 48 x 48 x 48 values M1, M5, the scatter and
    // the diffuse part (index (coat roughness * 48 + roughness) * 48 + cosine), and 48 x 48 of the Lambert base's
    // retained share (row: coat roughness, column: cosine). Made at the first call.
    struct CoatTableData {
        int nodes;
        const Real *m1, *m5, *scatter, *diffuse, *lambert;
    };
    CoatTableData coat_table_data();

}  // namespace bolt
