// Metallic-roughness law for the formula batch. Use Real arithmetic on both backends.
// NVCC does not inherit the FP32 host flag -fsingle-precision-constant.
#pragma once

#include "bolt/unified/answer_law_tables.hpp"
#include "bolt/core/squares.hpp"

namespace bolt::law {
    using Layers = RoughLayers;
    constexpr Real F0_DIELECTRIC = Real(0.04);

    BOLT_HOST_DEVICE inline Real maximum(Real a, Real b) {
        return a < b ? b : a;
    }
    BOLT_HOST_DEVICE inline Real minimum(Real a, Real b) {
        return b < a ? b : a;
    }
    BOLT_HOST_DEVICE inline int lower(Real x) {
        return x >= nodes - 2 ? nodes - 2 : static_cast<int>(x);
    }
    BOLT_HOST_DEVICE inline Real alpha_of(const View& v, Real r) {
        return maximum(r * r, v.alpha_min);
    }
    BOLT_HOST_DEVICE inline Real ggx_d(Vec3 n, Vec3 h, Real a2) {
        const Real c = maximum(0.0, dot(n, h));
        const Vec3 p = h - c * n;
        const Real q = a2 * c * c + dot(p, p);
        return a2 / (PI * q * q);
    }

    // Smith's masking of one direction of cosine c.
    BOLT_HOST_DEVICE inline Real smith_g1(Real c, Real a2) {
        return 2.0f * c / (c + std::sqrt(a2 + (1.0f - a2) * c * c));
    }

    BOLT_HOST_DEVICE inline Real smith_v(Real co, Real ci, Real a2) {
        const Real a = ci * std::sqrt(co * co * (1.0f - a2) + a2);
        const Real b = co * std::sqrt(ci * ci * (1.0f - a2) + a2);
        return 0.5f / (a + b);
    }

    BOLT_HOST_DEVICE inline Vec3 to_world(const Frame& f, Vec3 v) {
        return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
    }

    BOLT_HOST_DEVICE inline Vec3 to_local(const Frame& f, Vec3 v) {
        return {dot(v, f.t1), dot(v, f.t2), dot(v, f.m)};
    }

    // A normal drawn from GGX's distribution of those visible from v (a unit
    // vector of the local frame, v.z >= 0) at the square point u (Heitz 2018).
    BOLT_HOST_DEVICE inline Vec3 visible_normal(Real alpha, Vec3 v, const Number& num) {
        const Vec3 vh = normalize(Vec3{alpha * v.x, alpha * v.y, v.z});
        const Real len2 = vh.x * vh.x + vh.y * vh.y;
        const Vec3 a = len2 > 0.0 ? (1.0f / std::sqrt(len2)) * Vec3{-vh.y, vh.x, 0.0} : Vec3{1.0f, 0.0, 0.0};
        const Vec3 b = cross(vh, a);
        const Real r = std::sqrt(num.u.x);
        const Real t1 = r * num.cosine;
        const Real s = 0.5f * (1.0f + vh.z);
        const Real t2 = (1.0f - s) * std::sqrt(maximum(0.0, 1.0f - t1 * t1)) + s * r * num.sine;
        const Vec3 nh = t1 * a + t2 * b + std::sqrt(maximum(0.0, 1.0f - t1 * t1 - t2 * t2)) * vh;
        return normalize(Vec3{alpha * nh.x, alpha * nh.y, maximum(0.0, nh.z)});
    }

    BOLT_HOST_DEVICE inline Real mean(Colour c) {
        return (c.x + c.y + c.z) / 3.0f;
    }

    BOLT_HOST_DEVICE inline Colour schlick(Colour f0, Real c) {
        const Real x = maximum(0.0, 1.0f - c);
        const Real x5 = x * x * x * x * x;
        return f0 + x5 * (Colour{1.0f, 1.0f, 1.0f} - f0);
    }

    BOLT_HOST_DEVICE inline Real axis(Real value) {
        return (nodes - 1) * std::sqrt(minimum(1.0f, maximum(0.0, value)));
    }

    BOLT_HOST_DEVICE inline Real bilinear(const Real* t, Real x, Real y) {
        const int i = lower(x);
        const int j = lower(y);
        const Real fx = x - i, fy = y - j;
        auto at = [&](int a, int b) { return t[static_cast<std::size_t>(b * nodes + a)]; };
        return (1.0f - fy) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) +
               fy * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
    }

    BOLT_HOST_DEVICE inline Real linear(const Real* t, Real y) {
        const int j = lower(y);
        const Real fy = y - j;
        return (1.0f - fy) * t[static_cast<std::size_t>(j)] + fy * t[static_cast<std::size_t>(j + 1)];
    }

    BOLT_HOST_DEVICE inline Real trilinear(const Real* t, Real x, Real y, Real z) {
        const int i = lower(x);
        const int j = lower(y);
        const int k = lower(z);
        const Real fx = x - i, fy = y - j, fz = z - k;
        auto at = [&](int a, int b, int c) { return t[static_cast<std::size_t>((c * nodes + b) * nodes + a)]; };
        Real v = 0.0;
        for (int c = 0; c < 2; ++c) {
            const Real wc = c == 0 ? 1.0f - fz : fz;
            for (int b = 0; b < 2; ++b) {
                const Real wb = b == 0 ? 1.0f - fy : fy;
                v += wc * wb * ((1.0f - fx) * at(i, j + b, k + c) + fx * at(i + 1, j + b, k + c));
            }
        }
        return v;
    }

    BOLT_HOST_DEVICE inline LayerAlbedo albedo(const View& v, Real mu, Real r) {
        const Real x = axis(mu), y = axis(r);
        return {bilinear(v.rough.a1, x, y), bilinear(v.rough.a5, x, y)};
    }
    BOLT_HOST_DEVICE inline Colour multiple_scattering_weight(Colour f, Real e1_avg) {
        auto one = [&](Real v) -> Real { return v * v * e1_avg / (1.0f - v * (1.0f - e1_avg)); };
        return {one(f.x), one(f.y), one(f.z)};
    }

    BOLT_HOST_DEVICE inline Layers layers_of(const View& v, const MaterialData& m) {
        Layers l;
        l.metallic = m.metallic;
        l.base = m.rho;
        const Real d = F0_DIELECTRIC;
        l.f0_dielectric = {d, d, d};
        l.roughness = m.roughness;
        const Real alpha = alpha_of(v, m.roughness);
        l.a2 = alpha * alpha;
        const Real y = axis(m.roughness);
        l.mean = {linear(v.rough.mean1, y), linear(v.rough.mean5, y)};
        const Colour one{1.0f, 1.0f, 1.0f};
        l.fms_metal = multiple_scattering_weight(m.rho + (1.0f / 21.0f) * (one - m.rho), l.mean.a1);
        l.fms_dielectric =
            multiple_scattering_weight(l.f0_dielectric + (1.0f / 21.0f) * (one - l.f0_dielectric), l.mean.a1);
        return l;
    }

    // The dielectric layer's albedo E at the cosine, multiple scattering included,
    // from the tables' values there (13.1).
    BOLT_HOST_DEVICE inline Colour layer_e(const Layers& l, LayerAlbedo a) {
        return (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5} + (1.0f - a.a1) * l.fms_dielectric;
    }

    // The albedo of each of the law's three terms at cos_o, as a colour: the single-
    // scattering reflections, their multiple scattering and the diffuse base.
    struct TermAlbedos {
        Colour specular, scatter, diffuse;
    };

    BOLT_HOST_DEVICE inline TermAlbedos term_albedos(const Layers& l, LayerAlbedo a) {
        const Colour e = layer_e(l, a);
        const Colour metal_ss = (a.a1 - a.a5) * l.base + Colour{a.a5, a.a5, a.a5};
        const Colour dielectric_ss = (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5};
        const Colour one{1.0f, 1.0f, 1.0f};
        TermAlbedos t;
        t.specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
        t.scatter = (1.0f - a.a1) * (l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric);
        t.diffuse = (1.0f - l.metallic) * (l.base * (one - e));
        return t;
    }

    // The sampler's shares of its three techniques at cos_o (the terms' albedos over
    // their sum, the mean over the channels), as drawn: specular normals visible from
    // wo, the scatter density, the cosine. All 0 but the first when nothing is carried.
    struct Shares {
        Real specular = 1.0f, scatter = 0.0, diffuse = 0.0;
    };

    // The shares from the viewer's albedos a = layer_albedo(co, roughness) and the scatter density's normaliser
    // at the roughness (the two things shares_of reads of the viewer and the material).
    BOLT_HOST_DEVICE inline Shares shares_from(const Layers& l, LayerAlbedo a, Real total) {
        const TermAlbedos t = term_albedos(l, a);
        const bool scatters = l.mean.a1 < 1.0f && total > 0.0;
        const Real s = mean(t.specular), m = scatters ? mean(t.scatter) : Real(0.0), d = mean(t.diffuse);
        Shares out;
        if (s + m + d > 0.0) {
            out.specular = s / (s + m + d);
            out.scatter = m / (s + m + d);
            out.diffuse = d / (s + m + d);
        }
        return out;
    }

    // The density of the scatter technique at the cosine mu_i: (1 - A1(mu_i)) mu_i /
    // (pi N), N the normaliser above (`total`) and A1 the layer's albedo at mu_i (`a1`).
    BOLT_HOST_DEVICE inline Real scatter_density(Real total, Real a1, Real ci) {
        if (!(total > 0.0)) {
            return 0.0;
        }
        return maximum(0.0, 1.0f - a1) * ci / (PI * total);
    }

    // The cosine mu_i of the scatter technique drawn by inversion: the density in
    // mu is 2 (1 - A1) mu / N; in s = sqrt(mu) its cumulative is, over each interval
    // between the nodes (A1 linear in s there), a quintic: the interval is found by
    // bisection over the node cumulatives (blended in roughness as A1 is), the
    // position inside it by Newton steps held in the interval's bracket.
    BOLT_HOST_DEVICE inline Real scatter_cosine(const RoughTableData& t, Real roughness, Real u) {
        const Real y = axis(roughness);
        const int j = lower(y);
        const Real fy = y - j;
        auto blend = [&](const Real* a, int i) {
            return (1.0f - fy) * a[static_cast<std::size_t>(j * nodes + i)] +
                   fy * a[static_cast<std::size_t>((j + 1) * nodes + i)];
        };
        const Real target = u * blend(t.cumulative, nodes - 1);
        int lo = 0, hi = nodes - 1;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            (blend(t.cumulative, mid) <= target ? lo : hi) = mid;
        }
        const Real s0 = static_cast<Real>(lo) / (nodes - 1), s1 = static_cast<Real>(lo + 1) / (nodes - 1);
        const Real g0 = 1.0f - blend(t.a1, lo), g1 = 1.0f - blend(t.a1, lo + 1);
        const Real q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
        const Real rest = target - blend(t.cumulative, lo);
        const Real s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
        auto cumulative = [&](Real s) {
            const Real s2 = s * s, s4 = s2 * s2;
            return p * (s4 - s04) + Real(0.8) * q * (s4 * s - s05) - rest;
        };
        Real a = s0, b = s1, s = 0.5f * (s0 + s1);
        for (int it = 0; it < 64; ++it) {
            const Real f = cumulative(s);
            (f > 0.0 ? b : a) = s;
            const Real df = 4.0f * maximum(0.0, p + q * s) * s * s * s;
            Real next = df > 0.0 ? s - f / df : 0.5f * (a + b);
            if (!(next > a && next < b)) {
                next = 0.5f * (a + b);
            }
            if (next == s || next == a || next == b) {
                s = next;
                break;
            }
            s = next;
        }

        return s * s;
    }

    BOLT_HOST_DEVICE inline RoughPrepared rough_prepare(const View& v, const MaterialData& m, const Frame& side,
                                                        Vec3 wo) {
        const Real cos_o = dot(side.m, wo);
        RoughPrepared p;
        p.co = cos_o;
        if (!(cos_o > 0.0)) {
            return p;
        }
        p.above = true;
        p.l = layers_of(v, m);
        const Layers& l = p.l;
        p.alpha = alpha_of(v, m.roughness);
        p.total = linear(v.rough.total, axis(l.roughness));
        p.ao = albedo(v, cos_o, l.roughness);
        p.eo = layer_e(l, p.ao);
        p.e_mean = layer_e(l, l.mean);
        p.one_minus_ao = 1.0f - p.ao.a1;
        const Real denominator = 1.0f - l.mean.a1;
        p.has_k = denominator > 0.0;
        p.pi_denominator = PI * denominator;
        p.ms_colour = l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric;
        const Real base[3] = {l.base.x, l.base.y, l.base.z}, eo[3] = {p.eo.x, p.eo.y, p.eo.z},
                   em[3] = {p.e_mean.x, p.e_mean.y, p.e_mean.z};
        for (int c = 0; c < 3; ++c) {
            const Real d = 1.0f - em[c];
            p.has_diffuse[c] = d > 0.0;
            p.diffuse_prefix[c] = (1.0f - l.metallic) * base[c] * (1.0f - eo[c]);
            p.diffuse_denominator[c] = PI * d;
        }
        const Shares share = shares_from(l, p.ao, p.total);
        p.share_specular = share.specular;
        p.share_scatter = share.scatter;

        p.share_diffuse = share.diffuse;
        p.specular_g1 = share.specular * smith_g1(cos_o, l.a2);
        p.four_co = 4.0f * cos_o;
        p.wo_local = to_local(side, wo);
        return p;
    }

    BOLT_HOST_DEVICE inline LawResponse rough_response(const View& v, const RoughPrepared& p, const Frame& side,
                                                       Vec3 wo, Vec3 wi) {
        LawResponse r;
        const Real ci = dot(side.m, wi);
        if (!p.above || !(ci > 0.0)) {
            return r;
        }
        const Layers& l = p.l;
        const Real co = p.co;
        const Vec3 h = normalize(wo + wi);
        const Real oh = dot(wo, h);
        const Real D = ggx_d(side.m, h, l.a2), V = smith_v(co, ci, l.a2);
        // The reflections: the metal's and the dielectric layer's, by their Fresnel
        // terms at o.h, with their multiple scattering.
        const Colour fresnel = l.metallic * schlick(l.base, oh) + (1.0f - l.metallic) * schlick(l.f0_dielectric, oh);
        const LayerAlbedo ai = albedo(v, ci, l.roughness);
        const Real k = p.has_k ? p.one_minus_ao * (1.0f - ai.a1) / p.pi_denominator : 0.0;
        const Colour ms = k * p.ms_colour;
        // The diffuse base under the layer (the coupling).
        const Colour ei = layer_e(l, ai);
        auto base_of = [&](int c, Real i) -> Real {
            return p.has_diffuse[c] ? p.diffuse_prefix[c] * (1.0f - i) / p.diffuse_denominator[c] : Real(0.0);
        };
        const Colour diffuse{base_of(0, ei.x), base_of(1, ei.y), base_of(2, ei.z)};
        r.reflected = (D * V) * fresnel + ms;
        r.diffuse = diffuse;
        r.f = r.reflected + r.diffuse;
        r.pdf = p.specular_g1 * D / p.four_co + p.share_scatter * scatter_density(p.total, ai.a1, ci) +
                p.share_diffuse * ci / PI;
        return r;
    }

    // own_line consumes only the reflected part of the mixture. Evaluate its density and
    // reflection together, and keep draws below the surface at zero weight.
    BOLT_HOST_DEVICE inline LawSample rough_sample(const View& v, const RoughPrepared& p, const Frame& side, Vec3 wo,
                                                   Real u_lobe, const Number& num) {
        LawSample out{};
        if (!p.above) {
            return out;
        }
        Vec3 wi;
        if (u_lobe < p.share_specular) {
            const Vec3 h = to_world(side, visible_normal(p.alpha, p.wo_local, num));
            wi = (2.0f * dot(wo, h)) * h - wo;
        } else {
            const bool scatter = u_lobe < p.share_specular + p.share_scatter;
            const Real z =
                scatter ? scatter_cosine(v.rough, p.l.roughness, num.u.x) : std::sqrt(maximum(0.0, 1.0f - num.u.x));
            const Real r = std::sqrt(maximum(0.0, 1.0f - z * z));
            wi = to_world(side, Vec3{r * num.cosine, r * num.sine, z});
        }
        out.direction = wi;
        const LawResponse r = rough_response(v, p, side, wo, wi);
        out.pdf = r.pdf;
        if (r.pdf > 0.0) {
            out.weight = (dot(wi, side.m) / r.pdf) * r.reflected;
        }
        return out;
    }

    BOLT_HOST_DEVICE inline Real coat_lobe_albedo(const View& v, Real r, Real mu) {
        const LayerAlbedo a = albedo(v, mu, r);
        return Real(0.04) * a.a1 + Real(0.96) * a.a5;
    }

    BOLT_HOST_DEVICE inline LawSample coat_sample(const View& v, const Frame& side, Vec3 wo, Real factor,
                                                  Real roughness, const Number& num) {
        LawSample out{};
        const Real co = dot(side.m, wo);
        if (!(co > 0.0) || !(factor > 0.0)) {
            return out;
        }
        const Real alpha = alpha_of(v, roughness);
        const Vec3 drawn = to_world(side, visible_normal(alpha, to_local(side, wo), num));
        const Vec3 wi = (2.0f * dot(wo, drawn)) * drawn - wo;
        out.direction = wi;
        const Real ci = dot(side.m, wi);
        if (!(ci > 0.0)) {
            return out;
        }
        const Vec3 h = normalize(wo + wi);
        const Real a2 = alpha * alpha, D = ggx_d(side.m, h, a2);
        const Real m = 1.0f - minimum(1.0f, maximum(0.0, dot(wo, h))), m2 = m * m;
        const Real fresnel = Real(0.04) + Real(0.96) * m2 * m2 * m;
        const Real f = factor * fresnel * D * smith_v(co, ci, a2);
        out.pdf = smith_g1(co, a2) * D / (4.0f * co);
        if (out.pdf > 0.0) {
            out.weight = (ci / out.pdf) * Colour{f, f, f};
        }
        return out;
    }

    BOLT_HOST_DEVICE inline RoughBudgets rough_budgets(const View& v, const RoughPrepared& p, Real k, Real rc) {
        if (!p.above) {
            return {};
        }
        const Real cos_o = p.co;
        const Layers& l = p.l;
        const LayerAlbedo a = p.ao;
        const TermAlbedos t = term_albedos(l, a);
        if (!(k > 0.0)) {
            return {t.specular + t.scatter, t.diffuse};
        }
        const CoatTableData& ct = v.coat;
        const Real x = axis(cos_o), y = axis(l.roughness), z = axis(rc);
        // The reflections: the draws' mean of (weight) max(E_c(mu_o), E_c(mu_i)) from the tables.
        const Real a1 = a.a1 - k * trilinear(ct.m1, x, y, z), a5 = a.a5 - k * trilinear(ct.m5, x, y, z);
        const Colour metal_ss = (a1 - a5) * l.base + Colour{a5, a5, a5};
        const Colour dielectric_ss = (a1 - a5) * l.f0_dielectric + Colour{a5, a5, a5};
        const Colour specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
        // The multiple scattering and the diffuse base keep one minus k the mean of the max over their density.
        const Real scatter_kept = 1.0f - k * trilinear(ct.scatter, x, y, z);
        const Real diffuse_kept = 1.0f - k * trilinear(ct.diffuse, x, y, z);
        RoughBudgets out{specular + scatter_kept * t.scatter, diffuse_kept * t.diffuse};
        // The law passes at most all it receives: the coat's lobe k E_c and the base's two budgets add to at most 1 in
        // every channel. The tables' interpolation can put the sum above 1 (by 4e-5 at most, where the base albedo is
        // 1: a white metal under a full coat at a grazing arrival), so the base's budgets are capped by that bound
        // there: the one place a budget is the table's estimate capped, not the integral.
        const Real coat = k * coat_lobe_albedo(v, rc, cos_o);
        Real* r[3] = {&out.reflected.x, &out.reflected.y, &out.reflected.z};
        Real* d[3] = {&out.diffuse.x, &out.diffuse.y, &out.diffuse.z};
        for (int c = 0; c < 3; ++c) {
            const Real room = maximum(0.0, 1.0f - coat), sum = *r[c] + *d[c];
            if (sum > room && sum > 0.0) {
                *r[c] *= room / sum;
                *d[c] *= room / sum;
            }
        }
        return out;
    }
}  // namespace bolt::law
