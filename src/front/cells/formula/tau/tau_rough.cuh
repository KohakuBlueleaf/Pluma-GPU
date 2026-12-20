// The metallic-roughness law of a surface on the device (material/gltf.cpp, material/ggx.hpp): the law prepared for one
// viewer, its response and density, the draw of a direction, and the budgets of its two parts. COPIED from our read's
// device headers, device/law.cuh of the read (at the root of this repository) (the same quantities, checked there
// against the same CPU program) and response.cuh (rough_budgets), with the read's SceneView replaced by TauStatic's
// tables, its Frame by F3Frame and its sine and cosine by formula_trig.hpp. Included by tau_law.cu only.
#pragma once

#include "tau_math.cuh"
#include "tau_static.hpp"

namespace bolt::tau {

    namespace rough {

        TAU_DEV float3 to_world(const F3Frame& f, float3 v) {
            return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
        }
        TAU_DEV float3 to_local(const F3Frame& f, float3 v) {
            return make3(dot(v, f.t1), dot(v, f.t2), dot(v, f.m));
        }
        TAU_DEV float3 operator*(float3 a, float s) {
            return make_float3(s * a.x, s * a.y, s * a.z);
        }

        constexpr int LAW_NODES = 48;
        constexpr float F0_DIELECTRIC = 0.04f;

        TAU_DEV float mean3(float3 c) {
            return (c.x + c.y + c.z) / 3.0f;
        }
        TAU_DEV float3 mul3(float3 a, float3 b) {
            return make3(a.x * b.x, a.y * b.y, a.z * b.z);
        }

        TAU_DEV float alpha_of(const TauStatic& s, float roughness) {
            return fmaxf(roughness * roughness, s.rough_alpha_min);
        }

        // GGX's distribution of normals at the half vector h of the normal n, the perpendicular part taken from the
        // vector.
        TAU_DEV float ggx_d(float3 n, float3 h, float a2) {
            const float c = fmaxf(0.0f, dot(n, h));
            const float3 p = h - c * n;
            const float q = a2 * c * c + dot(p, p);
            return a2 / (TAU_PI * q * q);
        }

        TAU_DEV float smith_g1(float c, float a2) {
            return 2.0f * c / (c + sqrtf(a2 + (1.0f - a2) * c * c));
        }

        TAU_DEV float smith_v(float co, float ci, float a2) {
            const float a = ci * sqrtf(co * co * (1.0f - a2) + a2);
            const float b = co * sqrtf(ci * ci * (1.0f - a2) + a2);
            return 0.5f / (a + b);
        }

        // A normal drawn from GGX's distribution of those visible from v (Heitz 2018), a unit vector of the local
        // frame.
        TAU_DEV float3 visible_normal(float alpha, float3 v, float2 u) {
            const float3 vh = normalize(make3(alpha * v.x, alpha * v.y, v.z));
            const float len2 = vh.x * vh.x + vh.y * vh.y;
            const float3 a = len2 > 0.0f ? (1.0f / sqrtf(len2)) * make3(-vh.y, vh.x, 0.0f) : make3(1.0f, 0.0f, 0.0f);
            const float3 b = cross(vh, a);
            const float r = sqrtf(u.x), phi = 2.0f * TAU_PI * u.y;
            float cphi, sphi;
            bolt::trig::sin_cos(phi, &sphi, &cphi);
            const float t1 = r * cphi;
            const float s = 0.5f * (1.0f + vh.z);
            const float t2 = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - t1 * t1)) + s * r * sphi;
            const float3 nh = t1 * a + t2 * b + sqrtf(fmaxf(0.0f, 1.0f - t1 * t1 - t2 * t2)) * vh;
            return normalize(make3(alpha * nh.x, alpha * nh.y, fmaxf(0.0f, nh.z)));
        }

        // The coordinate of a value in [0, 1] on the tables' axis (value = (node / 47)^2).
        TAU_DEV float table_axis(float value) {
            return static_cast<float>(LAW_NODES - 1) * sqrtf(fminf(1.0f, fmaxf(0.0f, value)));
        }

        TAU_DEV float table_bilinear(const float* t, float x, float y) {
            const int i = min(LAW_NODES - 2, static_cast<int>(x)), j = min(LAW_NODES - 2, static_cast<int>(y));
            const float fx = x - static_cast<float>(i), fy = y - static_cast<float>(j);
            return (1.0f - fy) * ((1.0f - fx) * t[j * LAW_NODES + i] + fx * t[j * LAW_NODES + i + 1]) +
                   fy * ((1.0f - fx) * t[(j + 1) * LAW_NODES + i] + fx * t[(j + 1) * LAW_NODES + i + 1]);
        }

        TAU_DEV float table_linear(const float* t, float y) {
            const int j = min(LAW_NODES - 2, static_cast<int>(y));
            const float fy = y - static_cast<float>(j);
            return (1.0f - fy) * t[j] + fy * t[j + 1];
        }

        struct LayerAlbedo {
            float a1, a5;
        };

        TAU_DEV LayerAlbedo layer_albedo(const TauStatic& s, float cos_o, float roughness) {
            const float x = table_axis(cos_o), y = table_axis(roughness);
            return LayerAlbedo{table_bilinear(s.rough_a1, x, y), table_bilinear(s.rough_a5, x, y)};
        }

        TAU_DEV LayerAlbedo layer_mean(const TauStatic& s, float roughness) {
            const float y = table_axis(roughness);
            return LayerAlbedo{table_linear(s.rough_mean1, y), table_linear(s.rough_mean5, y)};
        }

        TAU_DEV float scatter_total(const TauStatic& s, float roughness) {
            return table_linear(s.rough_total, table_axis(roughness));
        }

        TAU_DEV float3 schlick(float3 f0, float c) {
            const float x = fmaxf(0.0f, 1.0f - c);
            const float x5 = x * x * x * x * x;
            return f0 + x5 * (make3(1.0f, 1.0f, 1.0f) - f0);
        }

        TAU_DEV float3 multiple_scattering_weight(float3 f, float e1_avg) {
            const auto one = [&](float v) { return v * v * e1_avg / (1.0f - v * (1.0f - e1_avg)); };
            return make3(one(f.x), one(f.y), one(f.z));
        }

        // The material's constants of the law (13.1).
        struct RoughLayers {
            float metallic;
            float3 base, f0_dielectric;
            float roughness, a2;
            LayerAlbedo mean;
            float3 fms_metal, fms_dielectric;
        };

        TAU_DEV RoughLayers layers_of(const TauStatic& s, float metallic, float roughness, float3 base) {
            RoughLayers l;
            l.metallic = metallic;
            l.base = base;
            l.f0_dielectric = make3(F0_DIELECTRIC, F0_DIELECTRIC, F0_DIELECTRIC);
            l.roughness = roughness;
            const float alpha = alpha_of(s, roughness);
            l.a2 = alpha * alpha;
            l.mean = layer_mean(s, roughness);
            const float3 one = make3(1.0f, 1.0f, 1.0f);
            l.fms_metal = multiple_scattering_weight(base + (1.0f / 21.0f) * (one - base), l.mean.a1);
            l.fms_dielectric =
                multiple_scattering_weight(l.f0_dielectric + (1.0f / 21.0f) * (one - l.f0_dielectric), l.mean.a1);
            return l;
        }

        // The dielectric layer's albedo E at the cosine, multiple scattering included.
        TAU_DEV float3 layer_e(const RoughLayers& l, LayerAlbedo a) {
            return (a.a1 - a.a5) * l.f0_dielectric + make3(a.a5, a.a5, a.a5) + (1.0f - a.a1) * l.fms_dielectric;
        }

        struct TermAlbedos {
            float3 specular, scatter, diffuse;
        };

        TAU_DEV TermAlbedos term_albedos(const RoughLayers& l, LayerAlbedo a) {
            const float3 e = layer_e(l, a);
            const float3 metal_ss = (a.a1 - a.a5) * l.base + make3(a.a5, a.a5, a.a5);
            const float3 dielectric_ss = (a.a1 - a.a5) * l.f0_dielectric + make3(a.a5, a.a5, a.a5);
            const float3 one = make3(1.0f, 1.0f, 1.0f);
            TermAlbedos t;
            t.specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
            t.scatter = (1.0f - a.a1) * (l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric);
            t.diffuse = (1.0f - l.metallic) * mul3(l.base, one - e);
            return t;
        }

        struct Shares {
            float specular, scatter, diffuse;
        };

        TAU_DEV Shares shares_from(const RoughLayers& l, LayerAlbedo a, float total) {
            const TermAlbedos t = term_albedos(l, a);
            const bool scatters = l.mean.a1 < 1.0f && total > 0.0f;
            const float sp = mean3(t.specular), m = scatters ? mean3(t.scatter) : 0.0f, d = mean3(t.diffuse);
            Shares out{1.0f, 0.0f, 0.0f};
            if (sp + m + d > 0.0f) {
                out.specular = sp / (sp + m + d);
                out.scatter = m / (sp + m + d);
                out.diffuse = d / (sp + m + d);
            }
            return out;
        }

        // The density of the scatter technique at the cosine mu_i.
        TAU_DEV float scatter_density(float total, float a1, float ci) {
            if (!(total > 0.0f)) {
                return 0.0f;
            }
            return fmaxf(0.0f, 1.0f - a1) * ci / (TAU_PI * total);
        }

        TAU_DEV float blend_row(const float* a, int j, float fy, int i) {
            return (1.0f - fy) * a[j * LAW_NODES + i] + fy * a[(j + 1) * LAW_NODES + i];
        }

        // The cosine mu_i of the scatter technique drawn by inversion (bisection over the nodes, Newton steps in the
        // bracket).
        TAU_DEV float scatter_cosine(const TauStatic& sv, float roughness, float u) {
            const float y = table_axis(roughness);
            const int j = min(LAW_NODES - 2, static_cast<int>(y));
            const float fy = y - static_cast<float>(j);
            const float* cum = sv.rough_cumulative;
            const float* a1 = sv.rough_a1;
            const float target = u * blend_row(cum, j, fy, LAW_NODES - 1);
            int lo = 0, hi = LAW_NODES - 1;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                if (blend_row(cum, j, fy, mid) <= target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const float s0 = static_cast<float>(lo) / static_cast<float>(LAW_NODES - 1);
            const float s1 = static_cast<float>(lo + 1) / static_cast<float>(LAW_NODES - 1);
            const float g0 = 1.0f - blend_row(a1, j, fy, lo), g1 = 1.0f - blend_row(a1, j, fy, lo + 1);
            const float q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
            const float rest = target - blend_row(cum, j, fy, lo);
            const float s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
            float a = s0, b = s1, s = 0.5f * (s0 + s1);
            for (int it = 0; it < 64; ++it) {
                const float s2 = s * s, s4 = s2 * s2;
                const float f = p * (s4 - s04) + 0.8f * q * (s4 * s - s05) - rest;
                if (f > 0.0f) {
                    b = s;
                } else {
                    a = s;
                }
                const float df = 4.0f * fmaxf(0.0f, p + q * s) * s * s * s;
                float next = df > 0.0f ? s - f / df : 0.5f * (a + b);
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

        // The law prepared for one viewer (material/gltf.hpp RoughPrepared).
        struct alignas(16) RoughPrepared { // (16: a warp loads the record of a slot by quarters of 16 bytes)
            bool above;
            float co;
            float3 wo_local;
            RoughLayers l;
            float alpha, total;
            LayerAlbedo ao;
            float3 eo, e_mean;
            float one_minus_ao, pi_denominator;
            bool has_k;
            float3 ms_colour;
            float diffuse_prefix[3], diffuse_denominator[3];
            bool has_diffuse[3];
            float share_specular, share_scatter, share_diffuse, specular_g1, four_co;
        };

        TAU_DEV RoughPrepared rough_prepare(const TauStatic& s, float metallic, float roughness, float3 base,
                                            const F3Frame& side, float3 wo) {
            RoughPrepared p{};
            p.co = dot(side.m, wo);
            p.share_specular = 1.0f;
            if (!(p.co > 0.0f)) {
                return p;
            }
            p.above = true;
            p.wo_local = to_local(side, wo);
            p.l = layers_of(s, metallic, roughness, base);
            const RoughLayers& l = p.l;
            p.alpha = alpha_of(s, roughness);
            p.total = scatter_total(s, l.roughness);
            p.ao = layer_albedo(s, p.co, l.roughness);
            p.eo = layer_e(l, p.ao);
            p.e_mean = layer_e(l, l.mean);
            p.one_minus_ao = 1.0f - p.ao.a1;
            const float denominator = 1.0f - l.mean.a1;
            p.has_k = denominator > 0.0f;
            p.pi_denominator = TAU_PI * denominator;
            p.ms_colour = l.metallic * l.fms_metal + (1.0f - l.metallic) * l.fms_dielectric;
            const float b[3] = {l.base.x, l.base.y, l.base.z}, eo[3] = {p.eo.x, p.eo.y, p.eo.z},
                        em[3] = {p.e_mean.x, p.e_mean.y, p.e_mean.z};
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float d = 1.0f - em[c];
                p.has_diffuse[c] = d > 0.0f;
                p.diffuse_prefix[c] = (1.0f - l.metallic) * b[c] * (1.0f - eo[c]);
                p.diffuse_denominator[c] = TAU_PI * d;
            }
            const Shares share = shares_from(l, p.ao, p.total);
            p.share_specular = share.specular;
            p.share_scatter = share.scatter;
            p.share_diffuse = share.diffuse;
            p.specular_g1 = share.specular * smith_g1(p.co, l.a2);
            p.four_co = 4.0f * p.co;
            return p;
        }

        // f split into its reflected and diffuse parts, and the density of the mixture that draws wi (LawResponse).
        struct LawResponse {
            float3 f, reflected, diffuse;
            float pdf;
        };

        TAU_DEV LawResponse rough_response(const TauStatic& s, const RoughPrepared& p, const F3Frame& side, float3 wo,
                                           float3 wi) {
            LawResponse r{};
            const float ci = dot(side.m, wi);
            if (!p.above || !(ci > 0.0f)) {
                return r;
            }
            const RoughLayers& l = p.l;
            const float co = p.co;
            const float3 h = normalize(wo + wi);
            const float oh = dot(wo, h);
            const float D = ggx_d(side.m, h, l.a2), V = smith_v(co, ci, l.a2);
            const float3 fresnel =
                l.metallic * schlick(l.base, oh) + (1.0f - l.metallic) * schlick(l.f0_dielectric, oh);
            const LayerAlbedo ai = layer_albedo(s, ci, l.roughness);
            const float k = p.has_k ? p.one_minus_ao * (1.0f - ai.a1) / p.pi_denominator : 0.0f;
            const float3 ms = k * p.ms_colour;
            const float3 ei = layer_e(l, ai);
            const float e[3] = {ei.x, ei.y, ei.z};
            float d[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                d[c] = p.has_diffuse[c] ? p.diffuse_prefix[c] * (1.0f - e[c]) / p.diffuse_denominator[c] : 0.0f;
            }
            r.reflected = (D * V) * fresnel + ms;
            r.diffuse = make3(d[0], d[1], d[2]);
            r.f = r.reflected + r.diffuse;
            r.pdf = p.specular_g1 * D / p.four_co + p.share_scatter * scatter_density(p.total, ai.a1, ci) +
                    p.share_diffuse * ci / TAU_PI;
            return r;
        }

        struct LawSample {
            float3 direction, weight;
            float pdf;
            float3 reflected; // the response's reflected part toward the direction (rough_sample: the one that made the
                              // density), 0 where the density is 0
        };

        // Draws wi by the mixture of 13.1: u_lobe chooses the technique, u the direction.
        TAU_DEV LawSample rough_sample(const TauStatic& s, const RoughPrepared& p, const F3Frame& side, float3 wo,
                                       float u_lobe, float2 u) {
            LawSample out{};
            if (!p.above) {
                return out;
            }
            float3 wi;
            if (u_lobe < p.share_specular) {
                const float3 h = to_world(side, visible_normal(p.alpha, p.wo_local, u));
                wi = (2.0f * dot(wo, h)) * h - wo;
            } else {
                const bool scatter = u_lobe < p.share_specular + p.share_scatter;
                const float z = scatter ? scatter_cosine(s, p.l.roughness, u.x) : sqrtf(fmaxf(0.0f, 1.0f - u.x));
                const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z)), phi = 2.0f * TAU_PI * u.y;
                float cphi, sphi;
                bolt::trig::sin_cos(phi, &sphi, &cphi);
                wi = to_world(side, make3(r * cphi, r * sphi, z));
            }
            out.direction = wi;
            const LawResponse resp = rough_response(s, p, side, wo, wi);
            out.pdf = resp.pdf;
            if (resp.pdf > 0.0f) {
                out.weight = (dot(side.m, wi) / resp.pdf) * resp.f;
                out.reflected = resp.reflected;
            }
            return out;
        }

        struct RoughBudgets {
            float3 reflected, diffuse;
        };
        // material/gltf.cpp rough_budgets (read's response.cuh rough_budgets, the non-Lambert branch)
        TAU_DEV RoughBudgets rough_budgets(const TauStatic& s, float metallic, float roughness, float3 base,
                                           float cos_o) {
            const RoughLayers l = layers_of(s, metallic, roughness, base);
            const TermAlbedos t = term_albedos(l, layer_albedo(s, cos_o, l.roughness));
            return RoughBudgets{t.specular + t.scatter, t.diffuse};
        }

    } // namespace rough

} // namespace bolt::tau
