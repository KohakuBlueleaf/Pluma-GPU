#include "../scene/load_tables.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/xport/views.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/ggx.hpp"

namespace bolt {

    namespace {

        using namespace ggx;

        // The tables' nodes: cos = (i / 47)^2 and roughness = (j / 47)^2, a midpoint
        // grid of 96 x 96 visible normals at each (13.1).
        constexpr int NODES = 48, QUADRATURE = 96;
        constexpr int ALBEDO_COSINES = 16;
        // The dielectric layer's F0 (glTF's default index 1.5) and F90.
        constexpr Real F0_DIELECTRIC = 0.04;

        Real mean(Colour c) {
            return (c.x + c.y + c.z) / 3.0;
        }

        Colour schlick(Colour f0, Real c) {
            const Real x = std::max<Real>(0.0, 1.0 - c);
            const Real x5 = x * x * x * x * x;
            return f0 + x5 * (Colour{1.0, 1.0, 1.0} - f0);
        }

        // The tables (13.1): A1 and A5 at every node, their means over cos by
        // roughness node.
        struct Tables {
            std::array<Real, NODES * NODES> a1, a5;
            std::array<Real, NODES> mean1, mean5;
            // The multiple-scattering density's cumulative at each node (13.1, "Drawing a
            // direction"): the integral of (1 - A1) 4 s^3 ds from 0 to the node's s = i / 47
            // (mu = s^2), A1 linear in s as it is read; `total` its last node.
            std::array<Real, NODES * NODES> cumulative;
            std::array<Real, NODES> total;
        };

        // The cosine-weighted mean 2 integral of A mu dmu of the piecewise linear A
        // through the nodes of one roughness (row j of `a`), exact.
        Real mean_over_cos(const std::array<Real, NODES * NODES>& a, int j) {
            Real sum = 0.0;
            for (int i = 0; i + 1 < NODES; ++i) {
                const Real x0 = static_cast<Real>(i) / (NODES - 1), x1 = static_cast<Real>(i + 1) / (NODES - 1);
                const Real m0 = x0 * x0, m1 = x1 * x1;
                const Real a0 = a[static_cast<std::size_t>(j * NODES + i)],
                           a1 = a[static_cast<std::size_t>(j * NODES + i + 1)];
                const Real slope = (a1 - a0) / (m1 - m0);
                sum += a0 * (m1 * m1 - m0 * m0) / 2.0 +
                       slope * ((m1 * m1 * m1 - m0 * m0 * m0) / 3.0 - m0 * (m1 * m1 - m0 * m0) / 2.0);
            }
            return 2.0 * sum;
        }

        Tables build_tables() {
            Tables t;
#pragma omp parallel for schedule(dynamic, 1)
            for (int n = 0; n < NODES * NODES; ++n) {
                const int j = n / NODES, i = n % NODES;
                const Real x = static_cast<Real>(i) / (NODES - 1), y = static_cast<Real>(j) / (NODES - 1);
                const Real co = x * x, rough = y * y;
                const Real alpha = alpha_of(rough), a2 = alpha * alpha;
                const Vec3 wo{std::sqrt(std::max<Real>(0.0, 1.0 - co * co)), 0.0, co};
                const Real g1o = smith_g1(co, a2);
                Real s1 = 0.0, s5 = 0.0;
                for (int p = 0; p < QUADRATURE; ++p) {
                    for (int q = 0; q < QUADRATURE; ++q) {
                        const Vec3 h =
                            visible_normal(alpha, wo, {Real((p + 0.5) / QUADRATURE), Real((q + 0.5) / QUADRATURE)});
                        const Real oh = dot(wo, h);
                        const Vec3 wi = (2.0 * oh) * h - wo;
                        if (!(wi.z > 0.0)) {
                            continue;
                        }
                        // G2 / G1 = 1 / (1 + Lambda_i G1(wo)).
                        const Real ratio = 1.0 / (1.0 + smith_lambda(wi.z, a2) * g1o);
                        const Real x1 = std::max<Real>(0.0, 1.0 - oh);
                        s1 += ratio;
                        s5 += ratio * x1 * x1 * x1 * x1 * x1;
                    }
                }
                t.a1[static_cast<std::size_t>(n)] = s1 / (QUADRATURE * QUADRATURE);
                t.a5[static_cast<std::size_t>(n)] = s5 / (QUADRATURE * QUADRATURE);
            }
            for (int j = 0; j < NODES; ++j) {
                t.mean1[static_cast<std::size_t>(j)] = mean_over_cos(t.a1, j);
                t.mean5[static_cast<std::size_t>(j)] = mean_over_cos(t.a5, j);
                Real sum = 0.0;
                t.cumulative[static_cast<std::size_t>(j * NODES)] = 0.0;
                for (int i = 0; i + 1 < NODES; ++i) {
                    const Real s0 = static_cast<Real>(i) / (NODES - 1), s1 = static_cast<Real>(i + 1) / (NODES - 1);
                    const Real g0 = 1.0 - t.a1[static_cast<std::size_t>(j * NODES + i)],
                               g1 = 1.0 - t.a1[static_cast<std::size_t>(j * NODES + i + 1)];
                    const Real q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
                    const Real s04 = s0 * s0 * s0 * s0, s14 = s1 * s1 * s1 * s1;
                    sum += p * (s14 - s04) + 0.8 * q * (s14 * s1 - s04 * s0);
                    t.cumulative[static_cast<std::size_t>(j * NODES + i + 1)] = sum;
                }
                t.total[static_cast<std::size_t>(j)] = sum;
            }
            return t;
        }

        const Tables& tables() {
            static const Tables t = load::material_table(build_tables);
            return t;
        }

        // The coordinate of a value in [0, 1] on the nodes' axis (value = (node / 47)^2).
        Real axis(Real value) {
            return (NODES - 1) * std::sqrt(std::min<Real>(1.0, std::max<Real>(0.0, value)));
        }

        Real bilinear(const std::array<Real, NODES * NODES>& t, Real x, Real y) {
            const int i = std::min(NODES - 2, static_cast<int>(x));
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fx = x - i, fy = y - j;
            auto at = [&](int a, int b) { return t[static_cast<std::size_t>(b * NODES + a)]; };
            return (1.0 - fy) * ((1.0 - fx) * at(i, j) + fx * at(i + 1, j)) +
                   fy * ((1.0 - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
        }

        Real linear(const std::array<Real, NODES>& t, Real y) {
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            return (1.0 - fy) * t[static_cast<std::size_t>(j)] + fy * t[static_cast<std::size_t>(j + 1)];
        }

        // The material's constants of the law (13.1).
        using Layers = RoughLayers;

        Colour multiple_scattering_weight(Colour f, Real e1_avg) {
            auto one = [&](Real v) -> Real { return v * v * e1_avg / (1.0 - v * (1.0 - e1_avg)); };
            return {one(f.x), one(f.y), one(f.z)};
        }

        Layers layers_of(const Material& m) {
            Layers l;
            l.metallic = m.metallic;
            l.base = m.rho;
            const Real d = F0_DIELECTRIC;
            l.f0_dielectric = {d, d, d};
            l.roughness = m.roughness;
            const Real alpha = alpha_of(m.roughness);
            l.a2 = alpha * alpha;
            l.mean = layer_mean(m.roughness);
            const Colour one{1.0, 1.0, 1.0};
            l.fms_metal = multiple_scattering_weight(m.rho + (1.0 / 21.0) * (one - m.rho), l.mean.a1);
            l.fms_dielectric =
                multiple_scattering_weight(l.f0_dielectric + (1.0 / 21.0) * (one - l.f0_dielectric), l.mean.a1);
            return l;
        }

        // The dielectric layer's albedo E at the cosine, multiple scattering included,
        // from the tables' values there (13.1).
        Colour layer_e(const Layers& l, LayerAlbedo a) {
            return (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5} + (1.0 - a.a1) * l.fms_dielectric;
        }

        // The albedo of each of the law's three terms at cos_o, as a colour: the single-
        // scattering reflections, their multiple scattering and the diffuse base.
        struct TermAlbedos {
            Colour specular, scatter, diffuse;
        };

        TermAlbedos term_albedos(const Layers& l, LayerAlbedo a) {
            const Colour e = layer_e(l, a);
            const Colour metal_ss = (a.a1 - a.a5) * l.base + Colour{a.a5, a.a5, a.a5};
            const Colour dielectric_ss = (a.a1 - a.a5) * l.f0_dielectric + Colour{a.a5, a.a5, a.a5};
            const Colour one{1.0, 1.0, 1.0};
            TermAlbedos t;
            t.specular = l.metallic * metal_ss + (1.0 - l.metallic) * dielectric_ss;
            t.scatter = (1.0 - a.a1) * (l.metallic * l.fms_metal + (1.0 - l.metallic) * l.fms_dielectric);
            t.diffuse = (1.0 - l.metallic) * (l.base * (one - e));
            return t;
        }

        // The scatter density's normaliser at the roughness: the integral of its shape
        // (1 - A1) mu_i / pi over the hemisphere, the table's own (the mean of 13.1 reads
        // the same interpolation as linear in mu, a little differently: the response keeps
        // that, the draw its own).
        Real scatter_total(Real roughness) {
            return linear(tables().total, axis(roughness));
        }

        // The sampler's shares of its three techniques at cos_o (the terms' albedos over
        // their sum, the mean over the channels), as drawn: specular normals visible from
        // wo, the scatter density, the cosine. All 0 but the first when nothing is carried.
        struct Shares {
            Real specular = 1.0, scatter = 0.0, diffuse = 0.0;
        };

        // The shares from the viewer's albedos a = layer_albedo(co, roughness) and the scatter density's normaliser
        // at the roughness (the two things shares_of reads of the viewer and the material).
        Shares shares_from(const Layers& l, LayerAlbedo a, Real total) {
            const TermAlbedos t = term_albedos(l, a);
            const bool scatters = l.mean.a1 < 1.0 && total > 0.0;
            const Real s = mean(t.specular), m = scatters ? mean(t.scatter) : Real(0.0), d = mean(t.diffuse);
            Shares out;
            if (s + m + d > 0.0) {
                out.specular = s / (s + m + d);
                out.scatter = m / (s + m + d);
                out.diffuse = d / (s + m + d);
            }
            return out;
        }

        Shares shares_of(const Layers& l, Real co) {
            return shares_from(l, layer_albedo(co, l.roughness), scatter_total(l.roughness));
        }

        // The density of the scatter technique at the cosine mu_i: (1 - A1(mu_i)) mu_i /
        // (pi N), N the normaliser above (`total`) and A1 the layer's albedo at mu_i (`a1`).
        Real scatter_density(Real total, Real a1, Real ci) {
            if (!(total > 0.0)) {
                return 0.0;
            }
            return std::max<Real>(0.0, 1.0 - a1) * ci / (PI * total);
        }

        // The cosine mu_i of the scatter technique drawn by inversion: the density in
        // mu is 2 (1 - A1) mu / N; in s = sqrt(mu) its cumulative is, over each interval
        // between the nodes (A1 linear in s there), a quintic: the interval is found by
        // bisection over the node cumulatives (blended in roughness as A1 is), the
        // position inside it by Newton steps held in the interval's bracket.
        Real scatter_cosine(Real roughness, Real u) {
            const Tables& t = tables();
            const Real y = axis(roughness);
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            auto blend = [&](const std::array<Real, NODES * NODES>& a, int i) {
                return (1.0 - fy) * a[static_cast<std::size_t>(j * NODES + i)] +
                       fy * a[static_cast<std::size_t>((j + 1) * NODES + i)];
            };
            const Real target = u * blend(t.cumulative, NODES - 1);
            int lo = 0, hi = NODES - 1;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (blend(t.cumulative, mid) <= target ? lo : hi) = mid;
            }
            const Real s0 = static_cast<Real>(lo) / (NODES - 1), s1 = static_cast<Real>(lo + 1) / (NODES - 1);
            const Real g0 = 1.0 - blend(t.a1, lo), g1 = 1.0 - blend(t.a1, lo + 1);
            const Real q = (g1 - g0) / (s1 - s0), p = g0 - q * s0;
            const Real rest = target - blend(t.cumulative, lo);
            const Real s04 = s0 * s0 * s0 * s0, s05 = s04 * s0;
            auto cumulative = [&](Real s) {
                const Real s2 = s * s, s4 = s2 * s2;
                return p * (s4 - s04) + 0.8 * q * (s4 * s - s05) - rest;
            };
            Real a = s0, b = s1, s = 0.5 * (s0 + s1);
            for (int it = 0; it < 64; ++it) {
                const Real f = cumulative(s);
                (f > 0.0 ? b : a) = s;
                const Real df = 4.0 * std::max<Real>(0.0, p + q * s) * s * s * s;
                Real next = df > 0.0 ? s - f / df : 0.5 * (a + b);
                if (!(next > a && next < b)) {
                    next = 0.5 * (a + b);
                }
                if (next == s || next == a || next == b) {
                    s = next;
                    break;
                }
                s = next;
            }
            return s * s;
        }


        // ---- The coat's budgets (13.6) --------------------------------------------------------------
        //
        // The coat takes from the base 1 - k max(E_c(mu_o), E_c(mu_i)) of what it would carry: the law's
        // integral of a base term t(wi) cos over wi is then (the term's albedo) - k (the integral of t cos
        // max(E_c(mu_o), E_c(mu_i))). E_c and the weights of the terms' densities are linear in s = sqrt(mu)
        // between the tables' nodes (the lookup is), so the second integral is exact for the terms that
        // depend on mu_i alone (multiple scattering, diffuse base, Lambert) and tabulated for the reflections.

        // The integral over s in [0, 1] of max(c, e(s)) w(s) 4 s^3 ds (the measure 2 mu dmu), e and w
        // linear in s between the nodes: each interval cut where e crosses c, a three-point Gauss rule on
        // each piece (the integrand is a polynomial of degree 5 there). `w` null: w = 1.
        Real max_moment(const std::array<Real, NODES>& e, const std::array<Real, NODES>* w, Real c) {
            static const Real gx[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
            static const Real gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
            Real sum = 0.0;
            for (int i = 0; i + 1 < NODES; ++i) {
                const Real s0 = static_cast<Real>(i) / (NODES - 1), s1 = static_cast<Real>(i + 1) / (NODES - 1);
                const Real e0 = e[static_cast<std::size_t>(i)], e1 = e[static_cast<std::size_t>(i + 1)];
                const Real w0 = w != nullptr ? (*w)[static_cast<std::size_t>(i)] : Real(1.0),
                           w1 = w != nullptr ? (*w)[static_cast<std::size_t>(i + 1)] : Real(1.0);
                Real cuts[3] = {s0, s1, s1};
                int pieces = 1;
                if ((e0 - c) * (e1 - c) < 0.0) {
                    cuts[1] = s0 + (s1 - s0) * (c - e0) / (e1 - e0);
                    cuts[2] = s1;
                    pieces = 2;
                }
                for (int q = 0; q < pieces; ++q) {
                    const Real a = cuts[q], b = cuts[q + 1];
                    const Real mid = 0.5 * (a + b), half = 0.5 * (b - a);
                    for (int g = 0; g < 3; ++g) {
                        const Real s = mid + half * gx[g];
                        const Real f = (s - s0) / (s1 - s0);
                        const Real ev = (1.0 - f) * e0 + f * e1, wv = (1.0 - f) * w0 + f * w1;
                        sum += half * gw[g] * std::max(c, ev) * wv * 4.0 * s * s * s;
                    }
                }
            }
            return sum;
        }

        // The integral of w(s) 4 s^3 ds, w linear between the nodes.
        Real weight_moment(const std::array<Real, NODES>& w) {
            std::array<Real, NODES> one;
            one.fill(1.0);
            return max_moment(one, &w, -1.0);
        }

        // The albedo tables' rows at the nodes of mu blended to the roughness, as the law's lookup does.
        void albedo_rows(Real roughness, std::array<Real, NODES>* a1, std::array<Real, NODES>* a5) {
            const Tables& t = tables();
            const Real y = axis(roughness);
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            for (int i = 0; i < NODES; ++i) {
                (*a1)[static_cast<std::size_t>(i)] = (1.0 - fy) * t.a1[static_cast<std::size_t>(j * NODES + i)] +
                                                     fy * t.a1[static_cast<std::size_t>((j + 1) * NODES + i)];
                (*a5)[static_cast<std::size_t>(i)] = (1.0 - fy) * t.a5[static_cast<std::size_t>(j * NODES + i)] +
                                                     fy * t.a5[static_cast<std::size_t>((j + 1) * NODES + i)];
            }
        }

        // The tables M1 and M5 of the reflections under the coat, index (jc * NODES + jr) * NODES + i for
        // the coat's roughness node jc, the base's jr and the cosine node i: the mean over the visible
        // normals of the draw's weight G2 / G1 (times (1 - o.h)^5 for M5) times max(E_c(mu_o), E_c(mu_i))
        // (the nodes' own A1 and A5 without the max).
        // `scatter` and `diffuse` (same index): the mean of max(E_c(mu_o), E_c(mu_i)) over the density of the
        // multiple scattering (1 - A1(mu_i)) mu_i and of the diffuse base (1 - E(mu_i)) mu_i, exact over the
        // interpolation of the albedos; `lambert` (index jc * NODES + i): the same mean over the cosine density.
        struct CoatTables {
            std::vector<Real> m1, m5, scatter, diffuse, lambert;
        };

        CoatTables build_coat_tables() {
            CoatTables t;
            const std::size_t total = static_cast<std::size_t>(NODES) * NODES * NODES;
            t.m1.assign(total, 0.0);
            t.m5.assign(total, 0.0);
            t.scatter.assign(total, 0.0);
            t.diffuse.assign(total, 0.0);
            t.lambert.assign(static_cast<std::size_t>(NODES) * NODES, 0.0);
            std::vector<Real> ec(static_cast<std::size_t>(NODES) * NODES);
            for (int j = 0; j < NODES; ++j) {
                const Real y = static_cast<Real>(j) / (NODES - 1);
                for (int i = 0; i < NODES; ++i) {
                    const Real x = static_cast<Real>(i) / (NODES - 1);
                    ec[static_cast<std::size_t>(j * NODES + i)] = coat_lobe_albedo(y * y, x * x);
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int n = 0; n < NODES * NODES; ++n) {
                const int jr = n / NODES, i = n % NODES;
                const Real x = static_cast<Real>(i) / (NODES - 1), y = static_cast<Real>(jr) / (NODES - 1);
                const Real co = x * x, rough = y * y;
                const Real alpha = alpha_of(rough), a2 = alpha * alpha;
                const Vec3 wo{std::sqrt(std::max<Real>(0.0, 1.0 - co * co)), 0.0, co};
                const Real g1o = smith_g1(co, a2);
                std::array<Real, NODES> s1{}, s5{};
                for (int p = 0; p < QUADRATURE; ++p) {
                    for (int q = 0; q < QUADRATURE; ++q) {
                        const Vec3 h =
                            visible_normal(alpha, wo, {Real((p + 0.5) / QUADRATURE), Real((q + 0.5) / QUADRATURE)});
                        const Real oh = dot(wo, h);
                        const Vec3 wi = (2.0 * oh) * h - wo;
                        if (!(wi.z > 0.0)) {
                            continue;
                        }
                        const Real ratio = 1.0 / (1.0 + smith_lambda(wi.z, a2) * g1o);
                        const Real x1 = std::max<Real>(0.0, 1.0 - oh);
                        const Real r5 = ratio * x1 * x1 * x1 * x1 * x1;
                        const Real sx = (NODES - 1) * std::sqrt(std::min<Real>(1.0, wi.z));
                        const int k = std::min(NODES - 2, static_cast<int>(sx));
                        const Real f = sx - k;
                        for (int jc = 0; jc < NODES; ++jc) {
                            const Real* row = &ec[static_cast<std::size_t>(jc * NODES)];
                            const Real e = (1.0 - f) * row[k] + f * row[k + 1];
                            const Real mx = std::max(row[i], e);
                            s1[static_cast<std::size_t>(jc)] += ratio * mx;
                            s5[static_cast<std::size_t>(jc)] += r5 * mx;
                        }
                    }
                }
                for (int jc = 0; jc < NODES; ++jc) {
                    const std::size_t at = static_cast<std::size_t>((jc * NODES + jr) * NODES + i);
                    t.m1[at] = s1[static_cast<std::size_t>(jc)] / (QUADRATURE * QUADRATURE);
                    t.m5[at] = s5[static_cast<std::size_t>(jc)] / (QUADRATURE * QUADRATURE);
                }
            }
            // The terms that depend on mu_i alone: the means of the max over their densities, by the exact
            // integration over the interpolation.
            std::vector<std::array<Real, NODES>> rows(NODES);
            for (int j = 0; j < NODES; ++j) {
                for (int i = 0; i < NODES; ++i) {
                    rows[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] =
                        ec[static_cast<std::size_t>(j * NODES + i)];
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int jr = 0; jr < NODES; ++jr) {
                const Real y = static_cast<Real>(jr) / (NODES - 1);
                Material node;
                node.roughness = y * y;
                const Layers l = layers_of(node);
                std::array<Real, NODES> a1row, a5row, w_scatter, w_diffuse;
                albedo_rows(y * y, &a1row, &a5row);
                for (int i = 0; i < NODES; ++i) {
                    const std::size_t at = static_cast<std::size_t>(i);
                    w_scatter[at] = 1.0 - a1row[at];
                    w_diffuse[at] = 1.0 - (((a1row[at] - a5row[at]) * l.f0_dielectric.x + a5row[at]) +
                                           (1.0 - a1row[at]) * l.fms_dielectric.x);
                }
                const Real whole_scatter = weight_moment(w_scatter), whole_diffuse = weight_moment(w_diffuse);
                for (int jc = 0; jc < NODES; ++jc) {
                    for (int i = 0; i < NODES; ++i) {
                        const Real eo = ec[static_cast<std::size_t>(jc * NODES + i)];
                        const std::size_t at = static_cast<std::size_t>((jc * NODES + jr) * NODES + i);
                        t.scatter[at] =
                            whole_scatter > 0.0
                                ? max_moment(rows[static_cast<std::size_t>(jc)], &w_scatter, eo) / whole_scatter
                                : eo;
                        t.diffuse[at] =
                            whole_diffuse > 0.0
                                ? max_moment(rows[static_cast<std::size_t>(jc)], &w_diffuse, eo) / whole_diffuse
                                : eo;
                    }
                }
            }
            for (int jc = 0; jc < NODES; ++jc) {
                for (int i = 0; i < NODES; ++i) {
                    t.lambert[static_cast<std::size_t>(jc * NODES + i)] = max_moment(
                        rows[static_cast<std::size_t>(jc)], nullptr, ec[static_cast<std::size_t>(jc * NODES + i)]);
                }
            }
            return t;
        }

        const CoatTables& coat_tables() {
            static const CoatTables t = load::material_table(build_coat_tables);
            return t;
        }

        Real trilinear(const std::vector<Real>& t, Real x, Real y, Real z) {
            const int i = std::min(NODES - 2, static_cast<int>(x));
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const int k = std::min(NODES - 2, static_cast<int>(z));
            const Real fx = x - i, fy = y - j, fz = z - k;
            auto at = [&](int a, int b, int c) { return t[static_cast<std::size_t>((c * NODES + b) * NODES + a)]; };
            Real v = 0.0;
            for (int c = 0; c < 2; ++c) {
                const Real wc = c == 0 ? 1.0 - fz : fz;
                for (int b = 0; b < 2; ++b) {
                    const Real wb = b == 0 ? 1.0 - fy : fy;
                    v += wc * wb * ((1.0 - fx) * at(i, j + b, k + c) + fx * at(i + 1, j + b, k + c));
                }
            }
            return v;
        }

    }  // namespace

    LayerAlbedo layer_albedo(Real cos_o, Real roughness) {
        const Tables& t = tables();
        const Real x = axis(cos_o), y = axis(roughness);
        return {bilinear(t.a1, x, y), bilinear(t.a5, x, y)};
    }

    RoughTableData rough_table_data() {
        const Tables& t = tables();
        return {NODES, t.a1.data(), t.a5.data(), t.mean1.data(), t.mean5.data(), t.cumulative.data(), t.total.data()};
    }

    LayerAlbedo layer_mean(Real roughness) {
        const Tables& t = tables();
        const Real y = axis(roughness);
        return {linear(t.mean1, y), linear(t.mean5, y)};
    }

    RoughPrepared rough_prepare(const Material& m, Real cos_o) {
        RoughPrepared p;
        p.co = cos_o;
        if (!(cos_o > 0.0)) {
            return p;
        }
        p.above = true;
        p.l = layers_of(m);
        const Layers& l = p.l;
        p.alpha = alpha_of(m.roughness);
        p.total = scatter_total(l.roughness);
        p.ao = layer_albedo(cos_o, l.roughness);
        p.eo = layer_e(l, p.ao);
        p.e_mean = layer_e(l, l.mean);
        p.one_minus_ao = 1.0 - p.ao.a1;
        const Real denominator = 1.0 - l.mean.a1;
        p.has_k = denominator > 0.0;
        p.pi_denominator = PI * denominator;
        p.ms_colour = l.metallic * l.fms_metal + (1.0 - l.metallic) * l.fms_dielectric;
        const Real base[3] = {l.base.x, l.base.y, l.base.z}, eo[3] = {p.eo.x, p.eo.y, p.eo.z},
                   em[3] = {p.e_mean.x, p.e_mean.y, p.e_mean.z};
        for (int c = 0; c < 3; ++c) {
            const Real d = 1.0 - em[c];
            p.has_diffuse[c] = d > 0.0;
            p.diffuse_prefix[c] = (1.0 - l.metallic) * base[c] * (1.0 - eo[c]);
            p.diffuse_denominator[c] = PI * d;
        }
        const Shares share = shares_from(l, p.ao, p.total);
        p.share_specular = share.specular;
        p.share_scatter = share.scatter;
        p.share_diffuse = share.diffuse;
        p.specular_g1 = share.specular * smith_g1(cos_o, l.a2);
        p.four_co = 4.0 * cos_o;
        return p;
    }

    RoughPrepared rough_prepare(const Material& m, const Frame& side, Vec3 wo) {
        RoughPrepared p = rough_prepare(m, dot(side.m, wo));
        if (p.above) {
            p.wo_local = to_local(side, wo);
        }
        return p;
    }

    Colour rough_diffuse(const RoughPrepared& p, LayerAlbedo incoming) {
        const Colour ei = layer_e(p.l, incoming);
        auto base_of = [&](int c, Real i) -> Real {
            return p.has_diffuse[c] ? p.diffuse_prefix[c] * (1.0 - i) / p.diffuse_denominator[c] : Real(0.0);
        };
        return {base_of(0, ei.x), base_of(1, ei.y), base_of(2, ei.z)};
    }

    RoughBudgets rough_budgets(const RoughPrepared& p) {
        if (!p.above) {
            return {};
        }
        const TermAlbedos t = term_albedos(p.l, p.ao);
        return {t.specular + t.scatter, t.diffuse};
    }

    template <bool reflected_only>
    static LawResponse response_terms(const RoughPrepared& p, const Frame& side, Vec3 wo, Vec3 wi) {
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
        const Colour fresnel = l.metallic * schlick(l.base, oh) + (1.0 - l.metallic) * schlick(l.f0_dielectric, oh);
        // Reflected weight and mixture PDF use only A1. A5 belongs to the diffuse term.
        const LayerAlbedo ai = reflected_only ? LayerAlbedo{bilinear(tables().a1, axis(ci), axis(l.roughness)), 0}
                                              : layer_albedo(ci, l.roughness);
        const Real k = p.has_k ? p.one_minus_ao * (1.0 - ai.a1) / p.pi_denominator : 0.0;
        const Colour ms = k * p.ms_colour;
        r.reflected = (D * V) * fresnel + ms;
        if constexpr (!reflected_only) {
            r.diffuse = rough_diffuse(p, ai);
            r.f = r.reflected + r.diffuse;
        }
        // (The scatter technique's albedo at ci is the one just read for the diffuse base.)
        r.pdf = p.specular_g1 * D / p.four_co + p.share_scatter * scatter_density(p.total, ai.a1, ci) +
                p.share_diffuse * ci / PI;
        return r;
    }

    LawResponse rough_response(const RoughPrepared& p, const Frame& side, Vec3 wo, Vec3 wi) {
        return response_terms<false>(p, side, wo, wi);
    }

    LawResponse rough_response(const Material& m, const Frame& side, Vec3 wo, Vec3 wi) {
        const Real co = dot(side.m, wo), ci = dot(side.m, wi);
        if (!(co > 0.0) || !(ci > 0.0)) {
            return LawResponse{};
        }
        return rough_response(rough_prepare(m, co), side, wo, wi);
    }

    namespace {

        // The supremum over the cosine mu_i in (0, 1] of the scatter technique's density
        // (1 - A1(mu_i)) mu_i / (pi N): A1 is bilinear in (sqrt(mu_i), sqrt(roughness)) over the table's nodes, so at
        // the roughness it is linear in x = 47 sqrt(mu_i) between two nodes, and on one interval the numerator (p + q
        // x) (x / 47)^2 is a cubic whose largest value on the interval is at an end or at the root x = -2p / (3q) of
        // its derivative: the exact supremum, over the intervals.
        Real scatter_density_sup(Real roughness) {
            const Real total = scatter_total(roughness);
            if (!(total > 0.0)) {
                return 0.0;
            }
            const Tables& t = tables();
            const Real y = axis(roughness);
            const int j = std::min(NODES - 2, static_cast<int>(y));
            const Real fy = y - j;
            auto one_minus_a1 = [&](int i) {
                return 1.0 - ((1.0 - fy) * t.a1[static_cast<std::size_t>(j * NODES + i)] +
                              fy * t.a1[static_cast<std::size_t>((j + 1) * NODES + i)]);
            };
            const Real scale = 1.0 / static_cast<Real>(NODES - 1);
            Real best = 0.0;
            for (int i = 0; i + 1 < NODES; ++i) {
                const Real g0 = one_minus_a1(i), g1 = one_minus_a1(i + 1);
                const Real q = g1 - g0, p = g0 - q * static_cast<Real>(i);
                auto at = [&](Real x) { return (p + q * x) * (x * scale) * (x * scale); };
                best = std::max({best, at(static_cast<Real>(i)), at(static_cast<Real>(i + 1))});
                if (q != 0.0) {
                    const Real x = -2.0 * p / (3.0 * q);
                    if (x > static_cast<Real>(i) && x < static_cast<Real>(i + 1)) {
                        best = std::max(best, at(x));
                    }
                }
            }
            return best / (PI * total);
        }

    }  // namespace

    Real rough_density_bound(const RoughPrepared& p) {
        if (!p.above) {
            return 0.0;
        }
        const Layers& l = p.l;
        // The reflections: G1(mu_o) D(h) / (4 mu_o) with D at most its value at h = n, 1 / (pi alpha^2) (the direction
        // that reflects wo about n is above the side whenever mu_o > 0, so this is the supremum).
        Real bound = p.specular_g1 / (4.0 * PI * l.a2 * p.co);
        if (p.share_scatter > 0.0) {
            bound += p.share_scatter * scatter_density_sup(l.roughness);
        }
        // The cosine technique: mu_i / pi at most 1 / pi.
        return bound + p.share_diffuse / PI;
    }

    Real rough_density_bound(const Material& m, Real cos_o) {
        if (!(cos_o > 0.0)) {
            return 0.0;
        }
        return rough_density_bound(rough_prepare(m, cos_o));
    }

    template <bool reflected>
    static LawSample sample_term(const RoughPrepared& p, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u) {
        LawSample out;
        if (!p.above) {
            return out;
        }
        Vec3 wi;
        if (u_lobe < p.share_specular) {
            const Vec3 h = to_world(side, visible_normal(p.alpha, p.wo_local, u));
            wi = (2.0 * dot(wo, h)) * h - wo;
        } else {
            // The scatter technique's cosine by inversion, the cosine technique's by the
            // square; the azimuth uniform in both.
            const bool scatter = u_lobe < p.share_specular + p.share_scatter;
            const Real z = scatter ? scatter_cosine(p.l.roughness, u.x) : std::sqrt(std::max<Real>(0.0, 1.0 - u.x));
            const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z)), phi = 2.0 * PI * u.y;
            Real sine_phi, cosine_phi;
            sin_cos_of(phi, &sine_phi, &cosine_phi);
            wi = to_world(side, Vec3{r * cosine_phi, r * sine_phi, z});
        }
        out.direction = wi;
        const LawResponse resp = response_terms<reflected>(p, side, wo, wi);
        out.pdf = resp.pdf;
        if (resp.pdf > 0.0) {
            out.weight = (dot(side.m, wi) / resp.pdf) * (reflected ? resp.reflected : resp.f);
        }
        return out;
    }

    LawSample rough_sample(const RoughPrepared& p, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u) {
        return sample_term<false>(p, side, wo, u_lobe, u);
    }

    LawSample rough_reflected_sample(const RoughPrepared& p, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u) {
        return sample_term<true>(p, side, wo, u_lobe, u);
    }

    LawSample rough_sample(const Material& m, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u) {
        if (!(dot(side.m, wo) > 0.0)) {
            return LawSample{};
        }
        return rough_sample(rough_prepare(m, side, wo), side, wo, u_lobe, u);
    }

    Colour rough_albedo(const Material& m, Real cos_o) {
        const Layers l = layers_of(m);
        const TermAlbedos t = term_albedos(l, layer_albedo(cos_o, l.roughness));
        return t.specular + t.scatter + t.diffuse;
    }

    RoughBudgets rough_budgets(const Material& m, Real cos_o) {
        const Layers l = layers_of(m);
        const TermAlbedos t = term_albedos(l, layer_albedo(cos_o, l.roughness));
        return {t.specular + t.scatter, t.diffuse};
    }

    CoatTableData coat_table_data() {
        const CoatTables& t = coat_tables();
        return {NODES, t.m1.data(), t.m5.data(), t.scatter.data(), t.diffuse.data(), t.lambert.data()};
    }

    void make_coat_tables() {
        (void)coat_tables();
    }

    namespace xport {
        void Access::coat_data(CoatTablesV* out) {
            const CoatTables& t = coat_tables();
            out->nodes = NODES;
            out->m1 = t.m1;
            out->m5 = t.m5;
            out->scatter = t.scatter;
            out->diffuse = t.diffuse;
            out->lambert = t.lambert;
        }
    }  // namespace xport

    RoughBudgets rough_budgets_coated(const Material& m, Real cos_o, Real k, Real rc) {
        if (!(k > 0.0)) {
            return rough_budgets(m, cos_o);
        }
        const Layers l = layers_of(m);
        const LayerAlbedo a = layer_albedo(cos_o, l.roughness);
        const TermAlbedos t = term_albedos(l, a);
        const CoatTables& ct = coat_tables();
        const Real x = axis(cos_o), y = axis(l.roughness), z = axis(rc);
        // The reflections: the draws' mean of (weight) max(E_c(mu_o), E_c(mu_i)) from the tables.
        const Real a1 = a.a1 - k * trilinear(ct.m1, x, y, z), a5 = a.a5 - k * trilinear(ct.m5, x, y, z);
        const Colour metal_ss = (a1 - a5) * l.base + Colour{a5, a5, a5};
        const Colour dielectric_ss = (a1 - a5) * l.f0_dielectric + Colour{a5, a5, a5};
        const Colour specular = l.metallic * metal_ss + (1.0 - l.metallic) * dielectric_ss;
        // The multiple scattering and the diffuse base keep one minus k the mean of the max over their density.
        const Real scatter_kept = 1.0 - k * trilinear(ct.scatter, x, y, z);
        const Real diffuse_kept = 1.0 - k * trilinear(ct.diffuse, x, y, z);
        RoughBudgets out{specular + scatter_kept * t.scatter, diffuse_kept * t.diffuse};
        // The law passes at most all it receives: the coat's lobe k E_c and the base's two budgets add to at most 1 in
        // every channel. The tables' interpolation can put the sum above 1 (by 4e-5 at most, where the base albedo is
        // 1: a white metal under a full coat at a grazing arrival), so the base's budgets are capped by that bound
        // there: the one place a budget is the table's estimate capped, not the integral.
        const Real coat = k * coat_lobe_albedo(rc, cos_o);
        Real* r[3] = {&out.reflected.x, &out.reflected.y, &out.reflected.z};
        Real* d[3] = {&out.diffuse.x, &out.diffuse.y, &out.diffuse.z};
        for (int c = 0; c < 3; ++c) {
            const Real room = std::max<Real>(0.0, 1.0 - coat), sum = *r[c] + *d[c];
            if (sum > room && sum > 0.0) {
                *r[c] *= room / sum;
                *d[c] *= room / sum;
            }
        }
        return out;
    }

    Real lambert_coated_retained(Real cos_o, Real k, Real rc) {
        if (!(k > 0.0)) {
            return 1.0;
        }
        const CoatTables& ct = coat_tables();
        const Real x = axis(cos_o), z = axis(rc);
        const int i = std::min(NODES - 2, static_cast<int>(x));
        const int j = std::min(NODES - 2, static_cast<int>(z));
        const Real fx = x - i, fz = z - j;
        auto at = [&](int a, int b) { return ct.lambert[static_cast<std::size_t>(b * NODES + a)]; };
        const Real mean = (1.0 - fz) * ((1.0 - fx) * at(i, j) + fx * at(i + 1, j)) +
                          fz * ((1.0 - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
        return 1.0 - k * mean;
    }

    Real rough_weight_bound(const Material& m, Real cos_o) {
        const Layers l = layers_of(m);
        const TermAlbedos t = term_albedos(l, layer_albedo(cos_o, l.roughness));
        const Shares share = shares_of(l, cos_o);
        auto largest = [](Colour c) { return std::max({c.x, c.y, c.z}); };
        // Each technique alone draws its own term with a weight at most B_t; the
        // mixture's weight is then at most the largest B_t over the share of its technique.
        // The reflections: F <= 1 and G2 / G1 <= 1, B = 1.
        Real bound = share.specular > 0.0 ? 1.0 / share.specular : Real(0.0);
        if (share.scatter > 0.0) {
            // f cos / p of the scatter technique is the term's albedo at mu_o times N / (1
            // - A1_avg) (the response reads the mean as linear in mu, the density its table).
            const Real ratio = scatter_total(l.roughness) / (1.0 - l.mean.a1);
            bound = std::max(bound, ratio * largest(t.scatter) / share.scatter);
        }
        if (share.diffuse > 0.0) {
            // f cos / p of the cosine technique is c (1 - E_o)(1 - E_i) / (1 - E_avg), at
            // most the term's albedo over (1 - E_avg) in a channel; a channel with E_avg >= 1
            // has no diffuse term.
            const Colour e_mean = layer_e(l, l.mean);
            Real b = 0.0;
            const Real d[3] = {t.diffuse.x, t.diffuse.y, t.diffuse.z}, e[3] = {e_mean.x, e_mean.y, e_mean.z};
            for (int ch = 0; ch < 3; ++ch) {
                if (e[ch] < 1.0) {
                    b = std::max<Real>(b, d[ch] / (1.0 - e[ch]));
                }
            }
            bound = std::max(bound, b / share.diffuse);
        }
        return bound;
    }

    Real albedo_bound(const Material& m) {
        if (!m.gltf) {
            return std::max({m.rho.x, m.rho.y, m.rho.z});
        }
        if (m.transmission > 0.0) {
            // A refraction carries the base colour's square root (13.2).
            return std::sqrt(std::max({m.rho.x, m.rho.y, m.rho.z}));
        }
        Real a = 0.0;
        for (int k = 0; k < ALBEDO_COSINES; ++k) {
            const Colour e = rough_albedo(m, (k + 0.5) / ALBEDO_COSINES);
            a = std::max({a, e.x, e.y, e.z});
        }
        return a;
    }

}  // namespace bolt
