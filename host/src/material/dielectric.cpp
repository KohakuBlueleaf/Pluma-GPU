#include "bolt/core/trig_real.hpp"
#include "bolt/material/dielectric.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

#include "bolt/material/ggx.hpp"

namespace bolt {

    Real fresnel_dielectric(Real cos_i, Real n_i, Real n_t) {
        const Real sin_t2 = (1.0 - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
        if (sin_t2 > 1.0) {
            return 1.0;
        }
        const Real cos_t = std::sqrt(1.0 - sin_t2);
        const Real rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
        const Real rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
        return 0.5 * (rs * rs + rp * rp);
    }

    DielectricInterface dielectric_interface(Vec3 d, Vec3 n, Real n_i, Real n_t) {
        DielectricInterface out;
        const Real cos_i = -dot(d, n);
        out.reflected = d + (2.0 * cos_i) * n;
        const Real eta = n_t / n_i;
        const Real sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta);
        if (sin_t2 > 1.0) {
            out.total = true;
            out.fresnel = 1.0;
            return out;
        }
        const Real cos_t = std::sqrt(1.0 - sin_t2);
        out.fresnel = fresnel_dielectric(cos_i, n_i, n_t);
        out.refracted = normalize((1.0 / eta) * d + (cos_i / eta - cos_t) * n);
        return out;
    }

    bool is_smooth_dielectric(const Material& m) {
        return m.gltf && m.transmission == 1.0 && m.roughness == 0.0 && m.metallic == 0.0;
    }

    bool is_rough_dielectric(const Material& m) {
        return m.gltf && m.transmission == 1.0 && m.metallic == 0.0 && m.roughness > 0.0;
    }

    LawResponse rough_dielectric_response(const Material& m, const Frame& side, bool inside, Vec3 wo, Vec3 wi,
                                          bool radiance) {
        using namespace ggx;
        LawResponse out;
        const Real co = dot(side.m, wo), signed_ci = dot(side.m, wi);
        if (!(co > 0.0) || signed_ci == 0.0) {
            return out;
        }
        const Real eta_o = inside ? m.ior : Real(1.0), eta_t = inside ? Real(1.0) : m.ior;
        const Real alpha = alpha_of(m.roughness), a2 = alpha * alpha;
        const Real ci = std::abs(signed_ci);
        if (signed_ci > 0.0) {
            // The reflection: the half vector of wo and wi.
            const Vec3 h = normalize(wo + wi);
            const Real oh = dot(wo, h);
            const Real F = fresnel_dielectric(oh, eta_o, eta_t);
            const Real D = ggx_d(side.m, h, a2);
            const Real fr = F * D * smith_v(co, ci, a2);
            out.f = {fr, fr, fr};
            out.pdf = F * smith_g1(co, a2) * D / (4.0 * co);
            return out;
        }
        // The transmission (Walter et al. 2007): the generalised half vector.
        const Vec3 v = eta_o * wo + eta_t * wi;
        const Real len2 = dot(v, v);
        if (!(len2 > 0.0)) {
            return out;
        }
        Vec3 h = (1.0 / std::sqrt(len2)) * v;
        if (dot(h, side.m) < 0.0) {
            h = -1.0 * h;
        }
        const Real oh = dot(wo, h), ih = dot(wi, h);
        if (!(oh > 0.0 && ih < 0.0)) {
            return out;
        }
        const Real F = fresnel_dielectric(oh, eta_o, eta_t);
        if (!(F < 1.0)) {
            return out;
        }
        const Real D = ggx_d(side.m, h, a2);
        const Real g2 = 4.0 * co * ci * smith_v(co, ci, a2);
        const Real k = radiance ? eta_o * eta_o : eta_t * eta_t;
        const Real ft = std::abs(ih) * oh / (co * ci) * (1.0 - F) * D * g2 * k / len2;
        out.f = {ft * std::sqrt(m.rho.x), ft * std::sqrt(m.rho.y), ft * std::sqrt(m.rho.z)};
        out.pdf = (1.0 - F) * smith_g1(co, a2) * oh * D / co * eta_t * eta_t * std::abs(ih) / len2;
        return out;
    }

    LawSample rough_dielectric_sample(const Material& m, const Frame& side, bool inside, Vec3 wo, Real u_branch, Vec2 u,
                                      bool radiance) {
        using namespace ggx;
        LawSample out;
        const Real co = dot(side.m, wo);
        if (!(co > 0.0)) {
            return out;
        }
        const Real eta_o = inside ? m.ior : Real(1.0), eta_t = inside ? Real(1.0) : m.ior;
        const Vec3 h = to_world(side, visible_normal(alpha_of(m.roughness), to_local(side, wo), u));
        const Real oh = dot(wo, h);
        const Real F = fresnel_dielectric(oh, eta_o, eta_t);
        // A reflection lobe's draw that lies below the surface, or a refraction lobe's
        // above it, is of the wrong side: it has no weight (the density of the law counts
        // the reflection above and the transmission below only).
        const bool reflect = u_branch < F;
        if (reflect) {
            out.direction = (2.0 * oh) * h - wo;
        } else {
            out.direction = dielectric_interface(-1.0 * wo, h, eta_o, eta_t).refracted;
        }
        if ((dot(side.m, out.direction) > 0.0) != reflect) {
            return out;
        }
        const LawResponse r = rough_dielectric_response(m, side, inside, wo, out.direction, radiance);
        out.pdf = r.pdf;
        if (r.pdf > 0.0) {
            const Real c = std::abs(dot(side.m, out.direction)) / r.pdf;
            out.weight = c * r.f;
        }
        return out;
    }

    namespace {

        constexpr int BUDGET_NODES = 48, BUDGET_QUADRATURE = 96;
        using BudgetTable = std::array<FrostedBudget, BUDGET_NODES>;

        // The table of one (roughness, index, side): at the nodes cos = (i / 47)^2, the mean over a 96 x 96
        // midpoint grid of the visible normals of the branch's weight (the law's own sampler, base colour 1,
        // flux form) times the branch's probability.
        BudgetTable build_budget_table(const Material& m, bool inside) {
            using namespace ggx;
            BudgetTable table;
            Material unit = m;
            unit.rho = {1.0, 1.0, 1.0};
            const Frame side{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
            const Real eta_o = inside ? m.ior : Real(1.0), eta_t = inside ? Real(1.0) : m.ior;
            const Real alpha = alpha_of(m.roughness);
            for (int i = 0; i < BUDGET_NODES; ++i) {
                const Real x = static_cast<Real>(i) / (BUDGET_NODES - 1), co = x * x;
                const Vec3 wo{std::sqrt(std::max<Real>(0.0, 1.0 - co * co)), 0.0, co};
                Real reflected = 0.0, transmitted = 0.0;
                for (int p = 0; p < BUDGET_QUADRATURE; ++p) {
                    for (int q = 0; q < BUDGET_QUADRATURE; ++q) {
                        const Vec2 u{Real((p + 0.5) / BUDGET_QUADRATURE), Real((q + 0.5) / BUDGET_QUADRATURE)};
                        const Vec3 h = visible_normal(alpha, wo, u);
                        const Real F = fresnel_dielectric(dot(wo, h), eta_o, eta_t);
                        reflected += F * rough_dielectric_sample(unit, side, inside, wo, 0.0, u, false).weight.x;
                        transmitted +=
                            (1.0 - F) * rough_dielectric_sample(unit, side, inside, wo, 1.0, u, false).weight.x;
                    }
                }
                table[static_cast<std::size_t>(i)] = {reflected / (BUDGET_QUADRATURE * BUDGET_QUADRATURE),
                                                      transmitted / (BUDGET_QUADRATURE * BUDGET_QUADRATURE)};
            }
            return table;
        }

    }  // namespace

    FrostedBudget rough_dielectric_budget(const Material& m, bool inside, Real cos_o) {
        using Key = std::tuple<Real, Real, bool>;
        static std::mutex lock;
        static std::map<Key, std::shared_ptr<const BudgetTable>> cache;
        static thread_local Key last_key{-1.0, -1.0, false};
        static thread_local std::shared_ptr<const BudgetTable> last;
        const Key key{m.roughness, m.ior, inside};
        if (!last || key != last_key) {
            std::shared_ptr<const BudgetTable> found;
            {
                std::lock_guard<std::mutex> guard(lock);
                const auto it = cache.find(key);
                if (it != cache.end()) {
                    found = it->second;
                }
            }
            if (!found) {
                const auto made = std::make_shared<const BudgetTable>(build_budget_table(m, inside));
                std::lock_guard<std::mutex> guard(lock);
                found = cache.emplace(key, made).first->second;
            }
            last = found;
            last_key = key;
        }
        const Real s = (BUDGET_NODES - 1) * std::sqrt(std::min<Real>(1.0, std::max<Real>(0.0, cos_o)));
        const int i = std::min(BUDGET_NODES - 2, static_cast<int>(s));
        const Real f = s - i;
        const FrostedBudget& a = (*last)[static_cast<std::size_t>(i)];
        const FrostedBudget& b = (*last)[static_cast<std::size_t>(i + 1)];
        return {static_cast<Real>((1.0 - f) * a.reflected + f * b.reflected),
                static_cast<Real>((1.0 - f) * a.transmitted + f * b.transmitted)};
    }

    Colour volume_factor(const Material& m, Real length) {
        return {exp_of(-m.attenuation.x * length), exp_of(-m.attenuation.y * length), exp_of(-m.attenuation.z * length)};
    }

    Colour refraction_weight(const Material& m, Real n_i, Real n_t, bool radiance) {
        const Real k = radiance ? (n_i / n_t) * (n_i / n_t) : Real(1.0);
        return {k * std::sqrt(m.rho.x), k * std::sqrt(m.rho.y), k * std::sqrt(m.rho.z)};
    }

}  // namespace bolt
