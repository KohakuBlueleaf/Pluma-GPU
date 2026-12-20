// One law for the answer's ordered receiver writes and the material table's full
// Response. A sink chooses which outputs it needs. A single lattice is live at a time.
#pragma once

#include "bolt/core/keyed.hpp"
#include "bolt/unified/answer_rough.hpp"

namespace bolt::law {
    struct Event {
        MaterialData material;
        Frame frame;
        Vec3 geometric, along;
        std::uint64_t key;
        Real cover;
        bool shaded;
    };
    struct Draw {
        Vec3 direction;
        Colour weight;
        Real density;
    };
    struct Account {
        Colour budget{}, raw_mean{}, stored{}, dropped{}, loss{}, excess{}, shortfall{};
    };
    struct Split {
        int branches = 0, narrow_count = 0, drawn = 0;
        std::uint32_t narrow = 0;
    };

    BOLT_HOST_DEVICE inline std::uint64_t bits(Real x) {
        if constexpr (sizeof(Real) == 4) {
            union {
                float f;
                std::uint32_t u;
            } r;
            r.f = x;
            return r.u;
        } else {
            union {
                double f;
                std::uint64_t u;
            } r;
            r.f = x;
            return r.u;
        }
    }

    BOLT_HOST_DEVICE inline bool positive(Colour c) {
        return c.x > 0 || c.y > 0 || c.z > 0;
    }

    BOLT_HOST_DEVICE inline LawSample own_line(const View& v, const Event& s, const RoughPrepared& prep, int i,
                                               const Number& num) {
        const MaterialData& m = s.material;
        const Vec3 wo = -1.0f * s.along;
        const Frame& f = s.frame;
        if (i == 0 && m.kind == MaterialData::ROUGH) {
            const Real u = keyed_uniform(s.key, bits(num.u.x), bits(num.u.y), PURPOSE_LOBE);
            return rough_sample(v, prep, f, wo, u, num);
        }
        if (i == 0 && m.kind == MaterialData::MIRROR) {
            return {s.along - (2.0f * dot(s.along, f.m)) * f.m, m.rho, 1};
        }
        const Vec3 d = to_world(f, num.lambert);
        const Real ci = dot(d, f.m);
        Colour w{};
        if (m.kind == MaterialData::LAMBERT) {
            w = m.rho;
        }
        if (m.kind == MaterialData::ROUGH && ci > 0) {
            w = PI * rough_response(v, prep, f, wo, d).diffuse;
        }
        return {d, w, ci / PI};
    }

    // The lobe callback repeats this draw for its raw weight. Use the same value
    // before the shading-normal rejection, so dropped flux remains in the denominator.
    BOLT_HOST_DEVICE inline Draw surface_line(const View& v, const Event& s, const RoughPrepared& prep, int i,
                                              int lines, const Number& num, Colour* raw) {
        const MaterialData& m = s.material;
        const Vec3 wo = -1.0f * s.along;
        const bool coat = m.coated && i == lines - 1;
        const LawSample d =
            coat ? coat_sample(v, s.frame, wo, m.factor, m.coat_roughness, num) : own_line(v, s, prep, i, num);
        Real scale = s.cover;
        const Real ci = dot(d.direction, s.frame.m);
        if (!coat && m.coated && ci > 0.0) {
            const Real eo = coat_lobe_albedo(v, m.coat_roughness, dot(wo, s.frame.m));
            const Real ei = coat_lobe_albedo(v, m.coat_roughness, ci);
            const Real attenuation = 1.0f - m.factor * maximum(eo, ei);
            scale *= attenuation;
        }
        *raw = scale * d.weight;
        const bool drop = s.shaded && ((dot(d.direction, s.geometric) > 0.0) != (ci > 0.0));
        return {d.direction, drop ? (coat ? Colour{} : Real(0) * d.weight) : *raw, d.pdf};
    }

    BOLT_HOST_DEVICE inline Colour surface_lobe(const View& v, const Event& s, const RoughBudgets& b, int i,
                                                int lines) {
        const MaterialData& m = s.material;
        const Real co = dot(-1.0f * s.along, s.frame.m);
        if (m.coated && i == lines - 1) {
            const Real f = co > 0.0 ? m.factor * coat_lobe_albedo(v, m.coat_roughness, co) : Real(0);
            return s.cover * Colour{f, f, f};
        }
        if (m.kind == MaterialData::ROUGH) {
            return s.cover * (i == lines ? b.diffuse : b.reflected);
        }
        if (m.kind == MaterialData::LAMBERT) {
            Real kept = 1;
            if (m.coated && m.factor > 0) {
                const Real mean = bilinear(v.coat.lambert, axis(maximum(co, 0)), axis(m.coat_roughness));
                kept = 1.0f - m.factor * mean;
            }
            return (s.cover * kept) * m.rho;
        }
        return {};
    }

    BOLT_HOST_DEVICE inline Real lobe_projected_angle(const Draw* d, Vec3 axis) {
        Real sum = 0, cosine = 0;
        int count = 0;
        const bool along = dot(axis, axis) > 0;
        for (int k = 0; k < draws; ++k) {
            const Real p = d[k].density;
            if (!(p > 0)) {
                continue;
            }
            sum += p;
            cosine += p * (along ? std::abs(dot(d[k].direction, axis)) : Real(1));
            ++count;
        }
        return count && sum > 0 ? (static_cast<Real>(count) / sum) * (cosine / sum) : Real(0);
    }

    template <bool accounts>
    BOLT_HOST_DEVICE inline void stored_weights(Draw* d, Colour budget, Colour raw, Account* a) {
        Colour kept{};
        if constexpr (accounts) {
            for (int k = 0; k < draws; ++k) {
                kept = kept + d[k].weight;
            }
            a->budget = budget;
        }
        const auto channel = [&](Real b, Real total, Real w, Real& mean, Real& excess, Real& shortfall, Real& dropped,
                                 Real& loss) -> Real {
            if constexpr (accounts) {
                mean = total / Real(draws);
                excess = maximum(0.0, mean - b);
                shortfall = maximum(0.0, b - mean);
                if (b > 0) {
                    if (total > 0) {
                        dropped = maximum(0.0, b * (1.0f - w / total));
                    } else {
                        loss = b;
                    }
                }
            }
            return b > 0 && total > 0 ? b / total : Real(0);
        };
        const Colour scale{
            channel(budget.x, raw.x, kept.x, a->raw_mean.x, a->excess.x, a->shortfall.x, a->dropped.x, a->loss.x),
            channel(budget.y, raw.y, kept.y, a->raw_mean.y, a->excess.y, a->shortfall.y, a->dropped.y, a->loss.y),
            channel(budget.z, raw.z, kept.z, a->raw_mean.z, a->excess.z, a->shortfall.z, a->dropped.z, a->loss.z)};
        for (int k = 0; k < draws; ++k) {
            d[k].weight = d[k].weight * scale;
            if constexpr (accounts) {
                a->stored = a->stored + d[k].weight;
            }
        }
    }

    // Test each ray slot with two draws. The last slot is always a density.
    BOLT_HOST_DEVICE inline int split_law(const View& v, const Event& s, const RoughPrepared& prep, int lines) {
        int branches = 0;
        Colour raw;
        for (int i = 0; i < lines; ++i) {
            const Vec3 a = surface_line(v, s, prep, i, lines, v.numbers[split_a], &raw).direction;
            const Vec3 b = surface_line(v, s, prep, i, lines, v.numbers[split_b], &raw).direction;
            if (a.x == b.x && a.y == b.y && a.z == b.z) {
                branches |= 1 << i;
            }
        }
        return branches;
    }

    // The law's program at one event: the prepared state of its rough layer, its lobe budgets and its split
    // branches. The material is read here only; a caller treats the result as opaque.
    struct Program {
        RoughPrepared prep;
        RoughBudgets budget;
        int branches;
    };
    BOLT_HOST_DEVICE inline Program prepare(const View& v, const Event& s, int lines) {
        const MaterialData& m = s.material;
        Program p;
        p.prep = m.kind == MaterialData::ROUGH ? rough_prepare(v, m, s.frame, -1.0f * s.along) : RoughPrepared{};
        p.budget = rough_budgets(v, p.prep, m.coated ? m.factor : Real(0), m.coat_roughness);
        p.branches = split_law(v, s, p.prep, lines);
        return p;
    }

    // Which coordinates lobe i of the law draws from a square sample: an angle (rough or coat), none (mirror)
    // or a disc (cosine-weighted).
    enum class Coordinates { Angle, None, Disc };
    BOLT_HOST_DEVICE inline Coordinates coordinates(const Event& s, int i, int lines) {
        const MaterialData& m = s.material;
        if ((m.coated && i == lines - 1) || (i == 0 && m.kind == MaterialData::ROUGH)) {
            return Coordinates::Angle;
        }
        return i == 0 && m.kind == MaterialData::MIRROR ? Coordinates::None : Coordinates::Disc;
    }

    // The event of an uncoated Lambert side of colour rho in the given frame.
    BOLT_HOST_DEVICE inline Event lambert_event(const Frame& frame, Vec3 geometric, Vec3 along, Real cover,
                                                Colour rho) {
        Event e{};
        e.material.kind = MaterialData::LAMBERT;
        e.material.rho = rho;
        e.frame = frame;
        e.geometric = geometric;
        e.along = along;
        e.cover = cover;
        return e;
    }

    template <class Sink>
    BOLT_HOST_DEVICE inline Split respond_by_scale(const View& v, const Event& s, int lines, int K, Vec3 axis,
                                                   bool other, Sink& sink) {
        const MaterialData& m = s.material;
        const RoughPrepared prep =
            m.kind == MaterialData::ROUGH ? rough_prepare(v, m, s.frame, -1.0f * s.along) : RoughPrepared{};
        const int branches = split_law(v, s, prep, lines);
        Split split;
        split.drawn = 2 * lines;
        for (int i = 0; i < lines; ++i) {
            if (!(branches & (1 << i))) {
                continue;
            }
            ++split.branches;
            ++split.drawn;
            if constexpr (Sink::accounts) {
                Colour raw;
                const Draw d = surface_line(v, s, prep, i, lines, v.numbers[middle], &raw);
                if (positive(d.weight)) {
                    sink.branch(d);
                }
            }
        }
        const Real square = PI / static_cast<Real>(K * K);
        const RoughBudgets budget = rough_budgets(v, prep, m.coated ? m.factor : Real(0), m.coat_roughness);
        const Number* numbers = v.numbers + (other ? draws : 0);
        Draw d[draws];
        for (int i = 0; i <= lines; ++i) {
            if (branches & (1 << i)) {
                continue;
            }
            split.drawn += draws;
            Colour total{};
            for (int k = 0; k < draws; ++k) {
                Colour raw;
                d[k] = surface_line(v, s, prep, i, lines, numbers[k], &raw);
                total = total + raw;
            }
            const Real projected = lobe_projected_angle(d, axis);
            const bool narrow = projected > 0 && projected < square;
            if (narrow) {
                split.narrow |= 1u << i;
                ++split.narrow_count;
                if constexpr (!Sink::accounts) {
                    continue;
                }
            }
            Account a;
            stored_weights<Sink::accounts>(d, surface_lobe(v, s, budget, i, lines), total, &a);
            if constexpr (Sink::accounts) {
                sink.account(i, a);
            }
            for (int k = 0; k < draws; ++k) {
                if (positive(d[k].weight)) {
                    sink.line(d[k], narrow);
                }
            }
        }
        return split;
    }
}  // namespace bolt::law
