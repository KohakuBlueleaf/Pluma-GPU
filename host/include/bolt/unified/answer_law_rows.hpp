// A surface reconstructs on its own patch. Preserve the order of the landed read
// and the positive tensor-product tent weights of each wide draw.
#pragma once
#include "bolt/unified/answer_law_event.hpp"

namespace bolt::answer_kernel {
    BOLT_HD inline Vec2 law_square(const View& v, const AnswerTables::Patch& p, Vec3 d) {
        return disc_to_square({dot(d, p.t1), dot(d, p.t2)}, v.laws.float_atan);
    }

    BOLT_HD inline int law_state(const View& v, const AnswerTables::Patch& p, int first, Vec3 d) {
        if (p.uniform) {
            return first;
        }
        const Real cosine = dot(d, p.m);
        if (!(cosine > 0)) {
            const Vec3 tangent = d - cosine * p.m;
            if (!(dot(tangent, tangent) > 0)) {
                return -1;
            }
            d = normalize(tangent);
        }
        const Vec2 q = law_square(v, p, d);
        return first + interval_of(q.x, v.K) + v.K * interval_of(q.y, v.K);
    }

    struct Tent {
        int i[2];
        Real w[2];
        BOLT_HD Tent(Real q, int K) {
            const Real x = q * K - 0.5f;
            const int lo = static_cast<int>(floor_real(x));
            const Real f = x - lo;
            i[0] = clamp_int(lo, 0, K - 1);
            i[1] = clamp_int(lo + 1, 0, K - 1);
            w[0] = lo < 0 ? 0 : lo + 1 >= K ? 1 : 1.0f - f;
            w[1] = lo < 0 ? 1 : lo + 1 >= K ? 0 : f;
        }
    };

    struct LawRow {
        static constexpr bool accounts = false;
        const View& v;
        const Out& o;
        const Meeting& m;
        int i, p;
        bool radiance;
        Colour carried;
        int items = 0;
        bool density = false;

        BOLT_HD void add(int state, Real w, Colour weight, bool uniform) {
            const Real unit = uniform ? Real(1.0f / PI) : static_cast<Real>(v.K * v.K) / PI;
            put_item(o, i, items++, AnswerItem::ADD, static_cast<int>(radiance ? SetKind::PRODUCT : SetKind::PRIVATE),
                     radiance ? v.product_field : 0, state, (radiance ? w * unit : w) * weight);
        }
        BOLT_HD void line(const law::Draw& draw, bool narrow) {
            density |= !narrow;
            const Vec3 d = draw.direction;
            const int side = dot(d, v.pieces[m.piece].frame.m) >= 0 ? 1 : -1;
            const int q = side == (m.back ? -1 : 1) ? p : find_patch(v, m.piece, side, m.point, -1);
            if (q < 0) {
                return;
            }
            const auto& patch = v.patches[q];
            const int first = radiance ? patch.arriving_first : patch.leaving_first;
            const Colour weight = draw.weight * carried;
            if (patch.uniform || !v.laws.tent) {
                const int index = law_state(v, patch, first, d);
                if (index >= 0) {
                    add(index, 1, weight, patch.uniform);
                }
                return;
            }
            if (!(dot(d, patch.m) > 0)) {
                return;
            }
            const Vec2 sq = law_square(v, patch, d);
            const Tent u(sq.x, v.K), t(sq.y, v.K);
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    const Real w = u.w[a] * t.w[b];
                    if (w > 0) {
                        add(first + u.i[a] + v.K * t.i[b], w, weight, false);
                    }
                }
            }
        }
    };

    // Home traces consume only the split and the keyed shift. The
    // operator has already accounted for the wide response.
    struct SplitOnly {
        static constexpr bool accounts = false;
        BOLT_HD void line(const law::Draw&, bool) {}
    };
    template <bool split_only>
    BOLT_HD inline bool answer_law(const View& v, const In& in, const Out& o, int i, int p, const Meeting& m,
                                   const std::uint64_t* w, Vec3 d, Colour carried) {
        law::Event event{};
        if (!law_event(v, m.piece, w, event, &o, i, p, &m)) {
            return false;
        }
        const int lines = v.pieces[m.piece].lines;
        if (lines < 0 || lines >= law::max_lobes ||
            1 + (lines + 1) * law::draws * (v.laws.tent ? 4 : 1) > o.row_items) {
            return false;
        }
        const auto& patch = v.patches[p];
        LawRow row{v, o, m, i, p, in.carries[i] == static_cast<int>(Line::Carries::RADIANCE), carried};
        if (row.radiance) {
            const int state = law_state(v, patch, patch.leaving_first, -1.0f * d);
            if (state >= 0) {
                put_item(o, i, row.items++, AnswerItem::ADD, static_cast<int>(SetKind::PRODUCT), v.laws.product_landed,
                         state, carried);
            }
        }
        law::Split split{};
        if constexpr (split_only) {
            SplitOnly sink;
            split = law::respond_by_scale(v.laws, event, lines, v.K, patch.m, false, sink);
        } else
            split = law::respond_by_scale(v.laws, event, lines, v.K, patch.m, false, row);
        const int lattice = split.narrow_count * law::draws;
        if (split.narrow) {
            std::uint64_t h = mix64(in.line_key[i]);
            h = mix64(h ^ bits_of(m.point.x));
            h = mix64(h ^ bits_of(m.point.y));
            h = mix64(h ^ bits_of(m.point.z));
            h = mix64(h ^ bits_of(d.x));
            h = mix64(h ^ bits_of(d.y));
            h = mix64(h ^ bits_of(d.z));
            o.narrow[i] = split.narrow;
            o.lattice[i] = lattice;
            o.shift_x[i] = keyed_uniform(h, 0, 0, 41);
            o.shift_y[i] = keyed_uniform(h, 0, 0, 42);
        }
        o.flight[i] = {patch.chart, false, row.radiance && !split.branches && !lattice && row.density};
        finish_event(o, i, m, w, lines, split.branches + lattice, row.items, event.geometric, m.back ? -1 : 1);
        return true;
    }
}  // namespace bolt::answer_kernel
