#pragma once
#include "resident.hpp"

namespace bolt::resident {
    // An alpha-tested, flat diffuse shell. These cells have no interior
    // triangles. At either face a hole skips the triangle, so no ray offset
    // or extra event is introduced.
    __device__ inline Vec2 mask_uv(const answer_kernel::View& t, int i, Vec3 q) {
        const auto& s = t.surface;
        const auto& tri = s.triangles[s.pieces[i].triangle];
        return answer_kernel::surface::uv_at(tri, answer_kernel::surface::weights(s, tri, q));
    }
    __device__ inline bool covered(const answer_kernel::View& v, answer_detail::Mask mask, int i, Vec3 q) {
        const auto& s = v.surface;
        const auto& t = s.textures[s.pieces[i].base_texture];
        Vec2 uv = mask_uv(v, i, q);
        Real x = uv.x * t.width, y = uv.y * t.height;
        auto alpha = [&](long a, long b) {
            auto u = answer_kernel::surface::wrapped(a, t.width, t.wrap_u);
            auto w = answer_kernel::surface::wrapped(b, t.height, t.wrap_v);
            return s.bytes[t.first + (w * t.width + u) * 4 + 3] / 255.0f;
        };
        if (t.nearest)
            return mask.factor * alpha(long(floorf(x)), long(floorf(y))) >= mask.cutoff;
        x -= 0.5f;
        y -= 0.5f;
        long a = long(floorf(x)), b = long(floorf(y));
        Real value = answer_kernel::surface::channel(x - a, y - b, alpha(a, b), alpha(a + 1, b), alpha(a, b + 1),
                                                     alpha(a + 1, b + 1));
        return mask.factor * value >= mask.cutoff;
    }
    __device__ inline Vec3 mask_point(const AnswerTables::Piece& pc, Vec3 q) {
        auto b = answer_kernel::triangle_barycentric(pc.p.data(), q);
        auto quant = [](Real x) {
            const Real t = fminf(1.0625f, fmaxf(-0.0625f, x));
            return -0.0625f + Real(llroundf((t + 0.0625f) / 1.125f * 262143)) / 262143 * 1.125f;
        };
        return pc.p[0] + quant(b.x) * (pc.p[1] - pc.p[0]) + quant(b.y) * (pc.p[2] - pc.p[0]);
    }
    __device__ inline law::Event mask_law(const answer_kernel::View& v, int i, bool back, Vec3 point, Vec3 d) {
        const auto& pc = v.pieces[i];
        const auto& s = v.surface;
        return law::lambert_event(
            back ? Frame{pc.frame.t1, -pc.frame.t2, -pc.frame.m} : pc.frame, {}, d,
            back && !s.pieces[i].two_sided ? 0 : 1,
            pc.rho * answer_kernel::surface::sample<true>(s, s.pieces[i].base_texture, mask_uv(v, i, point)));
    }
    template <class Packet, class Slot>
    __device__ bool mask_query(const answer_kernel::View& v, answer_detail::Mask mask, const Packet& p, Vec3 d,
                               Vec3 from, const answer_kernel::Out& o, Slot& a) {
        using namespace answer_kernel;
        auto pass = [&](int face, Vec3 q, Vec2 st) {
            a.status = 0;
            a.kind = int(Answer::Kind::PASS);
            a.point = q;
            a.face = face;
            a.st = st;
            return true;
        };
        auto hit = [&](int face, Vec2 st, Vec3 q, bool back) {
            for (int k = v.in_face_first[face]; k < v.in_face_first[face + 1]; ++k) {
                const int i = v.in_face[k];
                const auto& pc = v.pieces[i];
                if (back && (pc.flags & AnswerTables::BACK_ACROSS))
                    continue;
                if (point_in_triangle_2d(st, pc.st.data()) && covered(v, mask, i, q))
                    return i;
            }
            return -1;
        };
        if (v.pieces[0].face < 0) {
            const Vec3 origin = p.leave || p.face < 0 ? from : face_point(v.faces[p.face], p.st);
            auto m = march(v, origin, d, p.leave ? v.pieces[0].plane : -1);
            if (m.kind == Meeting::EXIT)
                return pass(m.face, m.point, m.st);
            if (m.kind != Meeting::SURFACE)
                return false;
            const auto& pc = v.pieces[m.piece];
            if (!covered(v, mask, m.piece, m.point)) {
                m = march(v, origin, d, pc.plane);
                return m.kind == Meeting::EXIT && pass(m.face, m.point, m.st);
            }
            const Vec3 point = mask_point(pc, m.point);
            if (!covered(v, mask, m.piece, point) || !v.laws.numbers)
                return false;
            const int side = m.back ? -1 : 1;
            const int patch = find_patch(v, m.piece, side, m.point, -1);
            if (patch < 0 || v.patches[patch].uniform || v.patches[patch].box)
                return false;
            const auto e = mask_law(v, m.piece, m.back, point, d);
            LawRow row{v, o, m, 0, patch, false, p.w};
            const auto split = law::respond_by_scale(v.laws, e, 0, v.K, v.patches[patch].m, false, row);
            if (split.narrow || split.branches)
                return false;
            // The fully covered straight slot reserves draw zero.
            std::uint64_t w[4] = {std::uint64_t(m.piece)};
            finish_event(o, 0, m, w, 0, 1, row.items, e.frame.m, side);
            return true;
        }
        if (p.face < 0 && !p.leave)
            return false;
        Vec3 origin = p.leave ? from : face_point(v.faces[p.face], p.st);
        Meeting m;
        if (p.leave) {
            const int f = v.pieces[std::uint32_t(p.handle)].face;
            if (dot(d, v.faces[f].normal) > 0)
                return pass(f, origin, face_coords(v.faces[f], origin));
        } else {
            m.piece = hit(p.face, p.st, origin, false);
            m.point = origin;
        }
        if (m.piece < 0) {
            if (!ray_exit(v, origin, d, &m.distance, &m.face, &m.st, &m.point))
                return false;
            m.piece = hit(m.face, m.st, m.point, true);
            if (m.piece < 0)
                return pass(m.face, m.point, m.st);
            m.back = true;
        }
        const auto& pc = v.pieces[m.piece];
        Vec3 point = mask_point(pc, m.point);
        if (!covered(v, mask, m.piece, point) || !v.laws.numbers)
            return false;
        const int side = m.back ? -1 : 1;
        bool out = false;
        int j = locate(v, pc.face, face_coords(v.faces[pc.face], m.point), d, &out);
        const int patch = find_patch(v, m.piece, side, m.point,
                                     j < 0 ? -1
                                     : out ? v.out_ref_piece[j]
                                           : v.in_ref_piece[j]);
        if (patch < 0 || v.patches[patch].uniform || v.patches[patch].box)
            return false;
        const auto e = mask_law(v, m.piece, m.back, point, d);
        LawRow row{v, o, m, 0, patch, false, p.w};
        if (law::respond_by_scale(v.laws, e, 0, v.K, v.patches[patch].m, false, row).narrow)
            return false;
        // The straight branch has zero weight on a covered hit but occupies
        // slot zero. Keep the ordinary field draw in slot one.
        std::uint64_t w[4] = {std::uint64_t(m.piece)};
        finish_event(o, 0, m, w, 0, 1, row.items, e.frame.m, side);
        return true;
    }
}  // namespace bolt::resident
