#pragma once
#include "continuation.cuh"

namespace bolt::resident {
    // Standard one-sample private lattice. A failed first probe sends the
    // source to the original four-probe policy, preserving its exact handle.
    __device__ inline Probe source_probe(const answer_kernel::View& table, const Source& s,
                                         const answer_detail::Support::Fragment* fragments, const Vec3* points,
                                         std::uint64_t stream, AnswerSlot& a, bool multi_probe = false) {
        if (!table.formula || !table.covered || s.first == s.last)
            return {};
        const auto& patch = table.patches[s.patch];
        if (patch.box)
            return {};
        const auto key = mix64(mix64(0x4c4541564e47ULL ^ stream) ^ std::uint64_t(s.global));
        Real u = keyed_uniform(key, 0, 0, 13), v = keyed_uniform(key, 0, 0, 14);
        Real target = u * s.area;
        int i = s.first;
        for (; i < s.last; ++i) {
            if (target < fragments[i].area)
                break;
            target -= fragments[i].area;
        }
        const auto& f = fragments[i == s.last ? i - 1 : i];
        if (f.last - f.first < 3)
            return {};
        const Vec3 x = points[f.first];
        Vec3 origin{};
        for (int j = f.first + 1; j + 1 < f.last; ++j) {
            const Vec3 b = points[j], c = points[j + 1];
            const Vec3 normal = cross(b - x, c - x);
            const Real area = 0.5f * sqrtf(dot(normal, normal));
            if (target < area || j + 2 == f.last) {
                const Real r = sqrtf(area > 0 ? fminf(fmaxf(target / area, 0), 0.999999f) : 0.5f);
                origin = (1 - r) * x + (r * (1 - u)) * b + (r * u) * c;
                break;
            }
            target -= area;
        }
        const auto& pc = table.pieces[f.piece];
        const Frame side = s.side > 0 ? pc.frame : Frame{pc.frame.t1, -pc.frame.t2, -pc.frame.m};
        const int square = s.local - patch.leaving_first, K = table.K;
        Frame frame = patch.uniform ? side : Frame{patch.t1, patch.t2, patch.m};
        bool retry = false;
        Vec3 q = disc(patch.uniform ? Vec2{v, v} : Vec2{(square % K + v) / K, (square / K + v) / K}, retry);
        Vec3 d = q.x * frame.t1 + q.y * frame.t2 + q.z * frame.m;
        if (retry || (!patch.uniform && !(dot(d, side.m) > 0)))
            return {};
        answer_kernel::View base = table;
        base.formula = false;  // no receiver writes for a private departure
        Packet p{};
        p.w = {1, 1, 1};
        p.face = pc.face;
        const auto normal = cross(pc.p[1] - pc.p[0], pc.p[2] - pc.p[0]);
        const Real reach = 0.25f * sqrtf(0.5f * sqrtf(dot(normal, normal)));
        bool host_needed = false;
        auto try_probe = [&](Vec3 at, Vec3 nrm, Real r) -> bool {
            if (pc.face >= 0) {
                const auto& face = table.faces[pc.face];
                p.st = answer_kernel::face_coords(face, at);
                a.query(base, p, -face.normal, {}, 0);
            } else {
                a.query(base, p, -nrm, at + r * nrm, 0);
            }
            if (a.status) {
                host_needed = true;
                return false;
            }
            return a.kind == int(Answer::Kind::EVENT) && a.piece == f.piece &&
                   (pc.face >= 0 || fabsf(a.distance - r) <= 1e-3f * r);
        };
        bool found = try_probe(origin, side.m, reach);
        if (!found && multi_probe && !host_needed) {
            const Vec3 centroid = (1.0f / 3.0f) * (pc.p[0] + pc.p[1] + pc.p[2]);
            found = try_probe(origin, side.m, 0.01f * reach) ||
                    (!host_needed && try_probe(centroid, side.m, reach)) ||
                    (!host_needed && try_probe(centroid, pc.frame.m, reach));
            if (!found && !host_needed) {
                Probe dropped{};
                dropped.kind = Dropped;
                return dropped;
            }
        }
        if (!found)
            return {};
        p.handle = a.word[0];
        p.leave = true;
        a.query(base, p, d, origin, mix64(key ^ 1ULL));
        if (a.status)
            return {};
        Probe out{};
        if (a.kind == int(Answer::Kind::PASS)) {
            // A probe starting inside a transmitting body can reach an
            // exit without another event. The host applies Beer attenuation
            // before both ledger accounting and the beam's pooled statistic.
            if (pc.lines == 2 && dot(d, pc.frame.m) < 0)
                return {};
            bool leaves = false;
            out.out = answer_kernel::locate(table, a.face, a.st, d, &leaves);
            if (!leaves || out.out < 0)
                return {};
            out.kind = Pass;
            out.point = a.point;
            out.direction = d;
            out.face = a.face;
            out.st = a.st;
        } else
            out.kind = a.kind == int(Answer::Kind::EVENT) ? Dropped : Absorbed;
        return out;
    }
}  // namespace bolt::resident
