#pragma once
// The march of a beam through one cell's answer tables, by one thread or one
// warp, and the meeting of a beam leaving a piece: shared by the routes and the
// kind kernels.

#include "continuation.cuh"

namespace bolt::resident::sweep {

    // answer_kernel::nearest by one warp: lanes take up to 32 nodes of a
    // shared stack at a time and test leaf triangles in parallel; the
    // nearest (t, piece) is the same as the one-thread traversal's.
    constexpr int warp_stack = 256;
    __device__ inline int warp_nearest(const answer_kernel::View& v, Vec3 o, Vec3 d, int skip_a, int skip_b, Real* t,
                                       Real t_lo, int* stack, int lane) {
        if (v.node_count == 0)
            return -1;
        const Vec3 inv{Real(1.0f / d.x), Real(1.0f / d.y), Real(1.0f / d.z)};
        int hit = -1, top = 1;
        Real best = *t;
        if (!lane)
            stack[0] = 0;
        __syncwarp();
        while (top > 0) {
            const int take = min(32, top);
            const int node = lane < take ? stack[top - 1 - lane] : -1;
            top -= take;
            __syncwarp();
            bool inner = false;
            int first = 0, second = 0;
            Real lt = best;
            int li = -1;
            if (node >= 0) {
                const auto& n = v.nodes[node];
                if (answer_kernel::box_entry(o, inv, n.lo, n.hi) <= best) {
                    if (n.count == 0) {
                        inner = true;
                        first = n.first;
                        second = n.second;
                    } else
                        for (int k = n.first; k < n.first + n.count; ++k) {
                            const int i = v.members[k];
                            const auto& pc = v.pieces[i];
                            if (pc.plane == skip_a || pc.plane == skip_b)
                                continue;
                            Real ti;
                            if (answer_kernel::ray_triangle(o, d, pc, ti) && ti > t_lo &&
                                (ti < lt || (ti == lt && (li < 0 || i < li))))
                                lt = ti, li = i;
                        }
                }
            }
            const unsigned pushes = __ballot_sync(~0u, inner);
            const int count = 2 * __popc(pushes);
            if (top + count > warp_stack)
                return -2;
            if (inner) {
                const int at = top + 2 * __popc(pushes & ((1u << lane) - 1));
                stack[at] = first;
                stack[at + 1] = second;
            }
            top += count;
            // The warp's nearest of this batch: smallest t, then smallest piece.
            for (int off = 16; off; off >>= 1) {
                const Real ot = __shfl_xor_sync(~0u, lt, off);
                const int oi = __shfl_xor_sync(~0u, li, off);
                if (oi >= 0 && (li < 0 || ot < lt || (ot == lt && oi < li)))
                    lt = ot, li = oi;
            }
            if (li >= 0 && (lt < best || (lt == best && (hit < 0 || li < hit))))
                best = lt, hit = li;
            __syncwarp();
        }
        *t = best;
        return hit;
    }
    // answer_kernel::march with a given nearest: Nearest(t) returns the
    // piece met before t (setting t), -1 for none, -2 for the host.
    template <bool Packed = false, class Nearest>
    __device__ inline answer_kernel::Meeting march_by(const answer_kernel::View& v, Vec3 o, Vec3 d, Nearest nearest,
                                                      const answer_kernel::FaceCandidate* faces = nullptr) {
        using answer_kernel::Meeting;
        Real ex_distance = 0;
        int ex_face = -1;
        Vec2 ex_st{};
        Vec3 ex_point{};
        if (!answer_kernel::ray_exit(v, o, d, &ex_distance, &ex_face, &ex_st, &ex_point))
            return answer_kernel::absorbed(0);
        const Real to_exit = fmaxf(0, ex_distance);
        Real best = to_exit;
        const int hit = nearest(best);
        if (hit == -2)
            return answer_kernel::host();
        if (hit >= 0) {
            const auto& pc = v.pieces[hit];
            if (pc.flags & AnswerTables::HOST_MEETING)
                return answer_kernel::host();
            const bool back = answer_kernel::k_dot(d, pc.frame.m) > 0;
            if (back && !(pc.flags & AnswerTables::TWO_SIDED))
                return answer_kernel::absorbed(best);
            Meeting m;
            m.kind = Meeting::SURFACE;
            m.distance = best;
            m.piece = hit;
            m.back = back;
            m.point = answer_kernel::k_add(o, answer_kernel::k_mul(best, d));
            return m;
        }
        for (int k = v.in_face_first[ex_face]; k < v.in_face_first[ex_face + 1]; ++k) {
            int i;
            std::uint32_t flags;
            if (answer_kernel::face_candidate<Packed>(v, faces, k, ex_st, true, i, flags)) {
                if (flags & AnswerTables::HOST_MEETING)
                    return answer_kernel::host();
                if (!(flags & AnswerTables::TWO_SIDED))
                    return answer_kernel::absorbed(to_exit);
                Meeting m;
                m.kind = Meeting::SURFACE;
                m.distance = to_exit;
                m.piece = i;
                m.back = true;
                m.face = ex_face;
                m.st = ex_st;
                m.point = ex_point;
                return m;
            }
        }
        Meeting m;
        m.kind = Meeting::EXIT;
        m.distance = to_exit;
        m.face = ex_face;
        m.st = ex_st;
        m.point = ex_point;
        return m;
    }

    // The meeting of a beam that leaves the piece its handle names (route_ordinary's
    // leaving case): the host for a host handle or piece; at a face piece, the exit when
    // the beam points out of the face, else the march (two-sided) or absorption; any
    // other piece, the march skipping the piece's plane. March(o, d, skip) is the march.
    template <class March>
    __device__ inline answer_kernel::Meeting leave_meet_by(const answer_kernel::View& v, const Packet& p, Vec3 d,
                                                           Vec3 from, March march) {
        using answer_kernel::Meeting;
        const std::uint64_t w0 = p.handle;
        if (w0 >> 63)
            return answer_kernel::host();
        const int piece =
            (w0 & (std::uint64_t(1) << 34)) ? int(w0 & ((std::uint64_t(1) << 24) - 1)) : int(std::uint32_t(w0));
        const auto& pc = v.pieces[piece];
        if (pc.flags & AnswerTables::HOST_MEETING)
            return answer_kernel::host();
        if (pc.face >= 0) {
            const auto& fg = v.faces[pc.face];
            if (answer_kernel::k_dot(d, fg.normal) > 0) {
                Meeting g;
                g.kind = Meeting::EXIT;
                g.distance = 0;
                g.face = pc.face;
                g.st = answer_kernel::face_coords(fg, from);
                g.point = from;
                return g;
            }
            return (pc.flags & AnswerTables::TWO_SIDED) ? march(from, d, pc.plane) : answer_kernel::absorbed(0);
        }
        return march(from, d, pc.plane);
    }

    // leave_meet_by with the thread's march (Warp false) or the warp's (Warp true: every
    // lane passes the same arguments; stack is the warp's warp_stack shared ints).
    template <bool Warp>
    __device__ inline answer_kernel::Meeting leave_meet(const answer_kernel::View& v, const Packet& p, Vec3 d,
                                                        Vec3 from, int* stack = nullptr, int lane = 0) {
        return leave_meet_by(v, p, d, from, [&](Vec3 o, Vec3 dd, int skip) {
            if constexpr (Warp)
                return march_by(v, o, dd,
                                [&](Real& t) { return warp_nearest(v, o, dd, skip, -1, &t, 0, stack, lane); });
            else
                return answer_kernel::march(v, o, dd, skip);
        });
    }

}  // namespace bolt::resident::sweep
