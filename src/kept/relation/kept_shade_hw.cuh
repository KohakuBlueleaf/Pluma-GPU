#pragma once
// 16-lane half-warp-per-event generic answer-law shading kernel (law::draws == 16):
// Eliminates per-thread Draw d[16] (448 bytes of registers) and evaluates all 16
// quadrature draws in parallel across a half-warp (2 events per 32-lane warp).
// Completely material-agnostic: calls law::surface_line / law::surface_lobe directly
// for any material exported by the front end; warps stay coherent via (cell, piece) sorting.

#include "continuation.cuh"

namespace bolt::kept_shade_hw {
    using namespace bolt::resident;

    static_assert(law::draws == 16, "kept_shade_hw assumes law::draws == 16 (half-warp)");

    __device__ __forceinline__ float sum16(unsigned mask16, float x) {
        x += __shfl_xor_sync(mask16, x, 8);
        x += __shfl_xor_sync(mask16, x, 4);
        x += __shfl_xor_sync(mask16, x, 2);
        x += __shfl_xor_sync(mask16, x, 1);
        return x;
    }

    __device__ __forceinline__ int sum16_int(unsigned mask16, int x) {
        x += __shfl_xor_sync(mask16, x, 8);
        x += __shfl_xor_sync(mask16, x, 4);
        x += __shfl_xor_sync(mask16, x, 2);
        x += __shfl_xor_sync(mask16, x, 1);
        return x;
    }

    __device__ __forceinline__ int exscan16(unsigned mask16, int lane16, int val, int& total) {
        int x = val;
        int t = __shfl_up_sync(mask16, x, 1);
        if (lane16 >= 1)
            x += t;
        t = __shfl_up_sync(mask16, x, 2);
        if (lane16 >= 2)
            x += t;
        t = __shfl_up_sync(mask16, x, 4);
        if (lane16 >= 4)
            x += t;
        t = __shfl_up_sync(mask16, x, 8);
        if (lane16 >= 8)
            x += t;
        total = __shfl_sync(mask16, x, (threadIdx.x & 16) + 15);
        return x - val;
    }

    // Per-half-warp shared state: lane16 == 0 computes event/rough/budget/lobe setup ONCE
    // and broadcasts to all 16 quadrature lanes, eliminating 16x redundant ALU & register pressure.
    struct alignas(16) HalfWarpShared {
        std::uint64_t w[4];
        law::Event event;
        RoughPrepared prep;
        RoughBudgets budget;
        Colour b_lobe;
        int branches;
        int lines;
        int ok;
    };

    // Half-warp (16 lanes = law::draws) generic law shading.
    // Writes directly into AnswerSlot `a` in exact deterministic k=0..15 order.
    __device__ __forceinline__ bool shade_law_halfwarp(const answer_kernel::View& av, const Packet& p, Vec3 local_d,
                                                       std::uint64_t line_key, int patch_idx, AnswerSlot& a,
                                                       HalfWarpShared& sh, unsigned mask16, int lane16) {
        const AnswerTables::Piece& pc = av.pieces[a.piece];
        const bool back = a.side < 0;
        const int side = back ? -1 : 1;
        const int lines = pc.lines;

        if (lane16 == 0) {
            int ok = 0;
            if (lines >= 0 && lines < law::max_lobes &&
                1 + (lines + 1) * law::draws * (av.laws.tent ? 4 : 1) <= width) {
                answer_kernel::pack_surface(pc, a.piece, back, a.point, local_d, false, a.distance, sh.w);
                law::Event ev{};
                if (answer_kernel::law_event(av, a.piece, sh.w, ev)) {
                    sh.event = ev;
                    const auto program = law::prepare(av.laws, ev, lines);
                    sh.prep = program.prep;
                    sh.branches = program.branches;
                    sh.budget = program.budget;
                    sh.lines = lines;
                    ok = 1;
                }
            }
            sh.ok = ok;
        }
        __syncwarp(mask16);
        if (!sh.ok)
            return false;

        const auto& patch = av.patches[patch_idx];
        const Colour carried = p.w;
        const Real square = PI / static_cast<Real>(av.K * av.K);
        const int branches = sh.branches;
        const int split_branches = __popc(branches);
        int narrow_count = 0;
        std::uint32_t narrow_mask = 0;
        int total_items = 0;
        const bool along = dot(patch.m, patch.m) > 0.0f;

        for (int lobe = 0; lobe <= lines; ++lobe) {
            if (branches & (1 << lobe))
                continue;
            Colour raw{};
            law::Draw dk = law::surface_line(av.laws, sh.event, sh.prep, lobe, lines, av.laws.numbers[lane16], &raw);
            const Colour total{sum16(mask16, raw.x), sum16(mask16, raw.y), sum16(mask16, raw.z)};

            const Real dp = dk.density > 0.0f ? dk.density : Real(0);
            const Real p_sum = sum16(mask16, dp);
            const Real c_sum =
                sum16(mask16, dp > 0.0f ? dp * (along ? fabsf(dot(dk.direction, patch.m)) : Real(1)) : Real(0));
            const int cnt = sum16_int(mask16, dp > 0.0f ? 1 : 0);
            const Real projected = (cnt && p_sum > 0.0f) ? (static_cast<Real>(cnt) / p_sum) * (c_sum / p_sum) : Real(0);
            const bool narrow = projected > 0.0f && projected < square;
            if (narrow) {
                narrow_mask |= 1u << lobe;
                ++narrow_count;
                continue;
            }

            if (lane16 == 0)
                sh.b_lobe = law::surface_lobe(av.laws, sh.event, sh.budget, lobe, lines);
            __syncwarp(mask16);
            const Colour b_lobe = sh.b_lobe;
            const Colour sc{b_lobe.x > 0.0f && total.x > 0.0f ? b_lobe.x / total.x : Real(0),
                            b_lobe.y > 0.0f && total.y > 0.0f ? b_lobe.y / total.y : Real(0),
                            b_lobe.z > 0.0f && total.z > 0.0f ? b_lobe.z / total.z : Real(0)};
            dk.weight = dk.weight * sc;

            int my_cnt = 0;
            int my_idx[4];
            Colour my_w[4];
            if (law::positive(dk.weight)) {
                const Vec3 d = dk.direction;
                const int dside = dot(d, pc.frame.m) >= 0.0f ? 1 : -1;
                const int q_idx =
                    dside == side ? patch_idx : answer_kernel::find_patch(av, a.piece, dside, a.point, -1);
                if (q_idx >= 0) {
                    const auto& qpatch = av.patches[q_idx];
                    const int first = qpatch.leaving_first;
                    const Colour weight = dk.weight * carried;
                    if (qpatch.uniform || !av.laws.tent) {
                        const int st = answer_kernel::law_state(av, qpatch, first, d);
                        if (st >= 0) {
                            my_idx[0] = st;
                            my_w[0] = weight;
                            my_cnt = 1;
                        }
                    } else if (dot(d, qpatch.m) > 0.0f) {
                        const Vec2 sq = answer_kernel::law_square(av, qpatch, d);
                        const answer_kernel::Tent u(sq.x, av.K), t(sq.y, av.K);
                        for (int bb = 0; bb < 2; ++bb) {
                            for (int aa = 0; aa < 2; ++aa) {
                                const Real tw = u.w[aa] * t.w[bb];
                                if (tw > 0.0f) {
                                    my_idx[my_cnt] = first + u.i[aa] + av.K * t.i[bb];
                                    my_w[my_cnt] = tw * weight;
                                    ++my_cnt;
                                }
                            }
                        }
                    }
                }
            }
            int lobe_items = 0;
            const int my_off = exscan16(mask16, lane16, my_cnt, lobe_items);
            for (int m = 0; m < my_cnt; ++m) {
                const int pos = total_items + my_off + m;
                a.calls[pos] = static_cast<std::uint8_t>(AnswerItem::ADD);
                a.sets[pos] = 2;  // PRIVATE
                a.group[pos] = 0;
                a.index[pos] = my_idx[m];
                a.x[pos] = my_w[m].x;
                a.y[pos] = my_w[m].y;
                a.z[pos] = my_w[m].z;
            }
            total_items += lobe_items;
        }

        if (lane16 == 0) {
            const int lattice = narrow_count * law::draws;
            a.narrow = narrow_mask;
            a.lattice = lattice;
            if (narrow_mask) {
                std::uint64_t h = mix64(line_key);
                h = mix64(h ^ answer_kernel::bits_of(a.point.x));
                h = mix64(h ^ answer_kernel::bits_of(a.point.y));
                h = mix64(h ^ answer_kernel::bits_of(a.point.z));
                h = mix64(h ^ answer_kernel::bits_of(local_d.x));
                h = mix64(h ^ answer_kernel::bits_of(local_d.y));
                h = mix64(h ^ answer_kernel::bits_of(local_d.z));
                a.shift = {keyed_uniform(h, 0, 0, 41), keyed_uniform(h, 0, 0, 42)};
            }
            a.status = 0;
            a.kind = static_cast<std::uint8_t>(Answer::Kind::EVENT);
            for (int k = 0; k < 4; ++k)
                a.word[k] = sh.w[k];
            a.handle = lines;
            a.lines = split_branches + lattice;
            a.normal = sh.event.geometric;
            a.side = side;
            a.items = total_items;
        }
        return true;
    }
}  // namespace bolt::kept_shade_hw
