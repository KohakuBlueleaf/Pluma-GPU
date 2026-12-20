// The first pass of the directional stage, made once an event at its step: the lobes of an event (the density lines that are no branch, then the field-law line),
// their draws' projected angles (which lobes are narrow, so that their lattices go on as lines), the scale of each lobe's draws (its budget over the draws' raw
// weights) and the facts of the draws the Flight read asks. One warp an event; the event's common state is held once a warp in shared memory (WarpEvent), the lanes
// take the draws of all the lobes in turn (t = lane + 32 r over lobe * draws + k) and keep nothing but their own draw and running sums.
#pragma once
#include "src/read/physics/layout.cuh"
#include "src/read/physics/lobes.cuh"
#include "src/read/physics/prepared.cuh"

namespace bcu {

    template <int W = 32>
    __device__ __forceinline__ LobeSums warp_sum(LobeSums l) {
        l.sum = warp_sum<W>(l.sum);
        l.weighted_cosine = warp_sum<W>(l.weighted_cosine);
        l.count = static_cast<int>(warp_sum<W>(static_cast<float>(l.count)));
        return l;
    }

    template <int W = 32>
    __device__ __forceinline__ int warp_or(int v) {
        for (int offset = W / 2; offset > 0; offset >>= 1) {
            v |= __shfl_xor_sync(FULL_WARP, v, offset);
        }
        return v;
    }

    // Whether the spawn of an event of this material reads the lobes' mask (a rough surface or a clear coat has lobes that may go on as lines).
    BCU_FN bool lobe_mask_used(const SceneView& s, int material) {
        return sharp_kind(s, material) == SK_ROUGH || sharp_layout(s, material).coat;
    }

    // The warps of a block of the directional kernels (128 threads).
    constexpr int EVENT_WARPS = 4;

    // The state of the warp's event that every lane reads: the surface, the prepared law, the mask, the lobes' lines and the scale of their draws.
    struct WarpEvent {
        MetSurface m;
        RoughPrepared law;
        int mask, lobes;
        int lobe_line[3];  // the lobes' lines in the order of their lines, the field-law line last
        int zero_lobes;    // bit l: every draw of the lobe l weighs zero (line_weight_is_zero), no draw of it is weighed or kept
        float3 scale[3];
#ifdef BCU_WALK_COUNTERS
        int zero_draws;  // (the counting build: the draws of the pass whose line weight is zero in every channel)
#endif
    };

    // The facts bits of the draws (per lobe l, channel c): bit 6 l + 2 c a draw of the lobe has a positive weight in c (the law's, with the shading rule), bit 6 l + 2 c + 1
    // one of them lies on the other side of the front normal than the event's own.
    BCU_FN int facts_bit(int lobe, int channel, int other) { return 1 << (6 * lobe + 2 * channel + other); }

    // How many lobes an event of this layout and kind has with the mask: the density lines that are no branch, then the field-law line.
    BCU_FN int lobe_count(const LineLayoutD& layout, int kind, int mask) {
        int lobes = 1;
        for (int i = 0; i < layout.n; ++i) {
            lobes += line_has_density(layout, kind, i) && !line_branch_found(mask, i) ? 1 : 0;
        }
        return lobes;
    }

    // The lobes' lines of an event from its mask: the density lines that are no branch of the mask, then the field-law line (the pass's own rule).
    BCU_FN int lobe_lines_of(const MetSurface& m, int mask, int* line) {
        int lobes = 0;
        for (int i = 0; i <= m.layout.n; ++i) {
            if (i == m.layout.n || (line_has_density(m, i) && !line_branch_found(mask, i))) {
                line[lobes++] = i;
            }
        }
        return lobes;
    }

    // Whether every draw of the line i of the event weighs exactly zero, known before any draw: the field-law line of a rough event (the diffuse base) weighs the law's diffuse
    // part, whose prefix (the base's colour in each channel, the diffuse layer's factor 1 - metallic and 1 - E(wo)) is zero in every channel (a metal, or a base of no colour).
    // Where it is, the draw's weight is zero in every channel (a product with an exact zero, and no density zero or unlisted draw changes the lobe's other numbers).
    BCU_FN bool line_weight_is_zero(const MetSurface& m, const RoughPrepared& law, int i) {
        if (m.lambert || i != m.layout.n || (m.layout.coat && i == m.layout.coat_index)) {
            return false;
        }
        return law.diffuse_prefix[0] == 0.0f && law.diffuse_prefix[1] == 0.0f && law.diffuse_prefix[2] == 0.0f;
    }

    // The bits of the lanes of a group of W (aligned) lanes in a ballot of the whole warp, shifted to the group's first lane.
    template <int W>
    __device__ __forceinline__ unsigned group_ballot(bool p) {
        const unsigned all = __ballot_sync(FULL_WARP, p), first = (threadIdx.x & 31u) / W * W;
        return (all >> first) & (W == 32 ? 0xffffffffu : (1u << W) - 1u);
    }

    // The end of one lobe's sums: whether the lobe is narrow (its lines go on) and its raw weights' sum, kept by the lane of the lobe's number. `most` is the larger count of lobes of
    // the warp's events: the sums are made (all lanes, the collectives) where either has the lobe, and taken in by the one that has it.
    template <int W>
    __device__ __forceinline__ void lobe_finish(const WarpEvent& w, int lobes, int most, int lobe, int K, int lane, LobeSums s, float3 r, int* narrow_mask, float3* raw_of_lane) {
        if (lobe >= most) {
            return;
        }
        const LobeSums total = warp_sum<W>(s);
        r = make3(warp_sum<W>(r.x), warp_sum<W>(r.y), warp_sum<W>(r.z));
        if (lobe < lobes) {
            *narrow_mask |= is_narrow(total, K) ? (1 << w.lobe_line[lobe]) : 0;
            *raw_of_lane = lane == lobe ? r : *raw_of_lane;
        }
    }

    // The lobes of the event from the probe of its branches: `branch_bits` has bit 2 k set where the k-th density line (dens0 the first, the other the second) is a branch (its draws at two
    // numbers are one direction). Writes w.lobes, w.lobe_line, w.mask (the branch part) and w.zero_lobes. (One thread of a group does it; the warp's pass and the thread's pass both call it.)
    __device__ __forceinline__ void lobe_set(WarpEvent& w, int dens0, unsigned branch_bits) {
        const MetSurface& m = w.m;
        int branch_found = 0;
        w.lobes = 0;
        for (int i = 0; i <= m.layout.n; ++i) {
            if (i == m.layout.n) {
                w.lobe_line[w.lobes++] = i;
            } else if (line_has_density(m, i)) {
                const int kk = i == dens0 ? 0 : 1;
                if ((branch_bits >> (2 * kk)) & 1u) {
                    branch_found |= 1 << i;
                } else {
                    w.lobe_line[w.lobes++] = i;
                }
            }
        }
        w.mask = lines_mask(0, branch_found);
        w.zero_lobes = 0;
        for (int l = 0; l < w.lobes; ++l) {
            w.zero_lobes |= line_weight_is_zero(m, w.law, w.lobe_line[l]) ? 1 << l : 0;
        }
    }

    // The first two density lines of the layout (-1: none).
    __device__ __forceinline__ void density_lines(const MetSurface& m, int* dens0, int* dens1) {
        *dens0 = *dens1 = -1;
        for (int i = 0; i < m.layout.n; ++i) {
            if (line_has_density(m, i)) {
                if (*dens0 < 0) {
                    *dens0 = i;
                } else if (*dens1 < 0) {
                    *dens1 = i;
                }
            }
        }
    }

    // One draw of the pass: its facts bits and its share of the lobe's sums (the lobe's number picks the sums). `kept_*` null: the draw is not kept (the thread's pass makes no read).
    // `zero_lane` (the counting build) counts the draws that weigh zero.
    __device__ __forceinline__ void pass_draw(const SceneView& scene, const WarpEvent& w, int lobe, int line, const LobeDraw& d, bool zero, float3 axis, int side, int t, float3* kept_direction,
                                              float3* kept_weight, int* facts, LobeSums& s0, LobeSums& s1, LobeSums& s2, float3& r0, float3& r1, float3& r2, float* zero_lane) {
        const MetSurface& m = w.m;
        LobeSums one{};
        add_draw(&one, d, axis);
        const float3 raw = zero ? make3(0.0f, 0.0f, 0.0f) : lobe_raw_weight(scene, m, line, d), weight = zero ? make3(0.0f, 0.0f, 0.0f) : lobe_line_weight(scene, m, line, d);
        if (!zero && kept_direction != nullptr) {
            kept_direction[t] = d.direction;
            kept_weight[t] = weight;
        }
        const int other = (dot(d.direction, m.front.m) >= 0.0f ? 1 : -1) != side ? 1 : 0;
        if (zero_lane != nullptr) {
            *zero_lane += (weight.x == 0.0f && weight.y == 0.0f && weight.z == 0.0f) ? 1.0f : 0.0f;
        }
        *facts |= (weight.x > 0.0f ? facts_bit(lobe, 0, 0) : 0) | (weight.x > 0.0f && other ? facts_bit(lobe, 0, 1) : 0);
        *facts |= (weight.y > 0.0f ? facts_bit(lobe, 1, 0) : 0) | (weight.y > 0.0f && other ? facts_bit(lobe, 1, 1) : 0);
        *facts |= (weight.z > 0.0f ? facts_bit(lobe, 2, 0) : 0) | (weight.z > 0.0f && other ? facts_bit(lobe, 2, 1) : 0);
        if (lobe == 0) {
            s0.sum += one.sum, s0.weighted_cosine += one.weighted_cosine, s0.count += one.count, r0 = r0 + raw;
        } else if (lobe == 1) {
            s1.sum += one.sum, s1.weighted_cosine += one.weighted_cosine, s1.count += one.count, r1 = r1 + raw;
        } else {
            s2.sum += one.sum, s2.weighted_cosine += one.weighted_cosine, s2.count += one.count, r2 = r2 + raw;
        }
    }

    // The pass of the event of a group of W lanes (w.m and w.law written, then __syncwarp; both events of a warp that holds two make the pass together): `lattice` the cell's draws
    // a side, `K` its direction squares, `axis` the patch's, `lane` the lane's place in the group. Leaves w.mask, w.lobes, w.lobe_line and w.scale (read by the lanes after a
    // __syncwarp) and returns the facts of the draws. `kept_direction` and `kept_weight` (the group's shared memory, a place a draw: lobe * draws + k): where each draw's
    // direction and line weight are kept for the read that follows (kept_draw). One loop makes every draw, there is one copy of lobe_draw: its first round is the probe of the
    // branches (lanes 0 to 3 draw the two fixed numbers of the first two density lines, the lanes of a pair compare them), after which the lobes are known and the rounds that
    // follow make the lobes' draws.
    template <int W = 32>
    __device__ inline int lobe_pass(const SceneView& scene, WarpEvent& w, int lattice, int K, float3 axis, int lane, float3* kept_direction, float3* kept_weight) {
        const MetSurface& m = w.m;
        // Whether each density line is a branch (its draws at two numbers are one direction): lanes 2k and 2k + 1 make the two draws of the k-th density line, the pair compares.
        int dens0, dens1;
        density_lines(m, &dens0, &dens1);
        const int mine = lane < 4 ? ((lane >> 1) == 0 ? dens0 : dens1) : -1;
        const int draws = lattice * lattice, side = m.back ? -1 : 1;
        int lobes = 0, total = 0, limit = 0;
        LobeSums s0{}, s1{}, s2{};
        float3 r0 = make3(0.0f, 0.0f, 0.0f), r1 = r0, r2 = r0;
        int facts = 0;
#ifdef BCU_WALK_COUNTERS
        float zero_lane = 0.0f;
#endif
        bool probing = true;
        for (int base = -W;; base += W) {
            const int t = base + lane;
            int line = mine, lobe = 0, k = 0;
            float2 numbers = (lane & 1) != 0 ? make2(0.8f, 0.2f) : make2(0.3f, 0.7f);
            bool weigh = true, zero = false, active = mine >= 0;
            if (!probing) {
                if (base >= limit) {
                    break;  // (the larger of the two events' counts of draws: the warp's rounds go on together)
                }
                active = t < total;
                lobe = active ? t / draws : 0;
                k = active ? t % draws : 0;
                line = w.lobe_line[lobe];
                zero = ((w.zero_lobes >> lobe) & 1) != 0;
                weigh = !zero;
                numbers = lattice_numbers(k, lattice);
            }
            LobeDraw d{};
            if (active) {
                d = lobe_draw(scene, m, w.law, line, numbers, weigh);
            }
            if (probing) {
                const float other_x = __shfl_xor_sync(FULL_WARP, d.direction.x, 1), other_y = __shfl_xor_sync(FULL_WARP, d.direction.y, 1),
                            other_z = __shfl_xor_sync(FULL_WARP, d.direction.z, 1);
                const bool same = mine >= 0 && (lane & 1) == 0 && d.direction.x == other_x && d.direction.y == other_y && d.direction.z == other_z;
                const unsigned branch_lanes = group_ballot<W>(same);
                if (lane == 0) {
                    lobe_set(w, dens0, branch_lanes);
                }
                __syncwarp();
                lobes = w.lobes;
                total = lobes * draws;
                limit = larger_of_halves<W>(total);
                probing = false;
                continue;
            }
            if (!active) {
                continue;
            }
#ifdef BCU_WALK_COUNTERS
            pass_draw(scene, w, lobe, line, d, zero, axis, side, t, kept_direction, kept_weight, &facts, s0, s1, s2, r0, r1, r2, &zero_lane);
#else
            pass_draw(scene, w, lobe, line, d, zero, axis, side, t, kept_direction, kept_weight, &facts, s0, s1, s2, r0, r1, r2, nullptr);
#endif
        }
#ifdef BCU_WALK_COUNTERS
        const float zero_sum = warp_sum<W>(zero_lane);
        if (lane == 0) {
            w.zero_draws = static_cast<int>(zero_sum);
        }
#endif
        int narrow_mask = 0;
        float3 raw_of_lane = make3(0.0f, 0.0f, 0.0f);
        const int most = larger_of_halves<W>(lobes);
        lobe_finish<W>(w, lobes, most, 0, K, lane, s0, r0, &narrow_mask, &raw_of_lane);
        lobe_finish<W>(w, lobes, most, 1, K, lane, s1, r1, &narrow_mask, &raw_of_lane);
        lobe_finish<W>(w, lobes, most, 2, K, lane, s2, r2, &narrow_mask, &raw_of_lane);
        // The lobes' budgets, one lane a lobe.
        if (lane < lobes) {
            w.scale[lane] = budget_scale(lobe_budget(scene, m, w.lobe_line[lane]), raw_of_lane);
        }
        if (lane == 0) {
            w.mask = lines_mask(narrow_mask, w.mask >> 8);
        }
        __syncwarp();
        return warp_or<W>(facts);
    }

    // The same pass made by one thread (the walk of the last lines, programs/walk.cu): the probe's two draws of each of the first two density lines, then every lobe's draws in turn;
    // the facts and the kept draws are not needed (the reading makes its own pass for the read). Leaves w.mask, w.lobes, w.lobe_line, w.zero_lobes and w.scale as lobe_pass does.
    __device__ inline void lobe_pass_solo(const SceneView& scene, WarpEvent& w, int lattice, int K, float3 axis) {
        const MetSurface& m = w.m;
        int dens0, dens1;
        density_lines(m, &dens0, &dens1);
        unsigned branch_bits = 0;
        for (int k = 0; k < 2; ++k) {
            const int line = k == 0 ? dens0 : dens1;
            if (line >= 0) {
                const LobeDraw a = lobe_draw(scene, m, w.law, line, make2(0.3f, 0.7f), true), b = lobe_draw(scene, m, w.law, line, make2(0.8f, 0.2f), true);
                branch_bits |= (a.direction.x == b.direction.x && a.direction.y == b.direction.y && a.direction.z == b.direction.z) ? 1u << (2 * k) : 0u;
            }
        }
        lobe_set(w, dens0, branch_bits);
        const int draws = lattice * lattice, side = m.back ? -1 : 1, lobes = w.lobes;
        LobeSums s0{}, s1{}, s2{};
        float3 r0 = make3(0.0f, 0.0f, 0.0f), r1 = r0, r2 = r0;
        int facts = 0;
        for (int t = 0; t < lobes * draws; ++t) {
            const int lobe = t / draws, k = t % draws, line = w.lobe_line[lobe];
            const bool zero = ((w.zero_lobes >> lobe) & 1) != 0;
            const LobeDraw d = lobe_draw(scene, m, w.law, line, lattice_numbers(k, lattice), !zero);
            pass_draw(scene, w, lobe, line, d, zero, axis, side, t, nullptr, nullptr, &facts, s0, s1, s2, r0, r1, r2, nullptr);
        }
        int narrow_mask = 0;
        for (int lobe = 0; lobe < lobes; ++lobe) {
            const LobeSums s = lobe == 0 ? s0 : (lobe == 1 ? s1 : s2);
            const float3 r = lobe == 0 ? r0 : (lobe == 1 ? r1 : r2);
            narrow_mask |= is_narrow(s, K) ? (1 << w.lobe_line[lobe]) : 0;
            w.scale[lobe] = budget_scale(lobe_budget(scene, m, w.lobe_line[lobe]), r);
        }
        w.mask = lines_mask(narrow_mask, w.mask >> 8);
    }

    // The two facts the Flight read asks of the wide draws, from the facts of the pass and the lobes' scales (3 floats a lobe; a weight is positive where the draw's and the
    // scale's are): whether any wide draw has a positive weight, and whether one of those lies on the other side. m: the layout and the kind are read.
    BCU_FN void wide_facts(const MetSurface& m, int mask, int facts, const float* scale, bool* positive, bool* other_side) {
        *positive = false;
        *other_side = false;
        int lobe = 0;
        for (int i = 0; i <= m.layout.n; ++i) {
            if (i == m.layout.n || (line_has_density(m, i) && !line_branch_found(mask, i))) {
                if (!line_narrow(mask, i)) {
                    for (int c = 0; c < 3; ++c) {
                        if (scale[3 * lobe + c] > 0.0f) {
                            *positive = *positive || (facts & facts_bit(lobe, c, 0)) != 0;
                            *other_side = *other_side || (facts & facts_bit(lobe, c, 1)) != 0;
                        }
                    }
                }
                ++lobe;
            }
        }
    }

    // The draw t (lobe * draws + k) of the wide lobes the pass kept (lobe_pass), as the read takes it: false for a draw that is not kept. A draw of weight zero adds nothing to the arriving
    // sums and sets no flag of the chart's, the rows' or the response's (chart_read and draw_arrival return at once), so the lobes whose draws all weigh zero are left out, and a
    // narrow lobe's draws are the lines'.
    __device__ __forceinline__ bool kept_draw(const WarpEvent& w, int draws, int t, const float3* kept_direction, const float3* kept_weight, float3* direction, float3* weight) {
        const int lobe = t / draws;
        if (line_narrow(w.mask, w.lobe_line[lobe]) || ((w.zero_lobes >> lobe) & 1) != 0) {
            return false;
        }
        *direction = kept_direction[t];
        *weight = mul3(kept_weight[t], w.scale[lobe]);
        return true;
    }

}  // namespace bcu
