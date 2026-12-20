// The kind kernels (definitions in sweep_kinds.cuh), and the kernels that use their helpers.
#include "sweep_kinds.cuh"
#include "sweep_law.cuh"

namespace bolt::resident::sweep {
    // The kernels of sweep_law.cuh.
    __global__ void __launch_bounds__(256) law_events(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const LawScratch& L = *s.law;
        const auto range = s.round->range[SurfaceLaw];
        const int n = range.end - range.begin;
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
            const int i = s.order[range.begin + j];
            const int origin = s.live().origin[i];
            if (j >= L.event_cap) {
                fail(s, origin, Space);
                continue;
            }
            LawEvent& E = L.events[j];
            E.ok = 0;
            E.groups = 0;
            E.slot = i;
            if (!alive(s, origin))
                continue;
            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const auto& pc = av.pieces[m.piece];
            const bool back = m.side < 0;
            // A masked cell draws one Lambert lobe (handle 0) and its first field draw is number 1.
            const bool masked = cell_meta.mask.factor > 0;
            const int lines = masked ? 0 : pc.lines;
            const Vec3 local_d = kept_gpu::local(c, p.d);
            if ((pc.flags & AnswerTables::HOST_MEETING) != 0) {
                fail(s, origin, HostPiece);
                continue;
            }
            if (cell_meta.base < 0) {
                fail(s, origin, Unsupported);
                continue;
            }
            if (lines < 0 || lines >= law::max_lobes || !av.laws.numbers) {
                fail(s, origin, HostLaw);
                continue;
            }
            std::uint64_t w_loc[4] = {std::uint64_t(m.piece), 0, 0, 0};
            law::Event ev{};
            if (masked)
                ev = mask_law(av, m.piece, back, mask_point(pc, m.point), local_d);
            else {
                answer_kernel::pack_surface(pc, m.piece, back, m.point, local_d, false, m.distance, w_loc);
                if (!answer_kernel::law_event(av, m.piece, w_loc, ev)) {
                    fail(s, origin, HostLaw);
                    continue;
                }
            }
            E.event = ev;
            E.program = law::prepare(av.laws, ev, lines);
            for (int l = 0; l <= lines; ++l)
                E.lobe[l] = law::surface_lobe(av.laws, ev, E.program.budget, l, lines);
            using namespace answer_kernel::plain_law;
            const Vec2 b = (pc.flags & AnswerTables::TWO_SIDED)
                               ? Vec2{fixed(w_loc[1] >> 32, 3), fixed(w_loc[1] & 0xffffffffu, 3)}
                               : Vec2{unpack(w_loc[1]), unpack(w_loc[2])};
            E.world_point =
                c.origin + world(c, masked ? mask_point(pc, m.point)
                                           : pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]));
            E.handle = w_loc[0];
            const bool can_record = cell_meta.draws && !p.mixed && p.shared < s.v.cfg.depth;
            const Real raw_share = (can_record && s.v.shares && m.record_piece >= 0)
                                       ? s.v.shares[cell_meta.pieces + m.record_piece]
                                       : Real(0);
            E.share = raw_share > 0.0f ? raw_share : Real(0);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
            std::uint64_t h = mix64(key);
            h = mix64(h ^ answer_kernel::bits_of(m.point.x));
            h = mix64(h ^ answer_kernel::bits_of(m.point.y));
            h = mix64(h ^ answer_kernel::bits_of(m.point.z));
            h = mix64(h ^ answer_kernel::bits_of(local_d.x));
            h = mix64(h ^ answer_kernel::bits_of(local_d.y));
            h = mix64(h ^ answer_kernel::bits_of(local_d.z));
            E.shift = {keyed_uniform(h, 0, 0, 41), keyed_uniform(h, 0, 0, 42)};
            E.lines = lines;
            E.draw0 = masked ? 1 : 0;
            int count = 0;
            for (int l = 0; l <= lines; ++l)
                count += (E.program.branches & (1 << l)) ? 0 : 1;
            const int first = warp_reserve(&L.counts[0], count);
            if (first + count > L.group_cap) {
                atomicExch(&s.round->overflow, 1);
                fail(s, origin, Space);
                continue;
            }
            for (int l = 0, g = first; l <= lines; ++l)
                if (!(E.program.branches & (1 << l)))
                    L.groups[g++] = {j, l, 0, 0, -1, 0, {}, {}};
            E.first_group = first;
            E.groups = count;
            E.ok = 1;
        }
    }

    // Sixteen threads an event: its lobes one after the other, every wide lobe's rows merged in one table, so
    // an event writes one range of triples.
    __global__ void __launch_bounds__(128) law_items(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const LawScratch& L = *s.law;
        constexpr int halves = 128 / 16, slots = law_detail::slots * law::max_lobes;
        __shared__ int key[halves][slots];
        __shared__ float mx[halves][slots], my[halves][slots], mz[halves][slots];
        const int lane16 = threadIdx.x & 15, half = threadIdx.x >> 4;
        const unsigned mask16 = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
        const int leader = threadIdx.x & 16;  // the event's first lane within the warp
        const auto range = s.round->range[SurfaceLaw];
        const int n = min(range.end - range.begin, L.event_cap);
        const int stride = (gridDim.x * blockDim.x) >> 4;
        int* const k_ = key[half];
        float *const x_ = mx[half], *const y_ = my[half], *const z_ = mz[half];
        for (int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 4; j < n; j += stride) {
            const LawEvent& E = L.events[j];
            if (!E.ok)
                continue;
            const int i = E.slot;
            const int origin = s.live().origin[i];
            if (!kind_detail::alive16(s, origin, mask16, lane16))
                continue;
            const Meeting& m = s.meet[i];
            const int cell = s.live().cell[i];
            const Colour carried = s.live().w[i];
            const auto& cell_meta = s.v.cells[cell];
            const auto& av = cell_meta.answer;
            const auto& pc = av.pieces[m.piece];
            const auto& patch = av.patches[m.patch];
            const int lines = E.lines;
            const Real square = PI / static_cast<Real>(av.K * av.K);
            const bool along = dot(patch.m, patch.m) > 0.0f;
            const Real scale = E.share > 0.0f ? (1.0f - E.share) : Real(1);
            for (int q = lane16; q < slots; q += 16) {
                k_[q] = -1;
                x_[q] = y_[q] = z_[q] = 0.0f;
            }
            __syncwarp(mask16);
            Colour local_sum{}, local_taken{};
            int wide_group = -1;
            bool failed = false;
            for (int gi = 0; gi < E.groups && !failed; ++gi) {
                const int g = E.first_group + gi;
                LawGroup& G = L.groups[g];
                const int lobe = G.lobe;
                Colour raw{};
                law::Draw dk =
                    law::surface_line(av.laws, E.event, E.program.prep, lobe, lines, av.laws.numbers[lane16], &raw);
                const Colour sum_raw{kind_detail::sum16(mask16, raw.x), kind_detail::sum16(mask16, raw.y),
                                     kind_detail::sum16(mask16, raw.z)};
                const Real dp = dk.density > 0.0f ? dk.density : Real(0);
                const Real p_sum = kind_detail::sum16(mask16, dp);
                const Real c_sum = kind_detail::sum16(
                    mask16, dp > 0.0f ? dp * (along ? fabsf(dot(dk.direction, patch.m)) : Real(1)) : Real(0));
                const int cnt = kind_detail::sum16_int(mask16, dp > 0.0f ? 1 : 0);
                const Real projected =
                    (cnt && p_sum > 0.0f) ? (static_cast<Real>(cnt) / p_sum) * (c_sum / p_sum) : Real(0);
                // One decision a lobe: the butterfly sums may differ in the last bit between lanes.
                const int narrow_lobe = __shfl_sync(mask16, int(projected > 0.0f && projected < square), leader);
                if (narrow_lobe) {
                    // A narrow lobe: its children are the shifted lattice's draws, stored weights.
                    const Vec2 u{(lane16 % law::lattice + E.shift.x) / law::lattice,
                                 (lane16 / law::lattice + E.shift.y) / law::lattice};
                    bool retry = false;
                    Colour nraw{};
                    law::Draw dn = law::surface_line(av.laws, E.event, E.program.prep, lobe, lines,
                                                     number(E.event, lobe, lines, u, retry), &nraw);
                    const int retries = kind_detail::sum16_int(mask16, retry ? 1 : 0);
                    const Colour ntotal{kind_detail::sum16(mask16, nraw.x), kind_detail::sum16(mask16, nraw.y),
                                        kind_detail::sum16(mask16, nraw.z)};
                    dn.weight = dn.weight * law_detail::scale_of(E.lobe[lobe], ntotal);
                    int block = 0;
                    if (!lane16)
                        block = atomicAdd(&L.counts[1], 1);
                    block = __shfl_sync(mask16, block, leader);
                    if (block >= L.narrow_cap) {
                        if (!lane16) {
                            atomicExch(&s.round->overflow, 1);
                            fail(s, origin, Space);
                        }
                        failed = true;
                        break;
                    }
                    L.narrow[size_t(block) * law::draws + lane16] = {dn.direction, dn.weight};
                    if (!lane16) {
                        G.narrow = 1;
                        G.retry = retries > 0;
                        G.first = block;
                    }
                    continue;
                }
                // A wide lobe: stored weights to the tents, into the event's table.
                if (wide_group < 0)
                    wide_group = g;
                dk.weight = dk.weight * law_detail::scale_of(E.lobe[lobe], sum_raw);
                int idx[4];
                Colour w[4];
                bool bad = false;
                law_detail::receivers(av, cell_meta, pc, m.piece, m.side, m.patch, m.point, carried, dk, idx, w, bad);
                if (kind_detail::sum16_int(mask16, bad ? 1 : 0)) {
                    if (!lane16)
                        fail(s, origin, Space);
                    failed = true;
                    break;
                }
                for (int q = 0; q < 4; ++q) {
                    if (idx[q] < 0)
                        continue;
                    const Colour sw = scale * w[q];
                    local_sum = local_sum + sw;
                    if (E.share > 0.0f)
                        local_taken = local_taken + E.share * w[q];
                    // At most 64 receivers a lobe and three lobes: a free slot always exists.
                    unsigned at = (unsigned(idx[q]) * 2654435761u) % unsigned(slots);
                    for (;;) {
                        const int old = atomicCAS(&k_[at], -1, idx[q]);
                        if (old == -1 || old == idx[q])
                            break;
                        at = at + 1u == unsigned(slots) ? 0u : at + 1u;
                    }
                    atomicAdd(&x_[at], sw.x);
                    atomicAdd(&y_[at], sw.y);
                    atomicAdd(&z_[at], sw.z);
                }
                __syncwarp(mask16);
            }
            if (failed || wide_group < 0) {
                __syncwarp(mask16);
                continue;
            }
            __syncwarp(mask16);
            int mine = 0;
            for (int q = lane16; q < slots; q += 16)
                mine += k_[q] >= 0 ? 1 : 0;
            int merged = 0;
            const int offset = kind_detail::exscan16_int(mask16, lane16, mine, merged);
            int base = 0;
            if (!lane16 && merged)
                base = reserve(s, origin, merged);
            base = __shfl_sync(mask16, base, leader);
            if (merged && base < 0) {
                __syncwarp(mask16);
                continue;
            }
            for (int q = lane16, at = base + offset; q < slots; q += 16)
                if (k_[q] >= 0)
                    put_triple(s, at++, origin, Row, k_[q], Colour{x_[q], y_[q], z_[q]});
            const Colour gsum{kind_detail::sum16(mask16, local_sum.x), kind_detail::sum16(mask16, local_sum.y),
                              kind_detail::sum16(mask16, local_sum.z)};
            const Colour gtaken{kind_detail::sum16(mask16, local_taken.x), kind_detail::sum16(mask16, local_taken.y),
                                kind_detail::sum16(mask16, local_taken.z)};
            if (!lane16) {
                // The event's one range and sums sit on its first wide group.
                LawGroup& G = L.groups[wide_group];
                G.first = base;
                G.count = merged;
                G.sum = gsum;
                G.taken = gtaken;
            }
            __syncwarp(mask16);
        }
    }

    __global__ void __launch_bounds__(256) law_finish(Sweep s) {
        if (s.round->n < s.warp_below)
            return;
        const LawScratch& L = *s.law;
        const auto range = s.round->range[SurfaceLaw];
        const int n = min(range.end - range.begin, L.event_cap);
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
            const LawEvent& E = L.events[j];
            if (!E.ok)
                continue;
            const int i = E.slot;
            const int origin = s.live().origin[i];
            if (!alive(s, origin))
                continue;
            const Packet p = s.live().get(i);
            const Meeting& m = s.meet[i];
            const auto& cell_meta = s.v.cells[p.cell];
            const auto& av = cell_meta.answer;
            const auto& c = s.v.geo.cells[p.cell];
            const Vec3 local_d = kept_gpu::local(c, p.d);
            const std::uint64_t key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
            const int lines = E.lines, branches = E.program.branches;
            std::uint32_t narrow = 0;
            int narrow_count = 0, rows = 0;
            bool narrow_retry = false;
            Colour sum{}, taken{};
            for (int k = 0; k < E.groups; ++k) {
                const LawGroup& G = L.groups[E.first_group + k];
                if (G.narrow) {
                    narrow |= 1u << G.lobe;
                    ++narrow_count;
                    narrow_retry |= G.retry != 0;
                } else {
                    rows += G.count;
                    sum = sum + G.sum;
                    taken = taken + G.taken;
                }
            }
            if (narrow && E.draw0) {
                // mask_query refuses a narrow lobe: the host's piece.
                fail(s, origin, HostPiece);
                continue;
            }
            const bool row = rows > 0;
            const bool can_record = cell_meta.draws && !p.mixed && p.shared < s.v.cfg.depth;
            if (can_record && !s.v.shares && row && m.record_piece >= 0 &&
                !event(s, origin, Event{p.cell, m.record_piece, m.record_st, p.w}))
                continue;
            const int split_count = __popc(branches);
            const int a_lines = E.draw0 + split_count + narrow_count * law::draws;
            const Real share = E.share;
            Colour carried_out{};
            if (cell_meta.draws && (a_lines > 0 || !row || share > 0.0f)) {
                // Split branches: one keyed draw each.
                LawChild split[law::max_lobes];
                int split_draw[law::max_lobes], scount = 0, draw = E.draw0;
                bool retry = false;
                for (int lobe = 0; lobe < lines; ++lobe)
                    if (branches & (1 << lobe)) {
                        Colour raw{};
                        const Vec2 u{keyed_uniform(s.v.cfg.stream, 0, key, 100 + 2 * draw),
                                     keyed_uniform(s.v.cfg.stream, 0, key, 101 + 2 * draw)};
                        const law::Draw d = law::surface_line(av.laws, E.event, E.program.prep, lobe, lines,
                                                              number(E.event, lobe, lines, u, retry), &raw);
                        if (peak(p.w * d.weight) > 0.0f) {
                            split[scount] = {d.direction, d.weight};
                            split_draw[scount++] = draw;
                        }
                        ++draw;
                    }
                int reason = retry ? Lattice : Done;
                // At most one wide draw, only when the event wrote no row or a continuation line takes a share.
                bool wide_valid = false, restore = false;
                LawChild wide{};
                if (reason == Done && (!row || share > 0.0f)) {
                    unsigned wide_mask = 0;
                    int wn = 0;
                    for (int lobe = 0; lobe <= lines; ++lobe)
                        if (!((branches | int(narrow)) & (1 << lobe))) {
                            wide_mask |= 1u << lobe;
                            ++wn;
                        }
                    if (wn > 1 && (wide_mask & (1u << lines)) && !(peak(E.lobe[lines]) > 0.0f)) {
                        wide_mask &= ~(1u << lines);
                        --wn;
                    }
                    restore = !wn && share > 0.0f;
                    if (wn > 0) {
                        if (wn > 1 && !(share > 0.0f))
                            reason = Wide;
                        else {
                            const Real x = keyed_uniform(s.v.cfg.stream, 0, key, 100 + 2 * a_lines) * wn;
                            const int k = int(x) < wn ? int(x) : wn - 1;
                            const int wk = kind_detail::kth_set_bit(wide_mask, k);
                            const Vec2 u{x - k, keyed_uniform(s.v.cfg.stream, 0, key, 101 + 2 * a_lines)};
                            Colour raw{};
                            bool wretry = false;
                            const law::Draw item = law::surface_line(av.laws, E.event, E.program.prep, wk, lines,
                                                                     number(E.event, wk, lines, u, wretry), &raw);
                            if (wretry)
                                reason = WideTrig;
                            else {
                                restore = share > 0.0f && !(peak(p.w * item.weight) > 0.0f);
                                if (restore && wn > 1 && item.density > 0.0f)
                                    reason = Shared;
                                else if (peak(p.w * item.weight) > 0.0f) {
                                    wide = {item.direction, item.weight};
                                    wide_valid = true;
                                }
                            }
                        }
                    }
                }
                if (reason == Done && narrow_retry)
                    reason = Lattice;
                if (reason != Done) {
                    fail(s, origin, reason);
                    continue;
                }
                if (restore && row) {
                    if (!law_detail::restore(s, origin, E, m, cell_meta, p.w, narrow))
                        continue;
                    sum = sum + taken;
                }
                // The children in draw order: split, narrow lattices by lobe, wide. Their peaks choose the
                // heavy one (the first largest) or, under `one`, the single child the roulette picks.
                auto wide_peak = [&] { return peak(share > 0.0f ? taken : p.w * wide.weight); };
                Real total = 0.0f, best = -1.0f;
                int count = 0, heavy = 0;
                auto see = [&](Real pk) {
                    total += pk;
                    if (pk > best) {
                        best = pk;
                        heavy = count;
                    }
                    ++count;
                };
                for (int k = 0; k < scount; ++k)
                    see(peak(p.w * split[k].weight));
                for (int k = 0; k < E.groups; ++k) {
                    const LawGroup& G = L.groups[E.first_group + k];
                    if (!G.narrow)
                        continue;
                    for (int q = 0; q < law::draws; ++q) {
                        const Real pk = peak(p.w * L.narrow[size_t(G.first) * law::draws + q].weight);
                        if (pk > 0.0f)
                            see(pk);
                    }
                }
                if (wide_valid)
                    see(wide_peak());
                int pick = -1;
                if (count > 1 && p.one) {
                    Real u = total * keyed_uniform(s.v.cfg.stream, 0, key, 98);
                    int ord = 0;
                    auto step = [&](Real pk) {
                        if (pick >= 0)
                            return;
                        if (ord + 1 == count || u < pk)
                            pick = ord;
                        else
                            u -= pk;
                        ++ord;
                    };
                    for (int k = 0; k < scount; ++k)
                        step(peak(p.w * split[k].weight));
                    for (int k = 0; k < E.groups; ++k) {
                        const LawGroup& G = L.groups[E.first_group + k];
                        if (!G.narrow)
                            continue;
                        for (int q = 0; q < law::draws; ++q) {
                            const Real pk = peak(p.w * L.narrow[size_t(G.first) * law::draws + q].weight);
                            if (pk > 0.0f)
                                step(pk);
                        }
                    }
                    if (wide_valid)
                        step(wide_peak());
                }
                int ord = 0;
                auto put = [&](const LawChild& d, int draw_i) {
                    const int me = ord++;
                    if (pick >= 0 && me != pick)
                        return;
                    Packet ch = kind_detail::make_child_packet(p, c, E.world_point, local_d, key, E.handle, a_lines,
                                                               draw_i, d.direction, p.w * d.weight, share, taken);
                    if (pick >= 0) {
                        const Real opk = peak(ch.w);
                        ch.w = opk > 0.0f ? (total / opk) * ch.w : Colour{};
                    } else if (count > 1)
                        ch.one = me != heavy;
                    carried_out = carried_out + ch.w;
                    push_child(s, ch, origin);
                };
                for (int k = 0; k < scount; ++k)
                    put(split[k], split_draw[k]);
                int draw_base = E.draw0 + split_count;
                for (int k = 0; k < E.groups; ++k) {
                    const LawGroup& G = L.groups[E.first_group + k];
                    if (!G.narrow)
                        continue;
                    for (int q = 0; q < law::draws; ++q) {
                        const LawChild& d = L.narrow[size_t(G.first) * law::draws + q];
                        if (peak(p.w * d.weight) > 0.0f)
                            put(d, draw_base + q);
                    }
                    draw_base += law::draws;
                }
                if (wide_valid)
                    put(wide, a_lines);
                if (!alive(s, origin))
                    continue;
            }
            add(&s.origins[origin].absorbed, p.w - sum - carried_out);
        }
    }
}  // namespace bolt::resident::sweep
