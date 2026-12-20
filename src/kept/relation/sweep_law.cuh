#pragma once
// SurfaceLaw of the fat rounds as a flat map over (event, lobe, lattice number):
//  law_events: one thread an event prepares it (the law program, the lobe budgets) and reserves its groups,
//              one (event, non-split lobe) each, contiguous by event;
//  law_items:  one thread an item, sixteen threads an event taking its lobes in turn: each lobe's draws, its
//              narrow test, and either the stored weights of its rows (all wide lobes merged in one table, one
//              range of triples an event) or its lattice children;
//  law_finish: one thread an event: the survey event, the split and wide draws, the choice among children,
//              the pushes and the absorbed sum.
// The law is reached only through the unified program (law::prepare, law::surface_line, law::surface_lobe).
#include "sweep_kind_launch.cuh"

namespace bolt::resident::sweep {
    struct LawEvent {
        law::Event event;
        law::Program program;
        Colour lobe[law::max_lobes];  // surface_lobe of each lobe
        Vec3 world_point;
        std::uint64_t handle;
        Real share;  // the event share taken by a continuation line (0 when none)
        Vec2 shift;  // the narrow lattice's shift
        int slot, lines, draw0, first_group, groups, ok;
    };
    struct LawGroup {
        int event, lobe;
        int narrow, retry;  // a narrow lobe; one of its lattice draws met a rounding midpoint
        int first, count;   // wide: its row triples; narrow: first = its block of law::draws children
        Colour sum, taken;
    };
    struct LawChild {
        Vec3 direction;
        Colour weight;
    };
    struct LawScratch {
        LawEvent* events;
        LawGroup* groups;
        LawChild* narrow;
        int* counts;  // [0] groups, [1] narrow blocks of the round
        int event_cap, group_cap, narrow_cap;
    };

    namespace law_detail {
        constexpr int slots = 4 * law::draws;  // a group's receivers: at most four tents an item

        // The receivers of one wide draw: the tents of the leaving state it lands in (law_state when uniform
        // or untented). Returns the count; bad is set for a receiver beyond 2^30.
        __device__ inline int receivers(const answer_kernel::View& av, const Meta& cell_meta,
                                        const AnswerTables::Piece& pc, int piece, int side, int patch_idx,
                                        Vec3 hit_point, Colour carried, const law::Draw& dk, int (&idx)[4],
                                        Colour (&w)[4], bool& bad) {
            int count = 0;
            for (int k = 0; k < 4; ++k)
                idx[k] = -1;
            if (!law::positive(dk.weight))
                return 0;
            const Vec3 d = dk.direction;
            const int dside = dot(d, pc.frame.m) >= 0.0f ? 1 : -1;
            const int q_idx = dside == side ? patch_idx : answer_kernel::find_patch(av, piece, dside, hit_point, -1);
            if (q_idx < 0)
                return 0;
            const auto& qpatch = av.patches[q_idx];
            const int first = qpatch.leaving_first;
            const Colour weight = dk.weight * carried;
            if (qpatch.uniform || !av.laws.tent) {
                const int st = answer_kernel::law_state(av, qpatch, first, d);
                if (st >= 0) {
                    const int recv = cell_meta.base + st;
                    if (unsigned(recv) >= (1u << 30))
                        bad = true;
                    else {
                        idx[0] = recv;
                        w[0] = weight;
                        count = 1;
                    }
                }
            } else if (dot(d, qpatch.m) > 0.0f) {
                const Vec2 sq = answer_kernel::law_square(av, qpatch, d);
                const answer_kernel::Tent u(sq.x, av.K), t(sq.y, av.K);
                for (int bb = 0; bb < 2; ++bb)
                    for (int aa = 0; aa < 2; ++aa) {
                        const Real tw = u.w[aa] * t.w[bb];
                        if (tw > 0.0f) {
                            const int recv = cell_meta.base + first + u.i[aa] + av.K * t.i[bb];
                            if (unsigned(recv) >= (1u << 30))
                                bad = true;
                            else {
                                idx[aa + 2 * bb] = recv;
                                w[aa + 2 * bb] = tw * weight;
                                ++count;
                            }
                        }
                    }
            }
            return count;
        }
        __device__ inline Colour scale_of(Colour budget, Colour total) {
            return {budget.x > 0.0f && total.x > 0.0f ? budget.x / total.x : Real(0),
                    budget.y > 0.0f && total.y > 0.0f ? budget.y / total.y : Real(0),
                    budget.z > 0.0f && total.z > 0.0f ? budget.z / total.z : Real(0)};
        }
        // The rows withdrawn at a shared event whose wide draw carried nothing: share x the stored weights of
        // every wide lobe, given back (rare; one thread).
        __device__ inline bool restore(const Sweep& s, int origin, const LawEvent& E, const Meeting& m,
                                       const Meta& cell_meta, Colour carried, std::uint32_t narrow) {
            const auto& av = cell_meta.answer;
            const auto& pc = av.pieces[m.piece];
            for (int lobe = 0; lobe <= E.lines; ++lobe) {
                if ((E.program.branches | int(narrow)) & (1 << lobe))
                    continue;
                Colour total{};
                for (int k = 0; k < law::draws; ++k) {
                    Colour raw{};
                    law::surface_line(av.laws, E.event, E.program.prep, lobe, E.lines, av.laws.numbers[k], &raw);
                    total = total + raw;
                }
                const Colour sc = scale_of(E.lobe[lobe], total);
                for (int k = 0; k < law::draws; ++k) {
                    Colour raw{};
                    law::Draw dk =
                        law::surface_line(av.laws, E.event, E.program.prep, lobe, E.lines, av.laws.numbers[k], &raw);
                    dk.weight = dk.weight * sc;
                    int idx[4];
                    Colour w[4];
                    bool bad = false;
                    receivers(av, cell_meta, pc, m.piece, m.side, m.patch, m.point, carried, dk, idx, w, bad);
                    if (bad) {
                        fail(s, origin, Space);
                        return false;
                    }
                    for (int q = 0; q < 4; ++q)
                        if (idx[q] >= 0 && !emit(s, origin, Row, idx[q], E.share * w[q]))
                            return false;
                }
            }
            return true;
        }
    }  // namespace law_detail

}  // namespace bolt::resident::sweep
