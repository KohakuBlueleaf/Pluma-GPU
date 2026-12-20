// What the thread of the walk of the last lines does with the event its line ended at (programs/walk.cu __raygen__tail): the lines the event lets go on are made here,
// by one thread, with the functions the steps' kernels run (smooth_children, spawn_solo, lobe_pass_solo): the first goes on in the thread, the others wait on its stack
// or go to the pool. The event is left in its slot for the reading as the steps leave it. Device only.
#pragma once
#include "src/read/physics/read.cuh"
#include "src/read/physics/spawn_lines.cuh"
#include "src/read/physics/tail_thread.cuh"

namespace bcu {

    // The event of the slot q (its line walked to it): the lattices it owes are counted, its lobes' mask is made where it has lobes (a rough surface or a coat), and the paths it
    // lets go on given to the sink. A rough or coated event whose directional read is still to come is marked (TAIL_ROUGH) so that the reading prepares it.
    template <class Sink>
    __device__ inline void tail_event(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, const SplitRequests& split, int* queue_of, int q, const Sink& sink,
                                      bool skip_rough = false) {
        queue_of[q] = Q_UNSET;  // (the reading classifies it, as it does the events the steps leave)
        if (ev.kind[q] != KIND_EVENT || ev.cell[q] < 0) {
            return;
        }
        const int cell = ev.cell[q], material = scene.piece_mat[scene.piece_first[cell] + ev.piece[q]];
        if (lattice_owed(scene, lines, ev, q)) {
            atomicAdd(pool.count + PP_OWED, 1);
            atomicAdd(pool.count + PP_OWED_ALL, 1);
        }
        const Spawning sp = spawning_of(scene, lines, ev, pool, split, q);
        if (smooth_material(scene, material)) {
#ifdef BCU_TAIL_COUNTERS
            const long long c0 = clock64();
            sink.thread->rec.smooth_events += 1;
#endif
            if (sp.events_after < scene.max_events && ev.steps[q] < scene.max_steps_option) {
                smooth_children(scene, sp, [&](const Child& c) { sink.put(sp, c); });
            }
#ifdef BCU_TAIL_COUNTERS
            sink.note(TS_SPAWN, clock64() - c0);
#endif
            return;
        }
        const bool always = spawn_by_warp_always(scene, material), lobes = lobe_mask_used(scene, material);
        if (!always && !lobes) {
            return;
        }
#ifdef BCU_TAIL_COUNTERS
        sink.thread->rec.rough_events += 1;
        if (skip_rough) {
            if (lobes) {
                ev.rough[q] = TAIL_ROUGH;  // (an empty mask: the reading prepares it as an event with no lobes)
            }
            return;
        }
#endif
        SpawnState state;
        spawn_event_into(scene, sp, &state.e, &state.law, &state.mask);
        if (lobes) {
            // (the steps classify these events before their read: the lobes' mask reads the patch's axis)
#ifdef BCU_TAIL_COUNTERS
            const long long k0 = clock64();
#endif
            Classified c{Q_NONE, ROW_NOT_EVENT, -1};
            const float3 point = make3(ev.point[q].x, ev.point[q].y, ev.point[q].z);
            const bool directional = classify_event(SoloTeam{}, scene, cell, sp.piece, ev.back[q] != 0, point, to_local_direction(sp.placement, sp.along), &c) && c.queue == Q_DIRECTIONAL;
#ifdef BCU_TAIL_COUNTERS
            const long long k1 = clock64();
            sink.note(TS_CLASSIFY, k1 - k0);
#endif
            if (directional) {
                WarpEvent w;
                w.m = state.e.m;
                w.law = state.law;
                const float* pf = scene.patch_f + patch_col::F * (scene.patch_first[cell] + c.patch);
                lobe_pass_solo(scene, w, scene.cell_counts[6 * cell + 2], scene.cell_i[8 * cell + col::CELL_K], make3(pf[patch_col::M], pf[patch_col::M + 1], pf[patch_col::M + 2]));
                state.mask = w.mask;
                ev.rough[q] = w.mask | TAIL_ROUGH;
#ifdef BCU_TAIL_COUNTERS
                sink.note(TS_LOBE, clock64() - k1);
#endif
            }
        }
        if (always || state.mask != 0) {
#ifdef BCU_TAIL_COUNTERS
            const long long s0 = clock64();
#endif
            spawn_solo(scene, sp, state, sink);
#ifdef BCU_TAIL_COUNTERS
            sink.note(TS_SPAWN, clock64() - s0);
#endif
        }
    }

}  // namespace bcu
