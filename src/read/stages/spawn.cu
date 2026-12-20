// The layout's spawn of the events of a step (reader.cpp Reader::run, the lines of an event's layout): the lamps' connections of its lobes and the lines it lets go on
// (a mirror's or a glass's branches, the straight pass of a partly covered surface, a rough law's branch lobes, the lattice of each narrow lobe): paths of the pool.
// A smooth glass or a mirror is one thread (its code is device/spawn.cuh's, the walk of the last lines runs the same); every other event that can give lines is made in the three
// parts of device/spawn_lines.cuh, each a kernel with a thread to every item: an event, a draw of its lattice, a line (the walk of the last lines runs the three in one thread).
// Nothing here needs what the readers make.
#ifdef BCU_FLOOR_COUNTERS
#define BCU_FLOOR_STATS 1
#endif
#if defined(BCU_FLOOR_COUNTERS) || defined(BCU_FLOOR_VERIFY)
#include <cstdio>
#include <cstring>
#endif
#include "src/read/physics/spawn.cuh"
#include "src/read/physics/spawn_lines.cuh"
#include "src/read/physics/register_caps.cuh"
#include "src/read/physics/stride.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

#ifdef BCU_FLOOR_VERIFY
        __device__ unsigned long long g_floor_verify[4];
#endif

        // One thread a smooth glass or mirror of the step's list: its branches as children of the pool.
        __global__ void spawn_smooth_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ PathPool pool,
                                            const __grid_constant__ DirectionalRead read) {
            for_each_item(read.counts[4], [&](int i) {
                const int q = read.list_smooth[i];
                const SplitRequests none{};
                const Spawning sp = spawning_of(scene, lines, ev, pool, none, q);
                if (sp.events_after < scene.max_events && ev.steps[q] < scene.max_steps_option) {
                    smooth_children(scene, sp, [&](const Child& c) { put_child(sp, c); });
                }
            });
        }

        // Part 1, a thread an event of the step's list of the events that are not smooth and can give lines (items `from` to `from + work.capacity`): the event's surface and law, its
        // branches and the connections to the lamps no line reaches; where it has a slot, a record (device/spawn_lines.cuh) and its places in the lists of the next parts.
        __global__ void BCU_CAP_SPAWN_EVENT spawn_event_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ PathPool pool,
                                           const __grid_constant__ SplitRequests split, const __grid_constant__ DirectionalRead read, const __grid_constant__ Directional prepared,
                                           const __grid_constant__ SpawnWork work, int from) {
            const int n = min(max(read.counts[5] - from, 0), work.capacity);
            for_each_item(n, [&](int i) {
                // (an entry with the bit LAW_PREPARED: the directional read made the event's law, parts 2 and 3 read it where it is)
                const int entry = read.list_warp[from + i], q = entry & ~LAW_PREPARED;
                const bool given = (entry & LAW_PREPARED) != 0;
                const Spawning sp = spawning_of(scene, lines, ev, pool, split, q);
                SharpEvent e;
                RoughPrepared made;
                int mask;
                spawn_event_into(scene, sp, &e, &made, &mask, !given);
                const RoughPrepared& law = given ? prepared.law[q] : made;
                SpawnPlan plan;
                if (!spawn_event_part(scene, sp, e, law, mask, PoolSink{}, &plan)) {
                    return;
                }
                // (a record a lobe that has a slot: one, unless the scene's keys give an event several lobes' lines)
                for (int lobe = 0; lobe < plan.narrow; ++lobe) {
                    int first_j;
                    float first_factor;
                    if (lobe_slots(scene, sp, plan, lobe, &first_j, &first_factor) == 0) {
                        continue;
                    }
                    const int at = atomicAdd(work.counts + SW_RECORDS, 1);
                    SpawnRecord& r = work.record[at];
                    fill_record(scene, sp, &r, e, plan, mask, lobe, q, given ? 1 : 0);
                    if (!given) {
                        r.law = made;
                    }
                    work.draws[static_cast<std::size_t>(plan.side - 1) * work.capacity * work.fan + atomicAdd(work.counts + SW_DRAWS + plan.side - 1, 1)] = at;
                    if (r.connectable != 0) {
                        work.floors[atomicAdd(work.counts + SW_FLOORS, 1)] = at;
                    }
                }
            });
        }

        // The lanes of a group that makes the search of one source (a warp holds 32 / FLOOR_LANES): the frontier of the search is held across them (emitter_density_lower_group).
        constexpr int FLOOR_LANES = 8;

        // Part 1b, a group of FLOOR_LANES lanes a source of the proposal of each record whose slot reads the proposal's floor: the source's bound, taken into the record's least and proof.
        __global__ void spawn_floor_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Events ev, const __grid_constant__ SpawnWork work) {
            constexpr int GROUPS = 32 / FLOOR_LANES;
            const int sources = scene.surface_count;
            const int n = work.counts[SW_FLOORS] * sources;
            const int lane = static_cast<int>(threadIdx.x & 31u), warps = static_cast<int>(gridDim.x * blockDim.x / 32);
            for (int first = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / 32) * GROUPS; first < n; first += warps * GROUPS) {
                const int i = first + lane / FLOOR_LANES;
                const bool valid = i < n;
                SpawnRecord* const r = valid ? &work.record[work.floors[i / sources]] : nullptr;
                const float4 w = valid ? ev.world[r->q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#ifdef BCU_FLOOR_COUNTERS
                const long long t0 = clock64();
#endif
                const float b = source_floor_group<FLOOR_LANES>(scene, valid ? i % sources : 0, make3(w.x, w.y, w.z), valid);
#ifdef BCU_FLOOR_COUNTERS
                if (valid && (lane % FLOOR_LANES) == 0) {
                    const unsigned long long cycles = static_cast<unsigned long long>(clock64() - t0);
                    atomicAdd(&g_floor_stats[0], 1ULL);
                    atomicAdd(&g_floor_stats[4], cycles);
                    atomicMax(&g_floor_stats[5], cycles);
                }
#endif
#ifdef BCU_FLOOR_VERIFY
                // (the verifying build: the thread's search of the same source, in the group's first lane, against the group's)
                if (valid && (lane % FLOOR_LANES) == 0) {
                    float value[DENSITY_HEAP];
                    int node[DENSITY_HEAP];
                    const float a = source_floor(scene, i % sources, make3(w.x, w.y, w.z), value, node);
                    atomicAdd(&g_floor_verify[0], 1ULL);
                    if (__float_as_uint(a) != __float_as_uint(b)) {
                        atomicAdd(&g_floor_verify[1], 1ULL);
                        atomicMax(&g_floor_verify[2], __float_as_uint(fabsf(a - b) / fmaxf(fabsf(a), 1.0e-30f)));
                    }
                }
#endif
                if (valid && (lane % FLOOR_LANES) == 0) {
                    if (!(b > 0.0f) || !isfinite(b)) {
                        atomicOr(&r->unproved, 1);
                    } else {
                        atomicMin(&r->floor_bits, __float_as_uint(b));
                    }
                }
            }
        }

        // Part 2, a thread a draw of the lattices of side `side`: the draws of a record side by side in a group of G lanes of a warp (G the least power of two that holds them, 32 at most;
        // a lane takes the draws t = its index, + G, ...), the raw weights of the lanes added by shuffles in the order of the butterfly (device/spawn_lines.cuh LaneSum), the draw
        // the slot is kept in the record by the lane that made it.
        __global__ void spawn_draw_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Directional prepared, const __grid_constant__ SpawnWork work, int side) {
            const int per = side * side;
            const int G = per <= 1 ? 1 : per <= 2 ? 2 : per <= 4 ? 4 : per <= 8 ? 8 : per <= 16 ? 16 : 32;
            const int groups = blockDim.x / G;
            const int records = work.counts[SW_DRAWS + side - 1];
            const int blocks = (records + groups - 1) / groups;
            for (int block = blockIdx.x; block < blocks; block += gridDim.x) {
                const int k = block * groups + threadIdx.x / G, lane = threadIdx.x % G;
                const bool valid = k < records;
                SpawnRecord* r = valid ? work.record + work.draws[static_cast<std::size_t>(side - 1) * work.capacity * work.fan + k] : nullptr;
                float3 acc = make3(0.0f, 0.0f, 0.0f);
                if (valid) {
                    const RoughPrepared& law = r->prepared != 0 ? prepared.law[r->q] : r->law;
                    for (int t = lane; t < per; t += G) {
                        float3 raw;
                        const LobeDraw d = lattice_draw(scene, r->m, law, r->line, t, side, r->shift, &raw);
                        acc = acc + raw;
                        if (t == r->j % per) {
                            r->kept = d;
                        }
                    }
                }
                for (int o = G / 2; o > 0; o >>= 1) {
                    acc.x += __shfl_xor_sync(0xffffffffu, acc.x, o);
                    acc.y += __shfl_xor_sync(0xffffffffu, acc.y, o);
                    acc.z += __shfl_xor_sync(0xffffffffu, acc.z, o);
                }
                if (valid && lane == 0) {
                    r->raw = acc;
                }
            }
        }

        // Part 3, a thread a record: the slot's line, with its share against the lamps' proposal and its requests, as a child of the pool.
        __global__ void spawn_line_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ PathPool pool,
                                          const __grid_constant__ SplitRequests split, const __grid_constant__ Directional prepared, const __grid_constant__ SpawnWork work) {
            for_each_item(work.counts[SW_RECORDS], [&](int i) {
                // (the record and the law are read whole, in 16-byte pieces, before any field is used: a field read where it lies is one sector of 32 bytes for 4 asked, from a record of
                // hundreds of bytes a lane)
                const SpawnRecord r = work.record[i];
                const Spawning sp = spawning_of(scene, lines, ev, pool, split, r.q);
                const RoughPrepared law = r.prepared != 0 ? prepared.law[r.q] : r.law;
                spawn_line_part(scene, sp, r, law, r.connectable != 0 ? floor_of(scene, r.floor_bits, r.unproved) : 0.0f, PoolSink{});
            });
        }

#ifdef BCU_FLOOR_COUNTERS
        // The floor kernel's launch with the counters and its time (the counting build prints one line a launch: threads, the branch of few emitters, the refinements' spread, cycles).
        void floor_counted(const SceneView& scene, const Events& events, const SpawnWork& work, int chunk, cudaStream_t stream) {
            unsigned long long zero[64] = {};
            cudaStreamSynchronize(stream);
            cudaMemcpyToSymbol(g_floor_stats, zero, sizeof zero);
            int floors = 0;
            cudaMemcpyAsync(&floors, work.counts + SW_FLOORS, sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            const int blocks = step_blocks(static_cast<long long>(FLOOR_LANES) * chunk * scene.surface_count, 128);
            cudaEventRecord(a, stream);
            spawn_floor_kernel<<<blocks, 128, 0, stream>>>(scene, events, work);
            cudaEventRecord(b, stream);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            unsigned long long c[64] = {};
            cudaMemcpyFromSymbol(c, g_floor_stats, sizeof c);
            unsigned long long refinements = 0, longer = 0;
            int least = -1, most = 0;
            for (int k = 0; k <= 48; ++k) {
                refinements += c[8 + k] * static_cast<unsigned long long>(k);
                if (c[8 + k] > 0) {
                    least = least < 0 ? k : least;
                    most = k;
                }
            }
            const unsigned long long searches = c[0] - c[1] - c[2];
            unsigned long long run = 0;
            int median = 0;
            for (int k = 0; k <= 48; ++k) {
                run += c[8 + k];
                if (run * 2 >= searches) {
                    median = k;
                    break;
                }
            }
            std::printf("FLOORSTAT floors %d sources %d threads %lld blocks %d ms %.4f searches %llu few %llu none %llu refinements least %d median %d most %d sum %llu exact %llu cycles sum %llu longest %llu\n", floors, scene.surface_count,
                        static_cast<long long>(floors) * scene.surface_count, blocks, ms, c[0], c[1], c[2], least, median, most, refinements, c[3], c[4], c[5]);
            std::printf("FLOORHIST");
            for (int k = 0; k <= 48; ++k) {
                if (c[8 + k] > 0) {
                    std::printf(" %d:%llu", k, c[8 + k]);
                }
            }
            std::printf("\n");
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            (void)longer;
        }
#endif

    }  // namespace

    void launch_spawn(const SceneView& scene, const Lines& lines, const Events& events, const PathPool& pool, const SplitRequests& split, const DirectionalRead& read, const Directional& prepared,
                      const SpawnWork& work, int bound, cudaStream_t stream) {
        if (scene.smooth_possible) {
            spawn_smooth_kernel<<<step_blocks(bound, 128), 128, 0, stream>>>(scene, lines, events, pool, read);
        }
        if (!scene.warp_spawn_possible) {
            return;
        }
        // The events in batches of the records' room: each batch is the three parts (and the floor between the first and the second) over its events.
        for (int from = 0; from < bound; from += work.capacity) {
            const int chunk = std::min(bound - from, work.capacity);
            cudaMemsetAsync(work.counts, 0, SW_COUNT * sizeof(int), stream);
            spawn_event_kernel<<<step_blocks(chunk, 128), 128, 0, stream>>>(scene, lines, events, pool, split, read, prepared, work, from);
            if (scene.surface_count > 0) {
#ifdef BCU_FLOOR_COUNTERS
                floor_counted(scene, events, work, chunk, stream);
#else
                spawn_floor_kernel<<<step_blocks(static_cast<long long>(FLOOR_LANES) * chunk * scene.surface_count, 128), 128, 0, stream>>>(scene, events, work);
#endif
            }
            for (int side = 1; side <= scene.largest_draw_side; ++side) {
                const int per = side * side, lanes = per <= 1 ? 1 : per <= 2 ? 2 : per <= 4 ? 4 : per <= 8 ? 8 : per <= 16 ? 16 : 32;
                spawn_draw_kernel<<<step_blocks(chunk, 128 / lanes), 128, 0, stream>>>(scene, prepared, work, side);
            }
            spawn_line_kernel<<<step_blocks(chunk, 128), 128, 0, stream>>>(scene, lines, events, pool, split, prepared, work);
        }
#ifdef BCU_FLOOR_VERIFY
        cudaStreamSynchronize(stream);
        unsigned long long v[4] = {};
        cudaMemcpyFromSymbol(v, g_floor_verify, sizeof v);
        const unsigned largest_bits = static_cast<unsigned>(v[2]);
        float largest = 0.0f;
        std::memcpy(&largest, &largest_bits, sizeof largest);
        std::printf("FLOORVERIFY searches %llu differ %llu largest relative difference %.3g\n", v[0], v[1], largest);
#endif
    }

    std::size_t spawn_record_bytes() { return sizeof(SpawnRecord); }

}  // namespace bcu
