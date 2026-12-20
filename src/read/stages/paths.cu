// The paths of the read (backend/read/reader.cpp run): after the slots of lines are read, their value joins the pixel (weight and share), and the events
// that let lines go on give the next paths: the branches of a mirror, a glass, a partly covered surface. The paths wait in the pool.
#include "src/read/physics/camera_line.cuh"
#include "src/read/physics/first_hits.cuh"
#include "src/read/physics/hit_event.cuh"
#include "src/read/physics/kept.cuh"
#include "src/read/physics/cell.cuh"
#include "src/read/physics/path.cuh"
#include "src/read/physics/connect.cuh"
#include "src/read/physics/lobes.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/response.cuh"
#include "src/read/physics/register_caps.cuh"
#include "src/read/physics/stride.cuh"
#include "src/read/physics/sharp.cuh"
#include "src/read/physics/spawn.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // The picture value of the lines joins their pixels: share * weight * value (the value is of weight 1).
        __global__ void scatter_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Picture picture, const __grid_constant__ Targets targets, float observed) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q >= lines.wave[W_FILLED]) {
                return;
            }
            const float4 v = picture.value[q], w = lines.weight[q];
            const float s = lines.share[q];
            const int set = lines.rep[q] % lines.sets;
            float4* const pixels = targets.pixels[set];
            float4* const continuation = targets.continuation[set];
            float4* out = pixels + lines.pixel[q];
            atomicAdd(&out->x, s * w.x * v.x);
            atomicAdd(&out->y, s * w.y * v.y);
            atomicAdd(&out->z, s * w.z * v.z);
            const float4 x = lines.extra[q];
            atomicAdd(&out->x, x.x);
            atomicAdd(&out->y, x.y);
            atomicAdd(&out->z, x.z);
            // The broad row a ray-only line of the Flight reader observes joins its sample's continuation (observe_broad = g x g, the share and the weight).
            const float4 b = picture.broad[q];
            if (continuation != nullptr && (b.x != 0.0f || b.y != 0.0f || b.z != 0.0f)) {
                float4* c = continuation + lines.pixel[q];
                atomicAdd(&c->x, observed * s * w.x * b.x);
                atomicAdd(&c->y, observed * s * w.y * b.y);
                atomicAdd(&c->z, observed * s * w.z * b.z);
            }
        }

        // What the lamp connections of the lobes' lines let through joins their event's line, to be scattered with it.
        __global__ void split_apply_kernel(const __grid_constant__ Lines lines, const __grid_constant__ SplitRequests split) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= min(*split.count, split.capacity)) {
                return;
            }
            const float r = split.segments.result[i];
            if (!(r > 0.0f)) {
                return;
            }
            const float4 c = split.contribution[i];
            float4* out = lines.extra + split.line[i];
            atomicAdd(&out->x, r * c.x);
            atomicAdd(&out->y, r * c.y);
            atomicAdd(&out->z, r * c.z);
        }

        // A repetition's pixels join the sum of the repetitions.
        __global__ void add_kernel(float4* sum, const float4* other, int count) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < count) {
                const float4 a = sum[i], b = other[i];
                sum[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w);
            }
        }

        // The lines of the step's slots (the next `step` of them from `at`): the camera's first (a line each of the next pixels in the camera's list, FirstHits::order, a path each of weight 1,
        // share 1, nothing met before), then the paths taken from the pool.
        __global__ void start_kernel(const __grid_constant__ SceneView scene, int width, int height, std::uint64_t stream, int max_steps, const __grid_constant__ FirstHits first,
                                     const __grid_constant__ PathPool pool, const __grid_constant__ Lines lines, const __grid_constant__ Events events) {
            for_each_item(lines.wave[W_STEP], [&](int i) {
                const int q = lines.wave[W_AT] + i;
                if (i < lines.wave[W_CAMERA]) {
                    camera_line_make(scene, width, height, stream, lines, q, first.order[lines.wave[W_FIRST] + i]);
                    // Its first event is the first hit of its pixel (no line is walked for it).
                    const int pixel = lines.pixel[q];
                    const float4 o = lines.origin[q], d = lines.direction[q];
                    event_at_hit(scene, lines, events, q, make3(o.x, o.y, o.z), make3(d.x, d.y, d.z), first.row[pixel], first.distance[pixel], max_steps);
                    return;
                }
                // (the step's paths: those of the first stack, then those of the second)
                const int j = i - lines.wave[W_CAMERA];
                const Packet p = j < lines.wave[W_P0] ? pool.packet[lines.wave[W_FROM] + j] : pool.packet[pool.capacity - 1 - (lines.wave[W_FROM1] + j - lines.wave[W_P0])];
                start_line_from(lines, q, p);
            });
        }

        // A path of the pool (put_child) from the numbers of its line.
        __device__ void put_path(const Spawning& sp, std::uint64_t key, float3 direction_world, float3 weight, int flags, int pushes, float share, float hit_share, float gain) {
            put_child(sp, Child{direction_world, weight, key, flags, pushes, share, hit_share, gain});
        }

        // The rank lattice's stride (reader.cpp rank_stride).
        BCU_FN int rank_stride(int g) { return g == 2 ? 3 : (g == 4 ? 3 : (g == 8 ? 27 : (g == 16 ? 27 : g + 1))); }

        // The field-law line of the event (the line after the branches and the narrow lattices) at the numbers u: what a camera event's lattice of lines
        // carries on, one of the wide lobes drawn by the first number (formula_cell.cpp rays.line). False: the line has no weight (a mirror, a glass).
        __device__ bool field_law_line(const SceneView& scene, const Spawning& sp, const SharpEvent& e, const RoughPrepared& law, int mask, float2 u,
                                       float3* direction, float3* weight) {
            const MetSurface& m = e.m;
            if (e.kind != SK_LAMBERT && e.kind != SK_ROUGH) {
                return false;
            }
            const WideSet wide = wide_set(scene, m, mask);
            const int nd = wide.count;
            if (nd == 0) {
                return false;
            }
            const float x = u.x * static_cast<float>(nd);
            const int t = min(nd - 1, static_cast<int>(x));
            const int line = wide.line[t];
            const LobeDraw d = lobe_draw(scene, m, law, line, nd > 1 ? make2(x - static_cast<float>(t), u.y) : u);
            *direction = d.direction;
            if (nd > 1 && d.density > 0.0f) {
                // The line stands for the whole wide response: its weight is that response over the density of the mixture there, the mean of the wide
                // lobes' densities.
                const LobeKernel k = wide_kernel(scene, m, law, wide, d.direction);
                *weight = k.density > 0.0f ? (1.0f / k.density) * k.value : make3(0.0f, 0.0f, 0.0f);
                return true;
            }
            *weight = static_cast<float>(nd) * lobe_line_weight(scene, m, line, d);
            return true;
        }

        // The value of the slots' lines before the scatter: the row where it is read (a camera event reads its row only where the weight is not pushed
        // through it), the emission the event gives where the line counts it, nothing for the sky the line's connection already took.
        __global__ void value_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture, int from) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q < from || q >= lines.wave[W_FILLED]) {
                return;
            }
            const int flags = lines.flags[q];
            float4 v = picture.value[q];
            const bool ray_only = (flags & PF_RAY_ONLY) != 0;
            // A camera event that pushes its weight through lines reads no row, but the Flight reader's complement row, where the event is ready.
            if (scene.reader_push > 0 && (flags & PF_READER) == 0 && ev.ready[q] == 0 && ev.kind[q] == KIND_EVENT) {
                v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            float4 broad = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const auto is_source = [&](int c) {
                for (int k = 0; k < scene.connector_count; ++k) {
                    if (scene.connector_sources[k] == c) {
                        return true;
                    }
                }
                return false;
            };
            const int kind = ev.kind[q];
            if (kind == KIND_EVENT) {
                const int cell = ev.cell[q];
                // A ray-only line reads no row: the row it meets is observed for the calibration, never added to the pixel.
                if (ray_only) {
                    if ((flags & PF_OBSERVE) != 0) {
                        broad = v;
                    }
                    v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                const float* mf = scene.material_f + material_col::F * scene.piece_mat[scene.piece_first[cell] + ev.piece[q]] + material_col::EMITTED;
                if (mf[0] > 0.0f || mf[1] > 0.0f || mf[2] > 0.0f) {
                    const bool counted = !((flags & PF_CONNECTED) != 0 && is_source(cell));
                    // (a ray-only line's event takes the emission by the classical rule: no check of the map's)
                    const bool taken = !ray_only && (flags & PF_MAPPED_TAKEN) != 0 && source_mapped(scene, cell);
                    if (counted && !taken) {
                        // A line of a narrow lobe takes its share of the emission of a surface source it meets (the rest is the lamps' connection).
                        float hit = 1.0f;
                        if (lines.hit_share[q] != 1.0f) {
                            for (int k = 0; k < scene.surface_count; ++k) {
                                if (scene.surface_sources[k] == cell) {
                                    hit = lines.hit_share[q];
                                }
                            }
                        }
                        v = make_float4(v.x + hit * mf[0], v.y + hit * mf[1], v.z + hit * mf[2], v.w);
                    }
                }
            } else if (kind == KIND_EMPTY_SPACE) {
                const bool counted = !((flags & PF_CONNECTED) != 0 && is_source(scene.empty_cell));
                const bool taken = (flags & PF_MAPPED_TAKEN) != 0 && source_mapped(scene, scene.empty_cell);
                if (!counted || taken) {
                    v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            picture.broad[q] = broad;
            picture.value[q] = v;
        }

        // The first repetition of a repeated read keeps the row of each camera line's first event that is ready (before the value is made of it): what a later repetition takes.
        __global__ void keep_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture, const __grid_constant__ Kept kept, int from) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q < from || q >= lines.wave[W_FILLED] || lines.rep[q] != 0 || !keepable_line(lines, q) || ev.kind[q] != KIND_EVENT || ev.ready[q] == 0) {
                return;
            }
            const float4 v = picture.value[q];
            const int pixel = lines.pixel[q];
            kept.field[pixel] = make_float4(v.x, v.y, v.z, __int_as_float(ev.ready[q]));
            kept.chart[pixel] = ev.chart[q];
        }

        // The calibration's sample of the pixel (a camera line's first event that is ready, share 1, weight 1; reader.cpp `primary`): its cell, chart,
        // point, area weight and the complement row (what the pixel's value holds of the first flight's complement). Runs before the direct term joins the value.
        __global__ void sample_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture, const __grid_constant__ Samples samples, float3 eye, float3 forward, int from) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q < from || q >= lines.wave[W_FILLED] || lines.mode[q] != LINE_CAMERA || ev.kind[q] != KIND_EVENT || ev.ready[q] == 0 || (lines.flags[q] & PF_READER) != 0 || lines.events[q] != 0 || ev.chart[q] < 0 ||
                scene.flight_no_turns != 0) {
                return;
            }
            const float4 w = lines.weight[q];
            if (lines.share[q] != 1.0f || w.x != 1.0f || w.y != 1.0f || w.z != 1.0f) {
                return;
            }
            const int cell = ev.cell[q];
            const int prow = scene.piece_first[cell] + ev.piece[q];
            const float* fr = scene.piece_frame + 9 * prow;
            const Placement placement = load_placement(scene, cell);
            const float3 normal = to_world_direction(placement, make3(fr[6], fr[7], fr[8]));
            const float4 xw = ev.world[q];
            const float3 x = make3(xw.x - eye.x, xw.y - eye.y, xw.z - eye.z);
            const float squared = dot(x, x), f = dot(x, forward), n = fabsf(dot(x, normal));
            // The area weight of the sample (transport.cpp area): the camera's step squared cancels on a single pinhole lattice.
            const float area = (!(n > scene.spatial_min_cosine * sqrtf(squared)) || !(f > 0.0f)) ? 0.0f : f * f * f / n;
            const int pixel = lines.pixel[q];
            const float4 p = ev.point[q], v = picture.value[q];
            const SampleSet& set = samples.set[lines.rep[q] % lines.sets];
            set.cell[pixel] = cell;
            set.chart[pixel] = ev.chart[q];
            set.local[pixel] = make_float4(p.x, p.y, p.z, area);
            set.field[pixel] = make_float4(v.x, v.y, v.z, 0.0f);
        }

        // The second part, made when the slots are read (the event is ready or not by then): the lattice of g x g lines of the event's field law, shifted by the event's
        // keyed numbers (the rank lattice), each carried on as a line that reads. A ready event of the Flight reader (its row is the complement's) lets them go on as
        // ray-only lines (the turned light), none where the frame has no turned light.
        __device__ void spawn_lattice(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, const Samples& samples, const SplitRequests& split, int q) {
            const bool ready = ev.ready[q] != 0;
            if (!lattice_owed(scene, lines, ev, q) || (ready && scene.flight_no_turns != 0)) {
                return;
            }
            const SpawnEvent s = spawn_event(scene, lines, ev, pool, split, q);
            const int flags = s.sp.flags;
            const int g = scene.reader_g, count = g * g, stride = rank_stride(g);
            const float ou = keyed_uniform(lines.stream[q], line_sample(lines, q), ev.key[q], PURPOSE_LATTICE), ov = keyed_uniform(lines.stream[q], line_sample(lines, q), ev.key[q], PURPOSE_LATTICE + 1);
            const bool maps = scene.light_mapped_count > 0;
            const int child_flags = (flags & PF_LATTICE_SPENT) | PF_READER | PF_CONNECTED | (maps ? PF_MAPPED_TAKEN : 0) | (ready ? PF_RAY_ONLY : 0) | (scene.shell > 1 && !ready ? PF_SHELL : 0);
            // The first line of the lattice of the sample's first event observes the broad row (observe_broad), where the sample is recorded.
            const bool observed = ready && lines.events[q] == 0 && samples.set[lines.rep[q] % lines.sets].cell[lines.pixel[q]] >= 0;
            constexpr int quarter[4] = {1, 3, 2, 0};
            for (int b = 0; b < g; ++b) {
                for (int a = 0; a < g; ++a) {
                    const int j = a + g * b;
                    const int k = scene.shell > 1 && g == 2 ? quarter[j] : static_cast<int>((static_cast<std::uint64_t>(j) * stride) % count);
                    float3 dir, w;
                    if (!field_law_line(scene, s.sp, s.e, s.law, s.mask, make2(shifted(j, count, ou), shifted(k, count, ov)), &dir, &w)) {
                        continue;
                    }
                    const float4 pw = lines.weight[q];
                    const float3 weight = make3(pw.x * w.x, pw.y * w.y, pw.z * w.z);
                    if (!(largest(weight) > 0.0f)) {
                        continue;
                    }
                    put_path(s.sp, mix64(ev.key[q] ^ (KEY_LATTICE * static_cast<std::uint64_t>(1 + a + g * b))), to_world_direction(s.sp.placement, dir), weight,
                             child_flags | (observed && a == 0 && b == 0 ? PF_OBSERVE : 0), lines.pushes[q] + 1, lines.share[q] / static_cast<float>(count), 1.0f, lines.branch_gain[q]);
                }
            }
        }

        // The second part of the spawn for the events of all the slots, once they are read.
        __global__ void BCU_CAP_SPAWN_LATTICE spawn_lattice_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ PathPool pool, const __grid_constant__ Samples samples, const __grid_constant__ SplitRequests split, bool early, int lines_each) {
            for_each_item(lines.wave[W_FILLED], [&](int q) {
                if (ev.kind[q] != KIND_EVENT || ev.given[q] != 0 || !lattice_owed(scene, lines, ev, q)) {
                    return;
                }
                if (early) {
                    // Before the last batch is read: the event takes as many lines of the room as its lattice may have, or waits for the reading.
                    if (atomicSub(pool.count + PP_EARLY_ROOM, lines_each) < lines_each) {
                        atomicAdd(pool.count + PP_EARLY_ROOM, lines_each);
                        return;
                    }
                    ev.given[q] = 1;
                    atomicSub(pool.count + PP_OWED, 1);
                    atomicAdd(pool.count + PP_GIVEN_EARLY, 1);
                } else {
                    atomicAdd(pool.count + PP_GIVEN_LATE, 1);
                }
                spawn_lattice(scene, lines, ev, pool, samples, split, q);
            });
        }

        // The next step, made on the device from what the pool holds, the slots left and the camera: the paths first, those that cannot owe a lattice (the first stack), then those
        // whose class is not known and those that can (the second stack), then the camera's lines in the room left. The room is the pool's soft capacity less what it holds and
        // less the places the lattices of the slots filled (those owed, and those of the lines taken now) may take; a path takes fan_a - 1 places more than it frees (the paths its
        // event gives, and one for a pass), and fan_b more where it can owe a lattice, a camera line fan_a + fan_b, so that when the slots are read the pool still fits
        // (docs/design.md, why the pool cannot overflow).
        __global__ void take_kernel(const __grid_constant__ PathPool pool, int* wave, int* step_counts, int total, int batch, int soft_capacity, int fan_a, int fan_b, int pass_room, int bound) {
            step_counts[3] = step_counts[4] = step_counts[5] = step_counts[6] = step_counts[7] = step_counts[9] = 0;  // (the lists of the step: its directional events with and without a chart, its smooth events, its events spawned by a warp, its directional events of 16 draws or fewer)
            int* const count = pool.count;
            const int n0 = count[PP_TOP], n1 = count[PP_TOP1], mixed = min(count[PP_MIXED], n0), owed = count[PP_OWED], next = wave[W_NEXT], remaining = total - next;
            const int top = n0 + n1, filled = wave[W_FILLED], free_slots = min(batch - filled, bound);  // (a step is no larger than its launches)
            // (a path of the step takes pass_room places more for the passes of its walk past smooth events; the camera's lines are not walked)
            const long long u0 = fan_a - 1 + pass_room, u1 = u0 + fan_b, uc = fan_a + fan_b;
            const long long room = static_cast<long long>(soft_capacity) - top - static_cast<long long>(fan_b) * owed;
            const int clean = n0 - mixed;
            int pc = static_cast<int>(min(static_cast<long long>(min(clean, free_slots)), room > 0 ? room / u0 : 0LL)), pm = 0, p1 = 0;
            long long rest = room - u0 * pc;
            if (pc == clean) {
                pm = static_cast<int>(min(static_cast<long long>(min(mixed, free_slots - pc)), rest > 0 ? rest / u1 : 0LL));
                rest -= u1 * pm;
            }
            p1 = static_cast<int>(min(static_cast<long long>(min(n1, free_slots - pc - pm)), rest > 0 ? rest / u1 : 0LL));
            rest -= u1 * p1;
            if (pc + pm + p1 == 0 && top > 0 && free_slots > 0 && owed == 0) {
                // (the chain goes on one line at a time: it grows the pool by fan - 1 a level at most, as deep as a path may have events)
                if (clean > 0) {
                    pc = 1;
                } else if (mixed > 0) {
                    pm = 1;
                } else {
                    p1 = 1;
                }
                rest = room - u0 * pc - u1 * (pm + p1);
            }
            const int p0 = pc + pm, paths = p0 + p1, owing = pm + p1;
            const int camera = static_cast<int>(max(0LL, min(static_cast<long long>(min(remaining, free_slots - paths)), rest / uc)));
            // The passes the walk may take: what the soft capacity holds beyond the pool after the step's lines are taken, each of them giving fan_a paths and, where it can owe one, its
            // lattice fan_b lines (the places of the lines' lattices owed before are kept besides). A pass puts one path at most, so the pool never holds more than the soft capacity.
            const long long step = camera + paths;
            const long long left = static_cast<long long>(soft_capacity) - (static_cast<long long>(top - paths) + static_cast<long long>(fan_a) * step + static_cast<long long>(fan_b) * (owed + owing + camera));
            count[PP_PASS_USED] = 0;
            count[PP_PASS_LIMIT] = left > 0 ? static_cast<int>(min(left, 1073741824LL)) : 0;
            wave[W_AT] = filled;
            wave[W_STEP] = camera + paths;
            wave[W_CAMERA] = camera;
            wave[W_FIRST] = next;
            wave[W_FROM] = n0 - p0;
            wave[W_FROM1] = n1 - p1;
            wave[W_P0] = p0;
            wave[W_NEXT] = next + camera;
            wave[W_FILLED] = filled + camera + paths;
            wave[W_PATH_LINES] += paths;
            // The last lines: the camera's are used up and the step takes everything the pool holds (the walk goes on past smooth events, device/spawn.cuh).
            wave[W_LAST] = camera == 0 && next + camera >= total && paths == top && paths > 0 && paths <= LAST_LINES_MOST ? 1 : 0;
            wave[W_STEPS] += camera + paths > 0 ? 1 : 0;
            count[PP_TOP] = n0 - p0;
            count[PP_TOP1] = n1 - p1;
            count[PP_MIXED] = mixed - pm;
        }

        // A step that is known to take nothing (the slots are full): nothing of it is launched but this, which says so in the numbers the host reads.
        __global__ void idle_step_kernel(int* wave) {
            wave[W_STEP] = 0;
            wave[W_CAMERA] = 0;
            wave[W_LAST] = 0;
        }

        // The walk of the last lines (programs/walk.cu __raygen__tail) begins: the paths the pool holds are its list (taken from the top), the slots it may fill are what the free slots
        // and the pool's room allow (the places of the lattices the slots owe, and of the paths its threads may give back at their ends, are kept free), and its passes are not limited.
        __global__ void tail_begin_kernel(const __grid_constant__ PathPool pool, int* wave, int batch, int soft_capacity, int fan_b, int threads) {
            int* const count = pool.count;
            // (the list is one stack: the second stack's paths are moved on to the first's, the launch is of at most LAST_LINES_MOST paths; every path put while it runs goes on the first)
            const int n0 = count[PP_TOP], n1 = count[PP_TOP1];
            for (int k = 0; k < n1; ++k) {
                pool.packet[n0 + k] = pool.packet[pool.capacity - 1 - k];
            }
            const int top = n0 + n1, owed = count[PP_OWED], filled = wave[W_FILLED];
            count[PP_TOP] = top;
            count[PP_TOP1] = 0;
            count[PP_SINGLE] = 1;
            const long long reserve = static_cast<long long>(TAIL_STACK + 2) * min(top, threads);
            const long long room = static_cast<long long>(soft_capacity) - top - reserve - static_cast<long long>(fan_b) * owed;
            int slots = static_cast<int>(max(0LL, min(static_cast<long long>(batch - filled), room / (fan_b + 1))));
            if (slots == 0 && top > 0 && owed == 0 && filled < batch) {
                slots = 1;  // (the chain goes on one line at a time, as the steps' take does)
            }
            count[PP_TAIL_BASE] = top;
            count[PP_TAIL_TAKE] = top;
            count[PP_TAIL_ROOM] = slots;
            count[PP_TAIL_LAUNCHES] += 1;
            count[PP_TAIL_LONGEST] = 0;
            count[PP_TAIL_MOST] = 0;
            count[PP_PASS_USED] = 0;
            count[PP_PASS_LIMIT] = 1 << 30;
            wave[W_AT] = filled;
            wave[W_CAMERA] = 0;
        }

        // The walk of the last lines is done: the paths left in the list and those the threads gave back are the pool (the gave-back ones moved down over the places the threads took),
        // and the numbers of the launch are written as a step's are: W_STEP is the lines it walked where the host loop is to go on with the pool, else 0 (read the slots).
        __global__ void tail_end_kernel(const __grid_constant__ PathPool pool, int* wave) {
            int* const count = pool.count;
            const int base = count[PP_TAIL_BASE], top = min(count[PP_TOP], pool.capacity), left = max(0, min(count[PP_TAIL_TAKE], base)), gave = max(0, top - base), shift = base - left;
            if (shift > 0) {
                for (int off = 0; off < gave; off += shift) {
                    const int n = min(shift, gave - off);
                    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
                        pool.packet[left + off + i] = pool.packet[base + off + i];
                    }
                    __syncthreads();
                }
            }
            if (threadIdx.x == 0) {
                const int walked = wave[W_FILLED] - wave[W_AT], size = left + gave;
                count[PP_TOP] = size;
                count[PP_MIXED] = size;  // (what is in the stack is of no known class: it is taken as if it could owe a lattice)
                count[PP_SINGLE] = 0;
                count[PP_TAIL_TAKE] = 0;
                wave[W_PATH_LINES] += walked;
                wave[W_STEPS] += walked > 0 ? 1 : 0;
                wave[W_LAST] = 0;
                wave[W_STEP] = walked > 0 && size > 0 && count[PP_TAIL_ROOM] > 0 ? walked : 0;
            }
        }

        // The slots are read: their places are free again (the value, the lobes' mask, the readiness and the chart are what the next fill starts from), and the numbers
        // of the reading are kept.
        __global__ void clear_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture) {
            for_each_item(lines.wave[W_FILLED], [&](int q) {
                picture.value[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ev.rough[q] = 0;
                ev.ready[q] = 0;
                ev.chart[q] = -1;
                ev.given[q] = 0;
            });
        }

        __global__ void flush_end_kernel(int* wave, const __grid_constant__ PathPool pool, const __grid_constant__ Queues queues, const __grid_constant__ SplitRequests split) {
            wave[W_FLUSHES] += 1;
            wave[W_FILL_SUM] += wave[W_FILLED];
            wave[W_SPLIT_MOST] = max(wave[W_SPLIT_MOST], *split.count);
            for (int k = 0; k < Q_COUNT; ++k) {
                wave[W_QUEUED + k] += queues.counts[k];
                queues.counts[k] = 0;
            }
            *split.count = 0;
            pool.count[PP_OWED] = 0;
            wave[W_FILLED] = 0;
        }

        // The counts of the queues of the slots read so far join the frame's and start again (the reading's end does this for the rest).
        __global__ void queue_totals_kernel(int* wave, const __grid_constant__ Queues queues) {
            for (int k = 0; k < Q_COUNT; ++k) {
                wave[W_QUEUED + k] += queues.counts[k];
                queues.counts[k] = 0;
            }
        }

        // What the statistics and the picture's files keep of the slots: of the camera's lines the class of the pixel's first event, its direct term and
        // its cell, in the arrays of the frame (where given), and counts of the kinds of the first events of the camera's lines and of the paths' (stats: 0-7 the paths'
        // kinds, 8-15 the camera's, 16-23 the rough masks of the camera's events).
        __global__ void record_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture, int* frame_klass, float4* frame_direct, int* frame_cell, unsigned long long* stats) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q >= lines.wave[W_FILLED]) {
                return;
            }
            const int kind = ev.kind[q] & 7;
            if (lines.mode[q] != LINE_CAMERA) {
                atomicAdd(stats + kind, 1ULL);
                return;
            }
            const int pixel = lines.pixel[q];
            atomicAdd(stats + 8 + kind, 1ULL);
            atomicAdd(stats + 16 + (ev.rough[q] & 7), 1ULL);
            if (frame_klass != nullptr) {
                frame_klass[pixel] = picture.klass[q];
            }
            if (frame_direct != nullptr) {
                frame_direct[pixel] = picture.value[q];
            }
            if (frame_cell != nullptr) {
                frame_cell[pixel] = ev.kind[q] == KIND_EMPTY_SPACE ? -1 : ev.cell[q];
            }
        }

    }  // namespace

    void launch_add(float4* sum, const float4* other, int count, cudaStream_t stream) {
        add_kernel<<<(count + 255) / 256, 256, 0, stream>>>(sum, other, count);
    }

    void launch_value(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, int from, cudaStream_t stream) {
        value_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(scene, lines, events, picture, from);
    }

    // The paths of the pool and the filled slots that belong to repetition `rep`: counts[0] the paths, counts[1] the slots (the repetition has no lines left when both are zero).
    __global__ void repetition_items_kernel(const __grid_constant__ Lines lines, const __grid_constant__ PathPool pool, int rep, int* counts) {
        const int n0 = min(pool.count[PP_TOP], pool.capacity), paths = n0 + min(pool.count[PP_TOP1], pool.capacity), slots = lines.wave[W_FILLED];
        const int stride = static_cast<int>(gridDim.x * blockDim.x);
        for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < paths + slots; i += stride) {
            if (i < paths ? pool.packet[pool_place(pool, n0, i)].rep == rep : lines.rep[i - paths] == rep) {
                atomicAdd(counts + (i < paths ? 0 : 1), 1);
            }
        }
    }

    void count_repetition_items(const Lines& lines, const PathPool& pool, int rep, int* counts, cudaStream_t stream) {
        cudaMemsetAsync(counts, 0, 2 * sizeof(int), stream);
        repetition_items_kernel<<<256, 256, 0, stream>>>(lines, pool, rep, counts);
    }

#ifdef BCU_CENSUS
    // The census build (research record: the lines of a frame by what they are): every filled slot at its reading, counted by class (the camera's lines; the lines of the lattices of the
    // camera's events and what goes on after them by the events the path has had; the other paths, the sharp branches, the same) with the kinds of their answers, and the light they bring
    // to the pixel (share * weight * value + extra, the sum of the three channels, in 2^-16 units) and their throughput (share * the largest weight).
    namespace {
        __global__ void census_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Events ev, const __grid_constant__ Picture picture, unsigned long long* out) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q >= lines.wave[W_FILLED]) {
                return;
            }
            const int depth = lines.events[q];
            const int bucket = depth <= 1 ? 0 : (depth == 2 ? 1 : (depth <= 4 ? 2 : (depth <= 8 ? 3 : 4)));
            const bool reader = (lines.flags[q] & PF_READER) != 0;
            const int cls = lines.mode[q] == LINE_CAMERA ? 0 : (reader ? 1 + bucket : 6 + bucket);
            unsigned long long* c = out + 10 * cls;
            const float4 v = picture.value[q], w = lines.weight[q], x = lines.extra[q];
            const float s = lines.share[q];
            const float light = s * (w.x * v.x + w.y * v.y + w.z * v.z) + x.x + x.y + x.z;
            const int kind = ev.kind[q];
            atomicAdd(c + 0, 1ULL);
            atomicAdd(c + 1 + (kind == KIND_EVENT ? 0 : (kind == KIND_ENDED ? 1 : (kind == KIND_EMPTY_SPACE ? 2 : (kind == KIND_SHELL ? 3 : 4)))), 1ULL);
            atomicAdd(c + 6, static_cast<unsigned long long>(fmaxf(light, 0.0f) * 65536.0f));
            atomicAdd(c + 7, static_cast<unsigned long long>(fmaxf(-light, 0.0f) * 65536.0f));
            atomicAdd(c + 8, static_cast<unsigned long long>(s * fmaxf(w.x, fmaxf(w.y, w.z)) * 65536.0f));
        }
    }  // namespace

    void launch_census(const Lines& lines, const Events& events, const Picture& picture, unsigned long long* out, cudaStream_t stream) {
        census_kernel<<<(lines.count + 255) / 256, 256, 0, stream>>>(lines, events, picture, out);
    }
#endif

    void launch_scatter(const Lines& lines, const Picture& picture, const Targets& targets, float observed, cudaStream_t stream) {
        scatter_kernel<<<(lines.count + 255) / 256, 256, 0, stream>>>(lines, picture, targets, observed);
    }

    void launch_keep(const Lines& lines, const Events& events, const Picture& picture, const Kept& kept, int from, cudaStream_t stream) {
        keep_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(lines, events, picture, kept, from);
    }

    void launch_sample(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Samples& samples, float3 eye, float3 forward,
                       int from, cudaStream_t stream) {
        sample_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(scene, lines, events, picture, samples, eye, forward, from);
    }

    void launch_take(const PathPool& pool, int* wave, int* step_counts, int total, int batch, int soft_capacity, int fan_a, int fan_b, int pass_room, int bound, cudaStream_t stream) {
        take_kernel<<<1, 1, 0, stream>>>(pool, wave, step_counts, total, batch, soft_capacity, fan_a, fan_b, pass_room, bound);
    }

    void launch_start(const SceneView& scene, int width, int height, std::uint64_t stream_id, int max_steps, const FirstHits& first, const PathPool& pool, const Lines& lines,
                      const Events& events, int bound, cudaStream_t stream) {
        start_kernel<<<step_blocks(bound, 128), 128, 0, stream>>>(scene, width, height, stream_id, max_steps, first, pool, lines, events);
    }

    void launch_spawn_lattice(const SceneView& scene, const Lines& lines, const Events& events, const PathPool& pool, const Samples& samples, const SplitRequests& split, bool early, int lines_each,
                              cudaStream_t stream) {
        spawn_lattice_kernel<<<step_blocks(lines.count, 128), 128, 0, stream>>>(scene, lines, events, pool, samples, split, early, lines_each);
    }

    void launch_record(const Lines& lines, const Events& events, const Picture& picture, int* frame_klass, float4* frame_direct, int* frame_cell, unsigned long long* stats,
                       cudaStream_t stream) {
        record_kernel<<<(lines.count + 255) / 256, 256, 0, stream>>>(lines, events, picture, frame_klass, frame_direct, frame_cell, stats);
    }

    void launch_idle_step(int* wave, cudaStream_t stream) {
        idle_step_kernel<<<1, 1, 0, stream>>>(wave);
    }

    void launch_tail_begin(const PathPool& pool, int* wave, int batch, int soft_capacity, int fan_b, int threads, cudaStream_t stream) {
        tail_begin_kernel<<<1, 1, 0, stream>>>(pool, wave, batch, soft_capacity, fan_b, threads);
    }

    void launch_tail_end(const PathPool& pool, int* wave, cudaStream_t stream) {
        tail_end_kernel<<<1, 1024, 0, stream>>>(pool, wave);
    }

    void launch_clear(const Lines& lines, const Events& events, const Picture& picture, const PathPool& pool, const Queues& queues, const SplitRequests& split, int* wave, cudaStream_t stream) {
        clear_kernel<<<step_blocks(lines.count, 256), 256, 0, stream>>>(lines, events, picture);
        flush_end_kernel<<<1, 1, 0, stream>>>(wave, pool, queues, split);
    }

    void launch_queue_totals(const Queues& queues, int* wave, cudaStream_t stream) {
        queue_totals_kernel<<<1, 1, 0, stream>>>(wave, queues);
    }

    void launch_split_apply(const Lines& lines, const SplitRequests& split, int bound, cudaStream_t stream) {
        if (split.capacity > 0) {
            split_apply_kernel<<<(bound + 127) / 128, 128, 0, stream>>>(lines, split);
        }
    }

}  // namespace bcu
