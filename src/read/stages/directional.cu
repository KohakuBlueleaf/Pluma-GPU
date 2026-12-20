// The directional queue: a patch of squares of the metallic-roughness law. prepare: one thread an event writes, once, what every later pass of the event reads: the law's
// frame, base colour and handle word (the surface), the rough law prepared for the viewer, the paths that may answer the event, and the corners of the chart at its point.
// This is done at the step that walked the event (a rough surface or a coat: their spawn needs the mask) or when the slots are read (the others). read: one warp an event
// (or a half warp for an event of 16 draws or fewer): the event's record is loaded by all lanes, the one pass over the draws of its lobes (a lane a draw; l_u x l_u = 16 draws a
// lobe) finds the mask, the scale of each lobe's draws and the facts, keeping each wide draw's direction and weight in shared memory, and the same warp then reads the event by
// the first path that answers it (the chart's complement, the arriving and leaving rows, the whole response) from the kept draws. Where the mask is made, the event is read;
// the slot keeps its value, class, readiness and chart until the slots are read. The arithmetic of a draw is the CPU's (device/event.cuh, device/response.cuh).
#include <stdexcept>
#include "src/read/physics/chart.cuh"
#include "src/read/physics/kept.cuh"
#include "src/read/physics/lobe_mask.cuh"
#include "src/read/physics/lobes.cuh"
#include "src/read/physics/prepared.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/read_counters.cuh"
#include "src/read/physics/response.cuh"
#include "src/read/physics/register_caps.cuh"
#include "src/read/physics/stride.cuh"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // The step's list (count place 3) and, for events of 16 draws or fewer, the other end of it (place 9), filled from the last place: two of those are taken by one warp
        // (a half warp an event); the others, one warp an event.
        constexpr int SHARED_DRAWS = 16;
        // (the events a chart may answer have their own pair of lists, places 3 and 9, and the others places 6 and 7: each is read by a kernel of its own)
        __device__ __forceinline__ int count_place(bool few, bool chart) { return chart ? (few ? 9 : 3) : (few ? 7 : 6); }
        __device__ __forceinline__ int list_size(const DirectionalRead& read, bool few, bool chart) { return read.counts[count_place(few, chart)]; }
        __device__ __forceinline__ void list_push(const DirectionalRead& read, bool few, bool chart, int q) {
            const int at = atomicAdd(&read.counts[count_place(few, chart)], 1);
            (chart ? read.list_step : read.list_plain)[few ? read.capacity - 1 - at : at] = q;
        }
        __device__ __forceinline__ int list_get(const DirectionalRead& read, bool few, bool chart, int at) { return (chart ? read.list_step : read.list_plain)[few ? read.capacity - 1 - at : at]; }

        // Whether the lobes of an event have SHARED_DRAWS draws or fewer each (the cell's lattice is that many): two such events are read by a warp, a half each, one lobe a round.
        __device__ __forceinline__ bool few_draws(const SceneView& scene, int cell) {
            const int lattice = scene.cell_counts[6 * cell + 2];
            return lattice * lattice <= SHARED_DRAWS;
        }

        // The paths that may answer an event, as the preparation finds them before the mask is made (read.route): bit 0 the arriving and leaving rows (the landed state has a leaving
        // row), bit 1 the whole response (the surface does not emit and the patch has a landed state), bit 2 a Flight read of a camera line that may be answered by a path once its mask
        // is none (no emission, no straight pass); the landed state of the patch + 1 above bit 8.
        constexpr int ROUTE_ROWS = 1, ROUTE_RESPONSE = 2, ROUTE_FLIGHT = 4, ROUTE_STATE_SHIFT = 8;

        // One thread an event of the step's slots in the directional queue: the law frame, shading normal and base colour, the rough law, the route and the chart's corners are made
        // once an event here, not by each lane of the next kernel. The surface, the law and the corners wait at the event's slot.
        __global__ void BCU_CAP_PREPARE prepare_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Queues queues, const __grid_constant__ Directional out,
                                       const __grid_constant__ DirectionalRead read, const __grid_constant__ Kept kept, bool late, int from) {
            // (the step's slots; when the slots are read, those of them the step left: the events of the surfaces that have no lobes to go on as lines, and the events of the walk of the last
            // lines whose mask was made in its thread and whose read is to come: TAIL_ROUGH)
            const int total = late ? lines.wave[W_FILLED] - from : lines.wave[W_STEP], stride = static_cast<int>(gridDim.x * blockDim.x);
            for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += stride) {
                const int q = (late ? from : lines.wave[W_AT]) + i;
                if (queues.queue_of[q] != Q_DIRECTIONAL || (late && lobe_mask_used(scene, scene.piece_mat[scene.piece_first[events.cell[q]] + events.piece[q]]) && (events.rough[q] & TAIL_ROUGH) == 0)) {
                    continue;
                }
                if (holds_kept(kept, lines, q)) {
                    continue;  // (a later repetition's camera event whose row was kept: it is ready, so its mask is none, and no kernel of the read prepares it)
                }
                const int cell = events.cell[q];
                const Placement placement = load_placement(scene, cell);
                const float4 d = lines.direction[q], p = events.point[q], w = events.world[q];
                const float3 direction = to_local_direction(placement, make3(d.x, d.y, d.z));
                const float3 world = make3(w.x, w.y, w.z);
                const float3 base = event_base_colour(scene, cell, events.piece[q], world);
                const MetSurface m = met_surface(scene, cell, events.piece[q], events.back[q] != 0, make3(p.x, p.y, p.z), world, direction, base);
                store_surface(out, q, m);
                out.law[q] = rough_prepare(scene, m.metallic, m.roughness, m.base, m.law, -1.0f * m.along);
                // The paths that may answer the event (what the CPU's row asks before the lobes' mask: the patch's landed state and chart, the emission, the reader's line).
                const int patch = queues.patch_of[q], row = scene.patch_first[cell] + patch;
                const float* mf = scene.material_f + material_col::F * m.material;
                const bool emits = mf[material_col::EMITTED] > 0.0f || mf[material_col::EMITTED + 1] > 0.0f || mf[material_col::EMITTED + 2] > 0.0f;
                const int state = landed_state(scene, cell, patch, m.along);
                const int chart = scene.patch_i[patch_col::I * row + patch_col::CHART];
                const bool flight = scene.reader_flight != 0 && (lines.flags[q] & PF_READER) == 0 && !emits && !m.layout.straight;
                const int leaving_count = scene.dir_leaving_first[cell + 1] - scene.dir_leaving_first[cell];
                read.route[q] = ((state >= 0 && state < leaving_count) ? ROUTE_ROWS : 0) | ((!emits && state >= 0) ? ROUTE_RESPONSE : 0) | (flight ? ROUTE_FLIGHT : 0) | ((state + 1) << ROUTE_STATE_SHIFT);
                events.chart[q] = chart;
                if (flight && chart >= 0) {
                    // (the chart's corners at the point, for the event the chart may answer; `used` 0 where there is none)
                    Corners corners{};
                    const int chart_row = scene.patch_chart[row];
                    if (!(chart_row >= 0 && chart_corners(scene.chart_views[chart_row], chart_coordinates(scene.chart_views[chart_row], m.point), &corners))) {
                        corners.used = 0;
                    }
                    read.corners[q] = corners;
                }
                list_push(read, few_draws(scene, cell), flight && chart >= 0, q);
            }
        }

        // The chart of the warp's event: its view, held once a warp, and the corners the preparation kept.
        struct ChartShared {
            ChartView view;
            Corners corners;
        };

        // One warp an event of the step's slots in the directional queue (H = 1), or two events of 16 draws or fewer, a half warp each (H = 2). The event's record is loaded by
        // the lanes together, the pass over its lobes' draws makes the mask, the scales and the facts and keeps the wide draws in the group's shared memory (`group_draws` places a
        // group), then the event is read from them: by the chart's complement where the chart answers it, else by the rows, else by the whole response (as the CPU's row asks).
        template <int H, bool CHART>
        __global__ void BCU_CAP_READ read_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture,
                                    const __grid_constant__ Queues queues, const __grid_constant__ Directional prepared, const __grid_constant__ DirectionalRead read, bool step, int group_draws) {
            constexpr int W = 32 / H;
            __shared__ WarpEvent shared[EVENT_WARPS * H];
            __shared__ ChartShared charts[EVENT_WARPS * H];
#ifdef BCU_WALK_COUNTERS
            __shared__ int pair_sig[EVENT_WARPS * H], pair_key[EVENT_WARPS * H];
#endif
            extern __shared__ float3 kept_draws[];
            const int half = static_cast<int>(threadIdx.x & 31u) / W, lane = static_cast<int>(threadIdx.x & 31u) % W;
            const int group = static_cast<int>(threadIdx.x / 32) * H + half;
            WarpEvent& w = shared[group];
            ChartShared& cs = charts[group];
            float3* const kept_direction = kept_draws + static_cast<std::size_t>(group) * 2 * group_draws;
            float3* const kept_weight = kept_direction + group_draws;
            const int count = list_size(read, H == 2, CHART), items = (count + H - 1) / H, stride = static_cast<int>(gridDim.x * blockDim.x / 32);
            for (int item = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / 32); item < items; item += stride) {
                // (a half that has no event repeats the first's work and writes nothing)
                const bool valid = H * item + half < count;
                const int q = list_get(read, H == 2, CHART, valid ? H * item + half : H * item);
                const int cell = events.cell[q];
                __syncwarp();
                if (lane == 0) {
                    w.m = load_surface(scene, prepared, q);
                }
                load_record<W>(prepared.law + q, &w.law, lane);
                __syncwarp();
                const MetSurface& m = w.m;
                const int lattice = scene.cell_counts[6 * cell + 2];
                const float* pf = scene.patch_f + patch_col::F * (scene.patch_first[cell] + queues.patch_of[q]);
                const float3 axis = make3(pf[patch_col::M], pf[patch_col::M + 1], pf[patch_col::M + 2]);
                const int facts = lobe_pass<W>(scene, w, lattice, scene.cell_i[8 * cell + col::CELL_K], axis, lane, kept_direction, kept_weight);
                const int mask = w.mask;
#ifdef BCU_WALK_COUNTERS
                if (H == 2) {
                    // (the pair's lobes: the code each lobe runs, and the lobes the layout has before the branches are known)
                    int sig = w.lobes, key = 0, potential = 0;
                    for (int lobe = 0; lobe < w.lobes; ++lobe) {
                        const int line = w.lobe_line[lobe];
                        sig = sig * 4 + (m.layout.coat && line == m.layout.coat_index ? 0 : (m.lambert ? 1 : (line != m.layout.n ? 2 : 3)));
                    }
                    for (int i = 0; i <= m.layout.n; ++i) {
                        if (i == m.layout.n || line_has_density(m, i)) {
                            key = key * 4 + (m.layout.coat && i == m.layout.coat_index ? 0 : (m.lambert ? 1 : (i != m.layout.n ? 2 : 3)));
                            ++potential;
                        }
                    }
                    pair_sig[group] = sig;
                    pair_key[group] = key * 8 + potential;
                    __syncwarp();
                    if (half == 0 && lane == 0 && H * item + 1 < count) {
                        read_add(RC_PAIRS, 1);
                        read_add(RC_PAIRS_DIFFER, pair_sig[group] != pair_sig[group + 1] ? 1 : 0);
                        read_add(RC_PAIRS_KEY_DIFFER, pair_key[group] != pair_key[group + 1] ? 1 : 0);
                        read_add(RC_PAIRS_ROUNDS, max(w.lobes, shared[group + 1].lobes));
                        read_add(RC_PAIRS_LOBES, w.lobes + shared[group + 1].lobes);
                    }
                    __syncwarp();
                }
                if (lane == 0 && valid) {
                    const int narrow = __popc(mask & 0xff), branches = __popc((mask >> 8) & 0xff);
                    int narrow_draws = 0;
                    for (int lobe = 0; lobe < w.lobes; ++lobe) {
                        narrow_draws += line_narrow(mask, w.lobe_line[lobe]) ? lattice * lattice : 0;
                    }
                    read_add(step ? RC_MASK_STEP : RC_MASK_READING, 1);
                    read_add(RC_MASK_LOBES, w.lobes);
                    read_add(RC_MASK_NARROW, narrow);
                    read_add(RC_MASK_BRANCH, branches);
                    read_add(RC_MASK_DRAWS, w.lobes * lattice * lattice);
                    read_add(RC_MASK_DRAWS_NARROW, narrow_draws);
                    read_add(RC_MASK_DRAWS_ZERO, w.zero_draws);
                    read_add(RC_MASK_DRAWS_LEFT_OUT, __popc(w.zero_lobes) * lattice * lattice);
                    read_add(RC_MASK_EVENTS_NARROW, narrow > 0 ? 1 : 0);
                }
#endif
                const int route = read.route[q], state = (route >> ROUTE_STATE_SHIFT) - 1, chart = events.chart[q];
                // The paths that may answer the event, now that its mask is known (a Flight camera event with no lines going on and no emission).
                const bool camera_flight = (route & ROUTE_FLIGHT) != 0 && mask == 0;
                bool positive = false, other_side = false;
                if (camera_flight) {
                    wide_facts(m, mask, facts, reinterpret_cast<const float*>(w.scale), &positive, &other_side);
                }
                const bool chart_path = CHART && camera_flight && positive && chart >= 0 && !other_side;
                const bool rows_path = camera_flight && positive && (route & ROUTE_ROWS) != 0;
                const bool response_path = (route & ROUTE_RESPONSE) != 0;
#ifdef BCU_WALK_COUNTERS
                if (lane == 0 && valid) {
                    read_add(RC_ROUTE, 1);
                    read_add(RC_ROUTE_CAMERA, camera_flight ? 1 : 0);
                    read_add(RC_LIST_CHART, ((route & ROUTE_FLIGHT) != 0 && chart >= 0) ? 1 : 0);
                    read_add(RC_LIST_CHART_MASK, ((route & ROUTE_FLIGHT) != 0 && chart >= 0 && mask != 0) ? 1 : 0);
                    read_add(chart_path ? RC_ROUTE_CHART : (rows_path ? RC_ROUTE_ROWS : (response_path ? RC_ROUTE_RESPONSE : RC_ROUTE_NONE)), 1);
                }
#endif
                const int piece = events.piece[q], patch = queues.patch_of[q], row = scene.patch_first[cell] + patch, Kp = scene.patchset_i[5 * cell + 1], side = m.back ? -1 : 1;
                float3 value = make3(0.0f, 0.0f, 0.0f);
                int klass = mask == 0 ? ROW_DIRECTIONAL : ROW_NARROW, ready = 0;
                bool answered = false;
                // (each part that has collectives in it is entered by the warp when either event wants it; an event that does not want it adds nothing and keeps its value)
                if (either<W>(chart_path)) {
                    // The chart's complement (ready 2): the chart's arriving light of the wide draws plus the leaving light along the line. The view of the chart is one record, loaded by the
                    // lanes together with the corners the preparation kept; one loop makes the arriving draws and, as its last item, the leaving one (one copy of the blend).
                    const int chart_row = scene.patch_chart[row];
                    if (chart_path && chart_row >= 0) {
                        load_record<W>(scene.chart_views + chart_row, &cs.view, lane);
                    }
                    if (chart_path) {
                        load_record<W>(read.corners + q, &cs.corners, lane);
                    }
                    __syncwarp();
                    const bool ok = chart_path && chart_row >= 0 && cs.corners.used > 0;
#ifdef BCU_WALK_COUNTERS
                    if (chart_path && lane == 0 && valid) {
                        read_add(RC_CHART_EVENTS, 1);
                        read_add(RC_CHART_NO_CHART, ok ? 0 : 1);
                    }
#endif
                    if (either<W>(ok)) {
                        ChartRead arriving{}, leaving{};
                        const int draws = lattice * lattice, wide = w.lobes * draws;
                        for (int t = lane; ok && t <= wide; t += W) {
                            const bool last = t == wide;
                            float3 direction = -1.0f * m.along, weight = make3(1.0f, 1.0f, 1.0f);
                            if (!last) {
                                if (!kept_draw(w, draws, t, kept_direction, kept_weight, &direction, &weight)) {
                                    continue;
                                }
                                read_draw(valid, RC_CHART_DRAWS, RC_CHART_DRAWS_ZERO, weight);
                            }
                            const ChartRead out = chart_read(cs.view, cs.corners, direction, weight, last, last ? leaving : arriving);
                            if (last) {
                                leaving = out;
                            } else {
                                arriving = out;
                            }
                        }
                        const bool any = group_ballot<W>(arriving.any) != 0u;
                        const float3 arrived = warp_sum<W>(arriving.sum);
                        const int from = wide % W;
                        const float3 gone = make3(__shfl_sync(FULL_WARP, leaving.sum.x, from, W), __shfl_sync(FULL_WARP, leaving.sum.y, from, W),
                                                  __shfl_sync(FULL_WARP, leaving.sum.z, from, W));
                        const float gone_total = __shfl_sync(FULL_WARP, leaving.total, from, W);
                        if (ok && any && gone_total > 0.0f) {
                            const float3 combined = arrived + (1.0f / gone_total) * gone;
                            if (combined.x >= 0.0f && combined.y >= 0.0f && combined.z >= 0.0f && isfinite(combined.x + combined.y + combined.z)) {
                                value = combined;
                                klass = ROW_COMPLEMENT;
                                ready = 2;
                                answered = true;
                            }
                        }
                    }
#ifdef BCU_WALK_COUNTERS
                    if (chart_path && !answered && lane == 0 && valid) {
                        read_add(RC_CHART_NOANSWER, 1);
                    }
#endif
                }
                const bool rows_on = !answered && rows_path;
                if (either<W>(rows_on)) {
                    // The arriving and leaving rows (ready 3): the draws' arrivals of the cell's states plus the leaving row of the landed state.
                    const int arriving_count = scene.dir_arriving_first[cell + 1] - scene.dir_arriving_first[cell];
                    int items = 0;
                    float3 mine = make3(0.0f, 0.0f, 0.0f);
                    const float* arrival = scene.dir_arriving + 3 * scene.dir_arriving_first[cell];
                    if (rows_on && lane == 0 && valid) {
                        read_add(RC_ROWS_EVENTS, 1);
                    }
                    for (int t = lane; rows_on && t < lattice * lattice * w.lobes; t += W) {
                        float3 direction, weight;
                        if (kept_draw(w, lattice * lattice, t, kept_direction, kept_weight, &direction, &weight)) {
                            read_draw(valid, RC_ROWS_DRAWS, RC_ROWS_DRAWS_ZERO, weight);
                            mine = mine + draw_arrival(scene, cell, piece, side, patch, m.front.m, m.point, Kp, arrival, arriving_count, direction, weight, &items);
                        }
                    }
                    items = static_cast<int>(warp_sum<W>(static_cast<float>(items)));
                    float3 leave_row = make3(0.0f, 0.0f, 0.0f);
                    if (rows_on) {
                        const float* leave = scene.dir_leaving + 3 * (scene.dir_leaving_first[cell] + state);
                        leave_row = make3(leave[0], leave[1], leave[2]);
                    }
                    const float3 total = warp_sum<W>(mine) + leave_row;
                    if (rows_on && items > 0 && total.x >= 0.0f && total.y >= 0.0f && total.z >= 0.0f && isfinite(total.x + total.y + total.z)) {
                        value = total;
                        klass = ROW_COMPLEMENT;
                        ready = 3;
                        answered = true;
                    } else if (rows_on && lane == 0 && valid) {
                        read_add(RC_ROWS_NOANSWER, 1);
                    }
                }
                // The whole response: the surface fit of the leaving row where there is one, else the landed item and the wide draws' arrivals.
                const bool response_on = !answered && response_path;
                const bool has_lines = (mask != 0 || m.layout.straight);
                float3 fitted = make3(0.0f, 0.0f, 0.0f);
                bool by_fit = false;
                if (response_on) {
                    // surface_row's first branch: the surface fit of the leaving row, where there is one (the Field reader's table).
                    const int fit = scene.reader_push != 0 ? -1 : fit_of_term(scene.field_fit, cell, -1 - state);
                    by_fit = !has_lines && fit >= 0 && surface_value(scene.field_fit, fit, m.point, &fitted);
                    if (lane == 0 && valid) {
                        read_add(RC_RESP_EVENTS, 1);
                        read_add(RC_RESP_FIT, by_fit ? 1 : 0);
                    }
                    if (by_fit) {
                        value = fitted;
                        klass = ROW_LANDED;
                    }
                }
                const bool response_draws = response_on && !by_fit;
                if (either<W>(response_draws)) {
                    // The landed item and the density lines' items, each draw weighted by its lobe's budget.
                    const int arrival = product_set_of(scene, cell, scene.product_arrival);
                    const int landed = product_set_of(scene, cell, scene.product_landed);
                    float3 mine = make3(0.0f, 0.0f, 0.0f);
                    int items = 0;
                    const float* values = product_values(scene, cell, arrival);
                    for (int t = lane; response_draws && t < lattice * lattice * w.lobes; t += W) {
                        float3 direction, weight;
                        if (kept_draw(w, lattice * lattice, t, kept_direction, kept_weight, &direction, &weight)) {
                            read_draw(valid, RC_RESP_DRAWS, RC_RESP_DRAWS_ZERO, weight);
                            mine = mine + draw_arrival(scene, cell, piece, side, patch, m.front.m, m.point, Kp, values, 0x7fffffff, direction, weight, &items);
                        }
                    }
                    const float3 summed = warp_sum<W>(mine);
                    if (response_draws) {
                        value = summed + product_item(scene, cell, landed, state);
                        klass = mask == 0 ? ROW_RESPONSE : ROW_NARROW;
                    }
                }
                if (lane == 0 && valid) {
                    events.rough[q] = mask;
                    events.ready[q] = ready;
                    picture.value[q] = make_float4(value.x, value.y, value.z, 0.0f);
                    picture.klass[q] = klass;
                    // The event's spawn at the step (a warp), where the mask lets it go on as lines and its material's layout did not list it already.
                    if (step && mask != 0 && !spawn_by_warp_always(scene, m.material)) {
                        read.list_warp[atomicAdd(&read.counts[5], 1)] = q | LAW_PREPARED;
                    }
                }
            }
        }

        // The events of the directional queue whose row a later repetition takes from the first one's (nothing reads them: they were not prepared).
        __global__ void kept_kernel(const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture, const __grid_constant__ Queues queues,
                                    const __grid_constant__ Kept kept) {
            const int total = queues.range[2 * Q_DIRECTIONAL + 1], stride = static_cast<int>(gridDim.x * blockDim.x);
            for (int item = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); item < total; item += stride) {
                take_kept(kept, lines, events, picture, queues.order[queues.range[2 * Q_DIRECTIONAL] + item]);
            }
        }

        // The shared memory a group of a read kernel keeps its draws in: a direction and a weight a draw, as many draws as the scene's cells' lattices give three lobes (a half warp:
        // the 16 draws an event of that kind has at most).
        std::size_t read_shared_bytes(const SceneView& scene, int halves) {
            const int draws = halves == 2 ? 3 * SHARED_DRAWS : 3 * scene.largest_draw_side * scene.largest_draw_side;
            return static_cast<std::size_t>(EVENT_WARPS) * halves * 2 * draws * sizeof(float3);
        }

        // Launches read_kernel<H> over the step's list: as many blocks as the card holds at most (a warp takes item after item).
        template <int H, bool CHART>
        void launch_read(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Directional& prepared,
                         const DirectionalRead& read, bool step, int bound, int sms, cudaStream_t stream) {
            const std::size_t bytes = read_shared_bytes(scene, H);
            int device = 0, limit = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
            if (bytes > static_cast<std::size_t>(limit)) {
                throw std::runtime_error("the directional read keeps the draws of an event in shared memory and the cells' lattices need more of it than a block has");
            }
            if (bytes > 48u * 1024u) {
                cudaFuncSetAttribute(read_kernel<H, CHART>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
            }
            int per_sm = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, read_kernel<H, CHART>, 128, bytes);
            const int group_draws = H == 2 ? 3 * SHARED_DRAWS : 3 * scene.largest_draw_side * scene.largest_draw_side;
            read_kernel<H, CHART><<<std::min(step_blocks(static_cast<long long>(32 / H) * bound, 128), std::max(1, sms * per_sm)), 128, bytes, stream>>>(scene, lines, events, picture, queues, prepared, read, step,
                                                                                                                                                     group_draws);
        }

    }  // namespace

    std::size_t rough_prepared_bytes() { return sizeof(RoughPrepared); }
    std::size_t corners_bytes() { return sizeof(Corners); }

    void launch_prepare(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Directional& prepared, const DirectionalRead& read,
                        const Kept& kept, int bound, bool late, int from, cudaStream_t stream) {
        // (the step's directional events are those of the surfaces that read the lobes' mask; the reading's, any the scene can have)
        if (!(late ? scene.directional_possible : scene.lobe_mask_possible)) {
            return;
        }
        int sms = 1, device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (late) {
            cudaMemsetAsync(read.counts + 3, 0, sizeof(int), stream);  // (the step's take zeroes them)
            cudaMemsetAsync(read.counts + 9, 0, sizeof(int), stream);
            cudaMemsetAsync(read.counts + 6, 0, 2 * sizeof(int), stream);
        }
        prepare_kernel<<<step_blocks(bound, 128), 128, 0, stream>>>(scene, lines, events, queues, prepared, read, kept, late, from);
        // (an event of a cell whose lattice has more than SHARED_DRAWS draws is read by a warp of its own: no such cell, no such launch)
        const bool large = scene.largest_draw_side * scene.largest_draw_side > SHARED_DRAWS;
        // (the chart's complement is the Flight reader's: no other reader has an event in the chart's list, so the kernels of it are not launched)
        const bool chart = scene.reader_flight != 0;
        if (large && chart) {
            launch_read<1, true>(scene, lines, events, picture, queues, prepared, read, !late, bound, sms, stream);
        }
        if (chart) {
            launch_read<2, true>(scene, lines, events, picture, queues, prepared, read, !late, bound, sms, stream);
        }
        if (large) {
            launch_read<1, false>(scene, lines, events, picture, queues, prepared, read, !late, bound, sms, stream);
        }
        launch_read<2, false>(scene, lines, events, picture, queues, prepared, read, !late, bound, sms, stream);
    }

    void launch_directional(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, cudaStream_t stream) {
        if (!scene.directional_possible || kept.reuse == 0) {
            return;  // (no event of the scene is in the directional queue, or no later repetition's row was kept: every event was read where it was prepared)
        }
        kept_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(lines, events, picture, queues, kept);
    }

    // The directional read's counters (the counting build; nothing otherwise), one line of name=value.
    void print_directional_counters(std::FILE* out) {
#ifdef BCU_WALK_COUNTERS
        unsigned long long c[RC_COUNT] = {};
        cudaMemcpyFromSymbol(c, g_read_counters, sizeof(c));
        static const char* const names[RC_COUNT] = {
#define BCU_RC_NAME(id, name) name,
            BCU_READ_COUNTERS_LIST(BCU_RC_NAME)
#undef BCU_RC_NAME
        };
        std::fprintf(out, "directional counters:");
        for (int k = 0; k < RC_COUNT; ++k) {
            std::fprintf(out, " %s=%llu", names[k], c[k]);
        }
        std::fprintf(out, "\n");
        const unsigned long long zero[RC_COUNT] = {};
        cudaMemcpyToSymbol(g_read_counters, zero, sizeof(zero));
#else
        (void)out;
#endif
    }

}  // namespace bcu
