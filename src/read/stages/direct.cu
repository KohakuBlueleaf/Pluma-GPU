// The direct stage: the light maps' direct term of a queue of events (backend/read/lights.cpp LightMaps::direct), cut by pair.
// select: one thread a line writes the events the stage reads into the queue, each with its surface, point, weight, key and origin.
// Then, a batch of events at a time (the batch from the frame's fixed buffer budget): law (the rough law of each event, once), pairs (one thread an
// (event, pair): the cheap rejection and the class of the work), whole and clip (one thread a pair of that class). A contribution is
// added to its event's sum in single precision, in any order.
#include <cub/cub.cuh>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "src/read/physics/beams.cuh"
#include "src/read/physics/bit_window.cuh"
#include "src/read/physics/connect.cuh"
#include "src/read/physics/coverage.cuh"
#include "src/read/physics/direct.cuh"
#include "src/read/physics/kept.cuh"
#include "src/read/physics/pencil_pairs.cuh"
#include "src/read/physics/prepared.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/sky_draws.cuh"
#include "src/read/physics/strip_area.cuh"
#include "src/read/physics/strip_warp.cuh"
#include "src/read/physics/register_caps.cuh"
#include "src/read/physics/stride.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/host/profile.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // Why a line is not in the stage (DirectEvents::counts.w).
        // The queue's kind word: the kind of kernel and the flag of a certified diffuse point.
        constexpr int KIND_MASK = 3, KIND_CERTIFIED = 4, KIND_FIXED = 16, KIND_LINES_SHIFT = 8;  // (KIND_FIXED: a later repetition takes the mapped light of the event from the first one, so its pairs are not made)
        enum Reason : int { REASON_NONE = 0, REASON_NOT_EVENT = 1, REASON_COATED = 2, REASON_LOBES = 3, REASON_ZERO = 4, REASON_ROW_READ = 5, REASON_RAY_ONLY = 6 };

        // The slots of the stage's own statistics (device ints).
        enum Stat : int {
            STAT_WHOLE = 0,
            STAT_CLIP,
            STAT_AREA,
            STAT_LINES,
            STAT_PENCILS,  // queued pencil pairs
            STAT_TAILS,    // pencil pairs whose ramp is finished in the room of the tail pass
            STAT_WALKS,    // pencil pairs whose ramp is a walk of the map's levels (made by walk_kernel)
            STAT_WALK_NEXT,  // the next item of the walk queue a lane of walk_kernel takes
            STAT_TERMS,      // the terms of the pencil pairs in the term queue
            STAT_UNAPART,    // the pairs of the small records' queue that need the unapart bin's draw (the others of the area queue: the plain draw, from the other end)
            STAT_TAKEN_CLIP,     // the places of the clip queue the small kernel's warps have taken (a warp takes 32)
            STAT_TAKEN_UNAPART,  // and of the unapart queue
            STAT_GENERAL_WHOLE,  // the pairs of the general events by class (their lanes in the masks, not in a queue)
            STAT_GENERAL_CLIP,
            STAT_GENERAL_PLAIN,
            STAT_GENERAL_UNAPART,
            STAT_RETRY,         // the pairs whose own lists were full, handed to the retry (a batch's)
            STAT_MAX_PIECES,
            STAT_MAX_CORNERS,
            STAT_FILTER,         // (8 slots) the joint filter of the warps (profile only), the clip kernels' then the pair classes': calls, support triangles, survivors, stops for want of room
            STAT_UNCERTIFIED = STAT_FILTER + 8,
            STAT_PENCIL,
            STAT_PASSED,
            STAT_OVERFLOW,
            STAT_CONES_MADE,    // the cones the ramp's second part made in all
            STAT_TAIL_ROUNDS,   // the launches of its strips
            STAT_TAIL_SPILLS,   // the pieces and rests of rows put aside for a later launch
            STAT_TAIL_DEFERRED, // the pairs the room of a window could not take (taken in a later window)
            STAT_CLASS,         // the walks of each size of window (4 slots), and below the place each class's next walk takes in the list (4 slots)
            STAT_CURSOR = STAT_CLASS + 4,
            STAT_REDO = STAT_CURSOR + 4,  // the walks whose footprint left their window (taken again by the walk of levels)
            STAT_AGAIN,                   // (2 slots) the walks of the sizes 32 and 64 a first pass in a smaller window did not end (taken again in their own size)
            STAT_OFFSET = STAT_AGAIN + 2, // (4 slots) where the walks of each size of window begin in the list
            STAT_WALK_FROM = STAT_OFFSET + 4,  // the range of the walk queue the walks in hand are (first, count)
            STAT_WALK_N,
            STAT_TAIL_STRIPS,   // the strips with lines of the ramp's second part, in all
            STAT_GROUPS_LAMBERT,  // the groups of 32 slots the parallel beams take: the Lambert events' (first), then the other events'
            STAT_GROUPS_OTHER,
            STAT_RETRIED,       // the pairs the retry read in the lattice's lists (the frame's)
            STAT_RETRIED_SMALL,  // the pairs the first tier of the retry took (the frame's)
            STAT_COUNT
        };
        constexpr int BATCH_STATS = STAT_RETRY + 1;  // the statistics a batch starts from zero (the first of them)

        // Whether a line is an event of the stage, and its kind of kernel; where it is not, what its record says (mapped zero, the reason). `write` is false in the
        // second pass, which asks the same question again for what it needs.
        template <bool write>
        __device__ bool select_check(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const DirectEvents& out, int q, int* kind_out) {
            if (write) {
                out.mapped[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (events.kind[q] != KIND_EVENT) {
                if (write) {
                    out.counts[q] = make_int4(0, 0, 0, REASON_NOT_EVENT);
                }
                return false;
            }
            // An event of a reader's line that has a row reads it, and takes no direct light: the field holds the sources' light.
            // (the Field reader reads the camera's event the same way: the solved field holds the sources' light too)
            if ((lines.flags[q] & PF_READER) != 0 || scene.reader_push == 0) {
                const int row = picture.klass[q];
                if (row == ROW_READ || row == ROW_READ_PRODUCTS || row == ROW_DIRECTIONAL || row == ROW_LANDED || row == ROW_RESPONSE || row == ROW_NARROW || row == ROW_COMPLEMENT) {
                    if (write) {
                        out.counts[q] = make_int4(0, 0, 0, REASON_ROW_READ);
                    }
                    return false;
                }
            }
            const int cell = events.cell[q], piece = events.piece[q];
            const int prow = scene.piece_first[cell] + piece;
            const int material = scene.piece_mat[prow];
            const float* mf = scene.material_f + material_col::F * material;
            const int* mi = scene.material_i + material_col::I * material;
            const bool gltf = mi[material_col::GLTF] != 0;
            const bool transmits = gltf && mf[material_col::TRANSMISSION] > 0.0f;
            *kind_out = DK_LAMBERT;
            if (transmits || (!gltf && mi[material_col::MIRROR] != 0)) {
                // The kernel of a mirror or a glass is zero toward any point or direction: the term is zero, and the CPU's work on it is not done.
                if (write) {
                    out.counts[q] = make_int4(0, 0, 0, REASON_ZERO);
                }
                return false;
            } else if (gltf) {
                const int klass = picture.klass[q];
                if (klass != ROW_DIRECTIONAL && klass != ROW_LANDED && klass != ROW_RESPONSE && klass != ROW_NARROW && klass != ROW_COMPLEMENT) {
                    if (write) {
                        out.counts[q] = make_int4(0, 0, 0, REASON_LOBES);
                    }
                    return false;
                }
                *kind_out = DK_ROUGH;
            }
            return true;
        }

        // First pass: the flag of each line (1: it has an entry), written to the rank array; a line the slots do not hold has none.
        __global__ void select_flag_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture, const __grid_constant__ DirectEvents out) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (q > lines.count) {
                return;
            }
            int kind;
            const bool selected = q < lines.wave[W_FILLED] && select_check<true>(scene, lines, events, picture, out, q, &kind);  // (the place after the last: 0)
            out.rank[q] = selected ? 1 : 0;
        }

        // After the scan: the number of entries.
        __global__ void select_total_kernel(const __grid_constant__ Lines lines, const __grid_constant__ DirectEvents out) {
            *out.queued = out.rank[lines.count];
        }

        // Second pass: the entry of each selected line, at the place its rank gives (the entries are in the order of the lines).
        __global__ void select_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Lines lines, const __grid_constant__ Events events, const __grid_constant__ Picture picture, const __grid_constant__ Queues queues,
                                      const __grid_constant__ Kept kept, const __grid_constant__ DirectEvents out) {
            const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            int kind;
            if (q >= lines.wave[W_FILLED] || !select_check<false>(scene, lines, events, picture, out, q, &kind)) {
                return;
            }
            const int cell = events.cell[q], piece = events.piece[q];
            const int prow = scene.piece_first[cell] + piece;
            const int material = scene.piece_mat[prow];
            const float* mf = scene.material_f + material_col::F * material;
            const int* mi = scene.material_i + material_col::I * material;
            const Placement placement = load_placement(scene, cell);
            const float4 d = lines.direction[q], p = events.point[q], w = events.world[q];
            const float3 direction = to_local_direction(placement, make3(d.x, d.y, d.z));
            const float3 world = make3(w.x, w.y, w.z);
            const float3 base = event_base_colour(scene, cell, piece, world);
            const bool back = events.back[q] != 0;
            const MetSurface m = met_surface(scene, cell, piece, back, make3(p.x, p.y, p.z), world, direction, base);
            const int i = out.rank[q];
            store_surface(out.surface, i, m);
            out.world[i] = pack4(world);
            out.weight[i] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
            out.key[i] = events.key[q];
            out.stream[i] = lines.stream[q];
            out.cover[i] = m.cover;
            // The event is a certified diffuse surface point (Abilities::diffuse_point): one opaque Lambert surface whose patch is found.
            const int row_class = picture.klass[q];
            // (certify_event: no texture, normal map, partial coverage or emission, and the law's normal is the side's own)
            const bool plain = !m.shaded && !m.layout.coat && scene.piece_partial[prow] == 0 && mi[material_col::BASE_TEXTURE] < 0 && mi[material_col::NORMAL_TEXTURE] < 0 &&
                               !(mf[material_col::EMITTED] > 0.0f || mf[material_col::EMITTED + 1] > 0.0f || mf[material_col::EMITTED + 2] > 0.0f);
            const bool certified = kind == DK_LAMBERT && plain && (row_class == ROW_READ || row_class == ROW_READ_PRODUCTS || events.ready[q] == 1);
            // The kernel is the wide part of the response (lobes.cuh wide_kernel): the lines found neither narrow nor a branch.
                // The mapped light of a camera line's first event (Kept::direct): the first repetition starts a sum of it, a later one takes it and makes no pair of the event.
            int fixed = 0;
            if (kept.direct != nullptr && keepable_line(lines, q)) {
                const int pixel = lines.pixel[q];
                if (lines.rep[q] == 0) {
                    kept.direct[pixel] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
                    out.mapped[q].w = 1.0f;  // (the pairs of this line add to the kept sum)
                } else if (kept.direct[pixel].w != 0.0f) {
                    const float4 f = kept.direct[pixel];
                    out.mapped[q] = make_float4(f.x, f.y, f.z, 0.0f);
                    fixed = KIND_FIXED;
                }
            }
        out.kind[i] = kind | (certified ? KIND_CERTIFIED : 0) | fixed | (events.rough[q] << KIND_LINES_SHIFT);
            out.origin[i] = (lines.flags[q] & PF_READER) != 0 ? 1 : 0;
            out.line[i] = q;
            out.cell[i] = cell;
            out.counts[q] = make_int4(0, 0, 0, REASON_NONE);
        }

        // The direct light of the stage's events joins their picture value (Dp of the CPU's camera event, weight 1).
        __global__ void picture_kernel(const __grid_constant__ Picture picture, const __grid_constant__ DirectEvents queue) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= *queue.queued) {
                return;
            }
            const int line = queue.line[i];
            const float4 m = queue.mapped[line];
            float4 v = picture.value[line];
            picture.value[line] = make_float4(v.x + m.x, v.y + m.y, v.z + m.z, v.w);
        }

        // The lists of one thread of the clip and the area kernels.
        // What the clip kernels keep outside the stack frame, a thread's: the two lists of the clipping and the arrays it cuts with. The draws' fans (two lists, 15 kB) are used
        // by the few pairs whose certificate is rejected and by the unapart bins: for the clip a warp has one set that its lanes use in turn, for the unapart draws a thread has its own.
        // What a thread's lists take (the arena's slice of a thread: the lists are made of a warp's, see WarpLists).
        struct PairLists {
            float4 v[2][LIT_VERTS];
            int first[2][LIT_POLYS + 1];
            float4 piece[LIT_POLY_MAX], lit[LIT_POLY_MAX + 1], inside[LIT_POLY_MAX + 1];
        };
        // The lists of the 32 lanes of a warp, interleaved: corner i of lane l at i * 32 + l, a float4 (the warp's lanes that read the same corner read one stretch).
        struct WarpLists {
            float4 v[2][LIT_VERTS * 32];
            int first[2][(LIT_POLYS + 1) * 32];
            float4 piece[LIT_POLY_MAX * 32], lit[(LIT_POLY_MAX + 1) * 32], inside[(LIT_POLY_MAX + 1) * 32];
        };
        static_assert(sizeof(WarpLists) <= 32 * sizeof(PairLists), "a warp's lists take what the lanes' own took (the arena is sized by PairLists)");
        // The lane `slot & 31`'s lists of the warp `slot >> 5` (the arena begins with them), and the arrays it cuts with.
        __device__ __forceinline__ void lane_lists(char* arena, int slot, PolyList* lists, CutArrays* cut) {
            WarpLists& w = reinterpret_cast<WarpLists*>(arena)[slot >> 5];
            const int lane = slot & 31;
            for (int j = 0; j < 2; ++j) {
                lists[j].v = VertView{reinterpret_cast<float*>(w.v[j] + lane), 128, 0};
                lists[j].first = IntView{w.first[j] + lane, 32};
                lists[j].count = 0;
                lists[j].first[0] = 0;
                lists[j].polys = LIT_POLYS;
                lists[j].verts = LIT_VERTS;
            }
            *cut = CutArrays{VertView{reinterpret_cast<float*>(w.piece + lane), 128, 0}, VertView{reinterpret_cast<float*>(w.lit + lane), 128, 0}, VertView{reinterpret_cast<float*>(w.inside + lane), 128, 0}};
        }
        struct PairFans {
            Fan fan[2][FAN_MAX];
        };
        // A thread's own fan lists for the unresolved bin's draw: the draws of the lanes of a warp then go together (a warp's PairFans take them one lane at a time). The fans of the
        // draws counted are at most 36 (the first list; the second list, of the split support, at most 9): a lane whose own lists are full takes the warp's, as it did.
        constexpr int SMALL_FANS_CLEAR = 48, SMALL_FANS_REST = 16;
        struct SmallFans {
            Fan clear[SMALL_FANS_CLEAR];
            Fan rest[SMALL_FANS_REST];
        };

        __device__ __forceinline__ FanList fan_view(Fan* fan, int cap) {
            FanList l;
            l.fan = fan;
            l.count = 0;
            l.cap = cap;
            l.area = 0.0f;
            return l;
        }

        // A pencil pair whose ramp is a walk: the pair (as in the queues), the request and, as the walk goes on, its window (the usable distance and the radius;
        // a negative radius: the walk is done) and its answer (the share, negative where no ramp; the footprint's half). The record goes on to the pair's own
        // shadows, so the walk is not made again.
        struct WalkItem {
            int pair;
            RampRequest request;
            float3 weighted;  // the pair's term times the event's weight, made where the pair was read
            float share, half;
            float limit;
            int radius;
        };

        // A Lambert event (lambert_only) as the direct stage's pairs of a lamp read it: 64 bytes in four 16-byte loads (the point is the queue's world array). law, side:
        // the normals in the world and the key's two halves; base: the colour and the cover; weight: the weight and the flags.
        struct LambertRecord {
            float4 law, side, base, weight;
        };
        constexpr int LR_SHADED = 1, LR_CERTIFIED = 2;

        // The classes of work a general event's pairs are masked by (a mask of the group's lanes a (group, pair)).
        enum MaskClass : int { MC_WHOLE = 0, MC_CLIP, MC_PLAIN, MC_UNAPART, MC_PENCIL, MASK_CLASSES };

        // What the batch's kernels share: the events, the batch's laws, the queues of the two kinds of work and the statistics.
        struct Batch {
            DirectEvents ev;
            float4* kept_direct;    // Kept::direct (null: the mapped light of the first events is not kept) written by the first repetition, by pixel
            const int* pixel;       // Lines::pixel, to find an event's pixel
            int first, count;       // the batch: entries first .. first + count of the queue
            RoughPrepared* laws;    // a rough event's law, an entry each (the slots' prepared laws share this memory while a step runs, so the stage makes its own)
            LambertRecord* records; // a Lambert event's small record (the events whose small flag is set), an entry each
            char* small;            // 1: the pairs of this event read its record
            unsigned* masks;        // the general events' pairs of each class of work (a mask of the group's lanes for each group and pair), MASK_CLASSES arrays of mask_stride
            int mask_stride;
            int* whole_queue;       // the small records' pairs: (entry - first) * pairs + pair of each pair of that class
            int* clip_queue;
            int* area_queue;       // ... the plain area draws from the front, the unapart bins' (STAT_UNAPART) from the back (queue_cap places)
            int queue_cap;
            WalkItem* walk_queue;  // the pencil pairs whose ramp is a walk: the pair and what the walk reads
            int* walk_list;        // the walks of a launch by the size of their window
            int* walk_chunks;      // the count of each class of window in each chunk of the walk queue (then the first place in the class's list)
            int* walk_redo;        // the walks whose footprint left their window
            int* walk_again;       // the walks a first pass did not end, by the place of their class in walk_list (the retry list's memory: the tail's rounds come after)
            unsigned* read_mask;   // for each group of 32 events and beam: the lanes whose pencil pair has a term (in the term queue from term_at, in lane order)
            int* term_at;
            unsigned* open_mask;   // ... and the lanes among them whose patch leaves the pair to the map's look-up
            float4* term_queue;    // the term of a pencil pair (the kernel toward the beam's target times its radiance)
            int* slot_class;       // the parallel beams' view of the batch's events: the kind of each (0 none, 1 Lambert, 2 other), the scans of the two kinds' flags,
            int* slot_rank;        // and the event of each slot (-1: none)
            int* slot_event;
            int* tail_item;        // the walks whose ramp needs the receiver's own shadows
            int* retry_item;       // the walks a window of the ramp's second part could not take (the next round's input)
            char* arena;           // the lists of the kernels that need them (the frame's budget holds them, not the stack): PairLists a thread, then PairFans a warp (clip) or PairFans a thread (unapart)
            std::size_t fans_at;   // where the clip's PairFans begin in the arena
            std::size_t smalls_at;  // where the clip's SmallFans (a thread's own fan lists) begin
            int* overflow_pair;    // the pairs (as in the queues) whose own lists were full, and what each was (OVERFLOW_*): the retry reads them in the lattice's lists
            char* overflow_kind;
            int retry_polys, retry_verts, retry_fans;  // the capacities of the retry's lists (pieces, their corners, fans) and the bytes of one slice of the arena that holds them
            std::size_t retry_bytes, tier1_bytes;  // (the slices of the second and the first tier of the retry)
            int* pair_of;          // the pair (as in the queues) a line belongs to if its result is the share of a pencil pair (the ramp), else -1 (a mapped lamp's pair) or -2 (a connection)
            Segments segments;     // the lines of the batch (a pair at most one)
            float4* contribution;  // what each line adds where it passes
            int* line_of;          // and the event's line it adds to
            int* stats;
            int* tally;            // the joint filter's counters (STAT_FILTER) where the profile asks, else null
            float4* sky_events;    // the sky's broad part (scene.sky_broad): two a event, the point and the shift's two numbers, the law's normal (SkyDraws)
            float4* sky_directions;  // SKY_CHUNK draws' directions (sky_directions_kernel)
            unsigned* sky_bits;    // a bit a draw (event * draws + draw): the sky is seen along it
            int* sky_list;         // the events with at least one seen bit: the small records' (from 0) and the others' (from sky_list_size)
            int* sky_count;        // how many of each (two ints)
            int sky_list_size;     // the places of each list (the batch's events)
            int pairs;
        };

        // The events of the batch there are (the batch's own count is what it can hold: its kernels are launched for that and the surplus threads return).
        __device__ int batch_events(const Batch& b) {
            return max(0, min(b.count, *b.ev.queued - b.first));
        }

        __device__ void load_event_into(const SceneView& scene, const Batch& b, int i, DirectEvent* out) {
            DirectEvent& e = *out;
            const int entry = b.first + i;
            e.m = load_surface(scene, b.ev.surface, entry);
            e.xw = unpack3(b.ev.world[entry]);
            e.weight = unpack3(b.ev.weight[entry]);
            e.key = b.ev.key[entry];
            e.stream = b.ev.stream[entry];
            e.sample = b.ev.sample + static_cast<std::uint64_t>(b.ev.line_rep[b.ev.line[entry]]);
            e.kind = b.ev.kind[entry] & KIND_MASK;
            e.certified = (b.ev.kind[entry] & KIND_CERTIFIED) != 0;
            e.wide = wide_set(scene, e.m, b.ev.kind[entry] >> KIND_LINES_SHIFT);
            e.place = load_placement(scene, b.ev.cell[entry]);
            e.cell = b.ev.cell[entry];
            e.law = b.laws + i;
        }

        __device__ DirectEvent load_event(const SceneView& scene, const Batch& b, int i) {
            DirectEvent e;
            load_event_into(scene, b, i, &e);
            return e;
        }

        // What a batch makes once for each of its events: the rough law of a rough event, and for a Lambert event whose kernel is the cosine law of its colour
        // (lambert_only) the small record its pairs read (small = 1).
        __global__ void law_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= batch_events(b)) {
                return;
            }
            const int kind = b.ev.kind[b.first + i] & KIND_MASK;
            b.small[i] = 0;
            if (kind == DK_ROUGH) {
                const MetSurface m = load_surface(scene, b.ev.surface, b.first + i);
                b.laws[i] = rough_prepare(scene, m.metallic, m.roughness, m.base, m.law, -1.0f * m.along);
            } else if (kind == DK_LAMBERT) {
                const DirectEvent e = load_event(scene, b, i);
                if (lambert_only(e)) {
                    const LambertEvent l = lambert_event(e);
                    LambertRecord r;
                    r.law = make_float4(l.law_normal.x, l.law_normal.y, l.law_normal.z, __uint_as_float(static_cast<unsigned>(e.key)));
                    r.side = make_float4(l.side_normal.x, l.side_normal.y, l.side_normal.z, __uint_as_float(static_cast<unsigned>(e.key >> 32)));
                    r.base = make_float4(l.base.x, l.base.y, l.base.z, l.cover);
                    r.weight = make_float4(e.weight.x, e.weight.y, e.weight.z, __int_as_float((l.shaded ? LR_SHADED : 0) | (e.certified ? LR_CERTIFIED : 0)));
                    b.records[i] = r;
                    b.small[i] = 1;
                }
            }
        }

        // The event of a small record (its point is the queue's).
        // (written where the caller says: a warp's shared memory, not a frame)
        __device__ void load_view_into(const Batch& b, int i, LambertView* out) {
            const LambertRecord r = b.records[i];
            const float4 w = b.ev.world[b.first + i];
            LambertView& v = *out;
            v.xw = make3(w.x, w.y, w.z);
            v.weight = make3(r.weight.x, r.weight.y, r.weight.z);
            v.key = (static_cast<std::uint64_t>(__float_as_uint(r.side.w)) << 32) | __float_as_uint(r.law.w);
            const int flags = __float_as_int(r.weight.w);
            v.certified = (flags & LR_CERTIFIED) != 0;
            v.l.law_normal = make3(r.law.x, r.law.y, r.law.z);
            v.l.side_normal = make3(r.side.x, r.side.y, r.side.z);
            v.l.base = make3(r.base.x, r.base.y, r.base.z);
            v.l.cover = r.base.w;
            v.l.shaded = (flags & LR_SHADED) != 0;
        }

        __device__ LambertView load_view(const Batch& b, int i) {
            LambertView v;
            load_view_into(b, i, &v);
            return v;
        }

        // The work a pair counted (the CPU's statistics, see direct.cuh) added to its line's: only when a comparison asks for them.
        __device__ void flush_work(const Batch& b, int line, const int* work, int count_work, int rows = WORK_ROW) {
            if (count_work) {
                for (int k = 0; k < rows; ++k) {
                    if (work[k] != 0) {
                        atomicAdd(b.ev.work + WORK_ROW * line + k, work[k]);
                    }
                }
            }
        }

        __device__ void add_value(const DirectEvents& ev, int line, float3 v) {
            walk_add_real(WC_DIRECT_TOTAL, v.x + v.y + v.z);
            atomicAdd(&ev.mapped[line].x, v.x);
            atomicAdd(&ev.mapped[line].y, v.y);
            atomicAdd(&ev.mapped[line].z, v.z);
        }

        // A mapped lamp's pair value: added to its event, and, in the first repetition, to the sum Kept::direct holds for the first event of its pixel (started at the select).
        __device__ void add_pair_value(const Batch& b, int line, float3 v) {
            add_value(b.ev, line, v);
            if (b.kept_direct != nullptr && b.ev.mapped[line].w != 0.0f) {
                float4* sum = b.kept_direct + b.pixel[line];
                atomicAdd(&sum->x, v.x);
                atomicAdd(&sum->y, v.y);
                atomicAdd(&sum->z, v.z);
            }
        }

        // The line a pair asks for goes to the batch's queue: what it adds where it passes, and the event it adds to.
        __device__ void push_line_at(const Batch& b, int at, int line, const LineRequest& request, int pair) {
            b.segments.start[at] = make_float4(request.start.x, request.start.y, request.start.z, 0.0f);
            b.segments.target[at] = make_float4(request.target.x, request.target.y, request.target.z, 0.0f);
            b.contribution[at] = make_float4(request.contribution.x, request.contribution.y, request.contribution.z, 0.0f);
            b.line_of[at] = line;
            b.pair_of[at] = pair;
        }

        __device__ void push_line(const Batch& b, int line, const LineRequest& request, int pair) {
            push_line_at(b, atomicAdd(b.stats + STAT_LINES, 1), line, request, pair);
        }

        // The identity of a pair's result (the verifying build): the event's key, the pair, and the draw (-1: the pair's own). The keys are the same from one run to another; the entries' places are not.
        __device__ __forceinline__ std::uint64_t pair_id(std::uint64_t key, int pair, int draw) {
            return mix64(key ^ (0x9E3779B97F4A7C15ULL * (static_cast<std::uint64_t>(pair) + 1ULL)) ^ (0xC2B2AE3D27D4EB4FULL * (static_cast<std::uint64_t>(draw + 2))));
        }
#ifdef BCU_R32V
        // (the verifying build: what a pair or a draw of a pair ended with, by its bits and its identity: the sum of the hashes and their number, the same for any order the results come in)
        __device__ unsigned long long g_pair_check[2];
        __device__ void pair_note(std::uint64_t id, PairStatus status, const Unresolved& d) {
            std::uint64_t h = mix64(id ^ 0x5851F42D4C957F2DULL);
            h = mix64(h ^ static_cast<std::uint64_t>(status));
            h = mix64(h ^ ((static_cast<std::uint64_t>(__float_as_uint(d.value.x)) << 32) | __float_as_uint(d.value.y)));
            h = mix64(h ^ __float_as_uint(d.value.z) ^ (d.has_line ? 0x100000000ULL : 0ULL));
            if (d.has_line) {
                h = mix64(h ^ ((static_cast<std::uint64_t>(__float_as_uint(d.line.start.x)) << 32) | __float_as_uint(d.line.start.y)));
                h = mix64(h ^ ((static_cast<std::uint64_t>(__float_as_uint(d.line.start.z)) << 32) | __float_as_uint(d.line.target.x)));
                h = mix64(h ^ ((static_cast<std::uint64_t>(__float_as_uint(d.line.target.y)) << 32) | __float_as_uint(d.line.target.z)));
                h = mix64(h ^ ((static_cast<std::uint64_t>(__float_as_uint(d.line.contribution.x)) << 32) | __float_as_uint(d.line.contribution.y)));
                h = mix64(h ^ __float_as_uint(d.line.contribution.z));
            }
            atomicAdd(&g_pair_check[0], h);
            atomicAdd(&g_pair_check[1], 1ULL);
        }
#endif

        // What a pair ended with: its value is added, its line (if any) queued, a pair not read is counted. (`id`: its identity, for the verifying build.)
        __device__ void settle(const Batch& b, int line, PairStatus status, const Unresolved& done, int pair = -1, std::uint64_t id = 0) {
#ifdef BCU_R32V
            pair_note(id, status, done);
#else
            (void)id;
#endif
            if (status == PAIR_DONE) {
                add_pair_value(b, line, done.value);
                if (done.has_line) {
                    push_line(b, line, done.line, pair);
                }
            } else if (status == PAIR_PENDING) {
                atomicAdd(&b.ev.counts[line].y, 1);
            } else {
                walk_add(WC_OVF_PAIRS, 1);
                atomicAdd(&b.ev.counts[line].z, 1);
                atomicAdd(b.stats + STAT_PASSED, 1);
            }
        }

        // The work of a pair of each class, for an event of either form (a LambertView of a small record, a DirectEvent of the general events): the pair `pair` of the
        // batch's event i.
        // A bin nothing reaches: the moment of the whole bin, no lists.
        template <class Event>
        __device__ void whole_pair(const SceneView& scene, const Batch& b, const Event& e, int i, int pair, int count_work) {
            const int line = b.ev.line[b.first + i];
            int k;
            const int cell = pair_cell(scene, pair, &k);
            PairClass klass;
            const PairGeometry g = pair_geometry(scene, e.xw, cell, k, &klass);
            const int first[2] = {0, 3};
            Unresolved done{};
            int work[PAIR_WORK] = {};
            const PairStatus status = pair_pieces(scene, e, cell, k, g, PieceSet{vert_view(g.bin), int_view(first), 1}, work, &done.value);
            flush_work(b, line, work, count_work, PAIR_WORK);
            settle(b, line, status, done, -1, pair_id(e.key, pair, -1));
        }

        // A bin to be clipped by the support triangles that reach it: the lists are the slice `slot` of the arena (the thread's). `e` is null for a lane of the warp that has no pair:
        // the pairs of the warp whose certificate is rejected take the warp's fans in turn (`team`: the lanes of the warp that are here).
        // A pair whose own lists were full is not read here: it is handed to the retry (which reads it in lists as large as the lattice can fill), as an entry of the queue and
        // its kind (OVERFLOW_GENERAL: a general event's pair; OVERFLOW_UNAPART: the unapart bin's draw, else the clipped bin).
        // The blocks of 64 threads an SM the small records' clip kernel runs: a thread's lists and frame (the arena slice and the stack, about 2 KB in use a pair, more where a bin is
        // unresolved: the draw's frame and its fan lists) are its own memory in the caches, and the resident threads' together must fit them. A scene with an excluded ball can
        // have unresolved pairs: round 29 sweep on a 3090 (big_lamp, the stage in ms for 1, 2, 3, 4 blocks an SM): 184, 133, 137, 151 (two were best then); with the pair's lists
        // interleaved by lane (round 33) four are: round 34, the read in ms for 2, 3, 4 blocks, the runs interleaved: big_lamp P5 103, 93, 91, P8 123, 109, 106, R3 99, 91, 91;
        // enclosure P5 49, 46, 45, P8 51, 47, 46, R3 59, 55, 53; the other four scenes with clipped bins the same at all three.
        constexpr int CLIP_BLOCKS_UNRESOLVED = 4, CLIP_BLOCKS_PLAIN = 4;
        constexpr char OVERFLOW_GENERAL = 1, OVERFLOW_UNAPART = 2;
        // The kind of a queue place of the retry: bit 0 a general event's, bit 1 an unapart bin's, bits 2 to 6 the draw to go on from (a key dq up to 16 has draws up to 15), bit 7 read in the first tier.
        constexpr int RETRY_DRAW_SHIFT = 2, RETRY_DRAW_MASK = 31;
        constexpr unsigned RETRY_TIER_ONE_DONE = 0x80u;
        // The sizes of a retry's lists (pieces, their corners, the fans) and the bytes of the slice that holds them.
        struct RetryShape {
            int polys, verts, fans;
        };
        // The first tier of the retry (a thread an item): lists of what the pairs reach (the eighteen scenes' most: 68 pieces, 275 corners), with room above; what does not fit goes to the second tier,
        // the lattice's lists.
        constexpr int RETRY_SMALL_POLYS = 128, RETRY_SMALL_VERTS = 512;
        __host__ __device__ constexpr std::size_t retry_slice_bytes(int polys, int verts, int fans) {
            return (2 * (static_cast<std::size_t>(verts) * sizeof(float4) + (static_cast<std::size_t>(polys) + 1) * sizeof(int) + 16) + 2 * static_cast<std::size_t>(fans) * sizeof(Fan) + static_cast<std::size_t>(3 * LIT_POLY_MAX + 2) * sizeof(float4) + 64 + 255) &
                   ~static_cast<std::size_t>(255);
        }

        // The key dq: a pair's unresolved bin is drawn `queries` times (the key of each its own) and the draws averaged (LightMaps::direct's `averaged`): each draw is settled as it is made,
        // its value and its line's contribution times 1 / queries. A pair whose draw j overflowed the lists is handed to the retry from the draw j on (`first` in the kind's bits 2 and up).
        __device__ void settle_scaled(const Batch& b, int line, PairStatus status, Unresolved done, float factor, int pair = -1, std::uint64_t id = 0) {
            if (factor != 1.0f) {
                done.value = factor * done.value;
                done.line.contribution = factor * done.line.contribution;
            }
            settle(b, line, status, done, pair, id);
        }
        // The draws `first` to `queries - 1` of a pair made by one thread (`draw(key, Unresolved*)` is one); the index of the first that did not end (the work it counted taken back), or -1.
        template <class Draw>
        __device__ int draw_queries(const Batch& b, int line, int first, int queries, std::uint64_t key, Draw draw, int* work, PairStatus* failed, int pair = -1, int pair_index = 0) {
            const float factor = queries > 1 ? 1.0f / static_cast<float>(queries) : 1.0f;
            for (int j = first; j < queries; ++j) {
                int before[PAIR_WORK];
                for (int w = 0; w < PAIR_WORK; ++w) {
                    before[w] = work[w];
                }
                Unresolved d{};
                const PairStatus status = draw(query_key(key, j), &d);
                if (status != PAIR_DONE) {
                    for (int w = 0; w < PAIR_WORK; ++w) {
                        work[w] = before[w];
                    }
                    *failed = status;
                    return j;
                }
                settle_scaled(b, line, status, d, factor, pair, pair_id(key, pair_index, j));
            }
            return -1;
        }
        __device__ void hand_to_retry(const Batch& b, int i, int pair, char kind, int first_query = 0) {
            const int at = atomicAdd(b.stats + STAT_RETRY, 1);
            b.overflow_pair[at] = i * b.pairs + pair;
            b.overflow_kind[at] = static_cast<char>(kind | (first_query << RETRY_DRAW_SHIFT));
        }
        template <class Event>
        __device__ constexpr char general_kind() {
            return std::is_same<Event, DirectEvent>::value ? OVERFLOW_GENERAL : 0;
        }

        template <class Event>
        __device__ void clip_pair(const SceneView& scene, const Batch& b, const Event* e, int i, int pair, int slot, int count_work, unsigned team, Candidates* cand = nullptr) {
            PolyList lists[2];
            CutArrays mine_cut;
            lane_lists(b.arena, slot, lists, &mine_cut);
            Unresolved done{};
            int work[PAIR_WORK] = {};
            PairStatus status = PAIR_DONE;
            bool unresolved = false, clipped = false;
            int budget = 0, line = 0, k = 0, cell = 0;
            PairGeometry g{};
            if (e != nullptr) {
                line = b.ev.line[b.first + i];
                cell = pair_cell(scene, pair, &k);
                PairClass klass;
                g = pair_geometry(scene, e->xw, cell, k, &klass);
                status = pair_clipped_first(scene, *e, cell, k, g, lists, &mine_cut, work, &done, &unresolved, &budget, &clipped, cand);
            }
            // The unresolved lanes draw together, each in its own lists (round 0); the lanes whose lists were full (the work they counted is taken back) go one at a time in the warp's
            // lists. One call of the draw serves both: the lanes that draw in a round are `doing`. The key dq makes the draw `queries` times (a key of its own each), every draw
            // settled as it ends with its 1 / queries; the first draw that even the warp's lists did not hold (`failed_at`) takes the pair to the retry from that draw on.
            const int queries = scene.direct_queries;
            const float factor = 1.0f / static_cast<float>(queries);
            int failed_at = -1;
            DrawCache cache;  // (what the pair's draws made of the domain in the lane's own lists, once)
            cache_reset(&cache);
            for (int query = 0; query < queries; ++query) {
                const std::uint64_t key = query_key(e != nullptr ? e->key : 0ull, query);
                bool overflowed = false, own_lists = true;
                unsigned doing = __ballot_sync(team, unresolved && failed_at < 0), redo = 0u;
                while (doing != 0u) {
                    if (((doing >> (threadIdx.x & 31u)) & 1u) != 0u) {
                        int before[PAIR_WORK];
                        for (int w = 0; w < PAIR_WORK; ++w) {
                            before[w] = work[w];
                        }
                        SmallFans& own = reinterpret_cast<SmallFans*>(b.arena + b.smalls_at)[slot];
                        PairFans& shared = reinterpret_cast<PairFans*>(b.arena + b.fans_at)[slot >> 5];
                        FanList fans[2] = {own_lists ? fan_view(own.clear, SMALL_FANS_CLEAR) : fan_view(shared.fan[0], FAN_MAX),
                                           own_lists ? fan_view(own.rest, SMALL_FANS_REST) : fan_view(shared.fan[1], FAN_MAX)};
                        Unresolved again{};
                        const PairStatus drawn = pair_clipped_rest(scene, *e, cell, k, g, lists, budget, clipped, fans, work, &again, key, own_lists ? &cache : nullptr);
                        if (drawn == PAIR_DONE) {
                            settle_scaled(b, line, drawn, again, factor, -1, pair_id(e->key, pair, query));
                        } else {
                            for (int w = 0; w < PAIR_WORK; ++w) {
                                work[w] = before[w];
                            }
                            cache_reset(&cache);  // (the lane's own lists hold what the failed draw left)
                            if (own_lists && drawn == PAIR_OVERFLOW) {
                                overflowed = true;
                            } else {
                                failed_at = query;
                            }
                        }
                    }
                    __syncwarp(team);
                    if (own_lists) {
                        redo = __ballot_sync(team, overflowed);
                        own_lists = false;
                    } else {
                        redo &= redo - 1u;
                    }
                    doing = redo & (~redo + 1u);
                }
            }
            if (e != nullptr) {
                // The largest lists the clipping reached (the lists' capacities are sized from these).
                atomicMax(b.stats + STAT_MAX_PIECES, lists[0].count);
                atomicMax(b.stats + STAT_MAX_CORNERS, lists[0].first[lists[0].count]);
                if (status == PAIR_OVERFLOW || failed_at == 0) {
                    hand_to_retry(b, i, pair, general_kind<Event>());
                } else {
                    flush_work(b, line, work, count_work, PAIR_WORK);
                    if (failed_at > 0) {
                        hand_to_retry(b, i, pair, general_kind<Event>(), failed_at);
                    } else if (!unresolved) {
                        settle(b, line, status, done, -1, pair_id(e->key, pair, -1));
                    }
                }
            }
        }

        // A pair whose bin has no support certificate at all (the plain area draw of the whole bin and the line it asks): no lists.
        template <class Event>
        __device__ void plain_pair(const SceneView& scene, const Batch& b, const Event& e, int i, int pair, int count_work) {
            const int line = b.ev.line[b.first + i];
            int k;
            const int cell = pair_cell(scene, pair, &k);
            PairClass klass;
            const PairGeometry g = pair_geometry(scene, e.xw, cell, k, &klass);
            int work[PAIR_WORK] = {};
            PairStatus failed = PAIR_DONE;
            const int bad = draw_queries(b, line, 0, scene.direct_queries, e.key,
                                         [&](std::uint64_t key, Unresolved* out) {
                                             work[6] += 1;
                                             return plain_draw(scene, e, cell, k, g, work, out, key);
                                         },
                                         work, &failed, -1, pair);
            flush_work(b, line, work, count_work, PAIR_WORK);
            if (bad >= 0) {
                settle(b, line, failed, Unresolved{}, -1, pair_id(e.key, pair, bad));
            }
        }

        // A pair whose whole bin has a certificate but a ball of the excluded cell is not apart from it: the unresolved bin's draw (the projected draw, the split support) with
        // the fans of the slice `slot` of the arena.
        template <class Event>
        __device__ void unapart_pair(const SceneView& scene, const Batch& b, const Event& e, int i, int pair, int slot, int count_work) {
            const int line = b.ev.line[b.first + i];
            int k;
            const int cell = pair_cell(scene, pair, &k);
            PairClass klass;
            const PairGeometry g = pair_geometry(scene, e.xw, cell, k, &klass);
            int budget;
            support_certified(scene, cell, k, &budget);
            const int first_corner[2] = {0, 3};
            PairFans& mine_fans = reinterpret_cast<PairFans*>(b.arena)[slot];
            FanList fans[2] = {fan_view(mine_fans.fan[0], FAN_MAX), fan_view(mine_fans.fan[1], FAN_MAX)};
            DrawCache cache;
            cache_reset(&cache);
            int work[PAIR_WORK] = {};
            PairStatus failed = PAIR_DONE;
            const int bad = draw_queries(b, line, 0, scene.direct_queries, e.key,
                                         [&](std::uint64_t key, Unresolved* out) { return pair_unresolved(scene, e, cell, k, g, PieceSet{vert_view(g.bin), int_view(first_corner), 1}, true, budget, fans, work, out, key, &cache); },
                                         work, &failed, -1, pair);
            if (bad == 0) {
                hand_to_retry(b, i, pair, static_cast<char>(OVERFLOW_UNAPART | general_kind<Event>()));
                return;
            }
            flush_work(b, line, work, count_work, PAIR_WORK);
            if (bad > 0) {
                hand_to_retry(b, i, pair, static_cast<char>(OVERFLOW_UNAPART | general_kind<Event>()), bad);
            }
        }

        // The pairs whose own lists were full, read again one at a time (a block of one thread a slice of the arena) in lists as large as the lattice can fill: the pieces
        // are at most the lattice's cells (more is rejected), a piece has at most LIT_POLY_MAX corners and a fan list at most the corners of the pieces. The result is the pair's
        // own: where even these are full (a piece with more corners) the pair is counted as not read, as ever.
        // Returns -1 where the pair is settled (read, or counted as not read in the last tier), else (the first tier only: a list was full) the draw the second tier goes on from; what the first tier
        // settled or counted stays, and nothing of the work of a pair it hands over whole (draw 0) is counted.
        template <class Event>
        __device__ int retry_pair(const SceneView& scene, const Batch& b, const Event& e, int i, int pair, bool unapart, int first_query, char* slice, int count_work, RetryShape shape, bool last_tier, int lanes = 1, int lane = 0) {
            const int line = b.ev.line[b.first + i];
            int k;
            const int cell = pair_cell(scene, pair, &k);
            PairClass klass;
            const PairGeometry g = pair_geometry(scene, e.xw, cell, k, &klass);
            const std::size_t verts = static_cast<std::size_t>(shape.verts), polys = static_cast<std::size_t>(shape.polys) + 1, fans_n = static_cast<std::size_t>(shape.fans);
            std::size_t at = 0;
            const auto carve_slice = [&](std::size_t bytes) {
                at = (at + 15) & ~static_cast<std::size_t>(15);
                void* p = slice + at;
                at += bytes;
                return p;
            };
            // (`slice` is the region of `lanes` threads, whose lists and cut arrays are interleaved as a warp's are; lanes = 1: one thread's own, plain)
            const std::size_t L = static_cast<std::size_t>(lanes);
            const auto corners = [&](std::size_t n) { return VertView{static_cast<float*>(carve_slice(n * sizeof(float4) * L)) + 4 * lane, 4 * lanes, 0}; };
            CutArrays cut_arrays;
            cut_arrays.piece = corners(LIT_POLY_MAX);
            cut_arrays.lit = corners(LIT_POLY_MAX + 1);
            cut_arrays.inside = corners(LIT_POLY_MAX + 1);
            CutArrays* const cut = &cut_arrays;
            PolyList lists[2];
            for (int j = 0; j < 2; ++j) {
                lists[j].v = corners(verts);
                lists[j].first = IntView{static_cast<int*>(carve_slice(polys * sizeof(int) * L)) + lane, lanes};
                lists[j].count = 0;
                lists[j].polys = shape.polys;
                lists[j].verts = shape.verts;
                lists[j].first[0] = 0;
            }
            FanList fans[2];
            for (int j = 0; j < 2; ++j) {
                fans[j] = fan_view(static_cast<Fan*>(carve_slice(fans_n * sizeof(Fan) * L)) + static_cast<std::size_t>(lane) * fans_n, shape.fans);
            }
            Unresolved done{};
            int work[PAIR_WORK] = {}, skipped[PAIR_WORK] = {};  // (`skipped`: the work of the clipping read again for a pair whose first draws were settled, counted then)
            int budget = 0;
            const int queries = scene.direct_queries;
            PairStatus failed = PAIR_DONE;
            int bad = -1;
            DrawCache cache;
            cache_reset(&cache);
            bool in_draws = unapart;  // (`bad` is a draw's number: the draws failed, not the clipping)
            if (unapart) {
                support_certified(scene, cell, k, &budget);
                const int first_corner[2] = {0, 3};
                bad = draw_queries(b, line, first_query, queries, e.key,
                                   [&](std::uint64_t key, Unresolved* out) { return pair_unresolved(scene, e, cell, k, g, PieceSet{vert_view(g.bin), int_view(first_corner), 1}, true, budget, fans, work, out, key, &cache); },
                                   work, &failed, -1, pair);
            } else {
                bool unresolved = false, clipped = false;
                const PairStatus status = pair_clipped_first(scene, e, cell, k, g, lists, cut, first_query > 0 ? skipped : work, &done, &unresolved, &budget, &clipped);
                if (unresolved) {
                    in_draws = true;
                    bad = draw_queries(b, line, first_query, queries, e.key,
                                       [&](std::uint64_t key, Unresolved* out) { return pair_clipped_rest(scene, e, cell, k, g, lists, budget, clipped, fans, work, out, key, &cache); }, work,
                                       &failed, -1, pair);
                } else if (first_query == 0 || status != PAIR_DONE) {
                    failed = status;
                    bad = status == PAIR_DONE ? -2 : 0;
                    if (status == PAIR_DONE) {
                        settle(b, line, status, done, -1, pair_id(e.key, pair, -1));
                    }
                }
                atomicMax(b.stats + STAT_MAX_PIECES, lists[0].count);
                atomicMax(b.stats + STAT_MAX_CORNERS, lists[0].first[lists[0].count]);
            }
            if (bad >= 0 && !last_tier && failed == PAIR_OVERFLOW) {
                // A list of this tier was full: the second tier goes on from the draw that failed (from `first_query` where the clipping failed); the work of a pair handed over whole is not counted here.
                const int resume = in_draws ? bad : first_query;
                if (resume > first_query) {
                    flush_work(b, line, work, count_work, PAIR_WORK);
                }
                return resume;
            }
            flush_work(b, line, work, count_work, PAIR_WORK);
            if (bad >= 0) {
                settle(b, line, failed, Unresolved{}, -1, pair_id(e.key, pair, bad));
            }
            return -1;
        }

        // The first tier: a thread an item (the places of the queue n, n + threads, ...), each with a slice of the arena sized to what the pairs reach. An item that was read is marked; one whose list was
        // full is left to the second tier from the draw that failed.
        __global__ void retry_small_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            const int count = min(b.stats[STAT_RETRY], b.queue_cap);
            const int me = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), threads = static_cast<int>(gridDim.x * blockDim.x);
            char* const slice = b.arena + static_cast<std::size_t>(me >> 5) * 32 * b.tier1_bytes;  // (the region of the warp's 32 threads, their lists interleaved)
            const RetryShape shape{RETRY_SMALL_POLYS, RETRY_SMALL_VERTS, RETRY_SMALL_VERTS};
            for (int at = me; at < count; at += threads) {
                const int t = b.overflow_pair[at], i = t / b.pairs, pair = t % b.pairs;
                const unsigned kind = static_cast<unsigned char>(b.overflow_kind[at]);
                const int first_query = static_cast<int>((kind >> RETRY_DRAW_SHIFT) & RETRY_DRAW_MASK);
                atomicAdd(b.stats + STAT_RETRIED_SMALL, 1);
                int resume;
                if ((kind & OVERFLOW_GENERAL) != 0) {
                    resume = retry_pair(scene, b, load_event(scene, b, i), i, pair, (kind & OVERFLOW_UNAPART) != 0, first_query, slice, count_work, shape, false, 32, me & 31);
                } else {
                    resume = retry_pair(scene, b, load_view(b, i), i, pair, (kind & OVERFLOW_UNAPART) != 0, first_query, slice, count_work, shape, false, 32, me & 31);
                }
                const unsigned marked = resume < 0 ? (kind | RETRY_TIER_ONE_DONE) : ((kind & ~(static_cast<unsigned>(RETRY_DRAW_MASK) << RETRY_DRAW_SHIFT)) | (static_cast<unsigned>(resume) << RETRY_DRAW_SHIFT));
                b.overflow_kind[at] = static_cast<char>(marked);
            }
        }

        // The second tier: what the first did not read, in lists as large as the lattice can fill, a block of one thread each (as many blocks as the arena has slices).
        __global__ void retry_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            const int count = min(b.stats[STAT_RETRY], b.queue_cap);
            char* const slice = b.arena + static_cast<std::size_t>(blockIdx.x) * b.retry_bytes;
            const RetryShape shape{b.retry_polys, b.retry_verts, b.retry_fans};
            for (int at = static_cast<int>(blockIdx.x); at < count; at += static_cast<int>(gridDim.x)) {
                const int t = b.overflow_pair[at], i = t / b.pairs, pair = t % b.pairs;
                const unsigned kind = static_cast<unsigned char>(b.overflow_kind[at]);
                if ((kind & RETRY_TIER_ONE_DONE) != 0u) {
                    continue;
                }
                const int first_query = static_cast<int>((kind >> RETRY_DRAW_SHIFT) & RETRY_DRAW_MASK);
                atomicAdd(b.stats + STAT_RETRIED, 1);
                if ((kind & OVERFLOW_GENERAL) != 0) {
                    retry_pair(scene, b, load_event(scene, b, i), i, pair, (kind & OVERFLOW_UNAPART) != 0, first_query, slice, count_work, shape, true);
                } else {
                    retry_pair(scene, b, load_view(b, i), i, pair, (kind & OVERFLOW_UNAPART) != 0, first_query, slice, count_work, shape, true);
                }
            }
        }

        // The small records' pairs: one thread a pair of the class's queue (the lists, where the class has them, are the slice of the thread's own: a thread takes the
        // pairs n, n + threads, ...). A queue's place t is (entry - first) * pairs + pair.
        __global__ void whole_small_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            const int count = b.stats[STAT_WHOLE];
            for (int at = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); at < count; at += static_cast<int>(gridDim.x * blockDim.x)) {
                const int t = b.whole_queue[at];
                const int i = t / b.pairs;
                whole_pair(scene, b, load_view(b, i), i, t % b.pairs, count_work);
            }
        }

        // The queue's places are taken 32 at a time by the warps (a lane a pair) as they come, so a warp that had long pairs does not keep the places behind them.
        __global__ void clip_small_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            __shared__ int survivors[4][SURVIVORS];
            const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), lane = static_cast<int>(threadIdx.x & 31u);
            const int count = b.stats[STAT_CLIP];
            for (;;) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(b.stats + STAT_TAKEN_CLIP, 32);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (base >= count) {
                    break;
                }
                LambertView view{};
                int t = 0;
                const bool have = base + lane < count;
                float3 lo = make3(0.0f, 0.0f, 0.0f), hi = lo;
                if (have) {
                    t = b.clip_queue[base + lane];
                    view = load_view(b, t / b.pairs);
                    int k;
                    const int cell = pair_cell(scene, t % b.pairs, &k);
                    PairClass klass;
                    reach_bounds(pair_geometry(scene, view.xw, cell, k, &klass).bin, view.xw, &lo, &hi);
                }
                // (the 32 pairs of a chunk are neighbours in the queue: one filter of the support for the warp; a statistics run goes the old way)
                Candidates cand = filter_support(scene, have && count_work == 0, lo, hi, survivors[threadIdx.x >> 5], b.tally);
                clip_pair(scene, b, have ? &view : nullptr, t / b.pairs, t % b.pairs, slot, count_work, 0xffffffffu, count_work == 0 ? &cand : nullptr);
            }
        }

        __global__ void BCU_CAP_PLAIN_SMALL plain_small_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            const int count = b.stats[STAT_AREA];
            for (int at = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); at < count; at += static_cast<int>(gridDim.x * blockDim.x)) {
                const int t = b.area_queue[at];
                const int i = t / b.pairs;
                plain_pair(scene, b, load_view(b, i), i, t % b.pairs, count_work);
            }
        }

        __global__ void unapart_small_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), lane = static_cast<int>(threadIdx.x & 31u);
            const int count = b.stats[STAT_UNAPART];
            for (;;) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(b.stats + STAT_TAKEN_UNAPART, 32);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (base >= count) {
                    break;
                }
                if (base + lane < count) {
                    const int t = b.area_queue[b.queue_cap - 1 - (base + lane)];
                    const int i = t / b.pairs;
                    unapart_pair(scene, b, load_view(b, i), i, t % b.pairs, slot, count_work);
                }
            }
        }

        // The general events' pairs (rough, coated, several lines) go by a block that holds the state of a group's 32 events ONCE in shared memory (the event a pair of it
        // takes is read from there), numbers the pairs of the group of one class through (the masks the classification wrote) and takes them thread by thread, so
        // a lane is not idle because one event has few pairs. The tile's size is the group's: 32 events of 344 bytes are 11 kB, and a multiprocessor's 100 kB then
        // hold 8 blocks (32 warps); the registers of these kernels hold fewer.
        constexpr int TILE_BLOCK = 128, TILE_EVENTS = 32;
        static_assert(8 * TILE_EVENTS * sizeof(DirectEvent) <= 100 * 1024, "eight blocks of a tile's events must fit a multiprocessor's shared memory");

        // `body(event, i, pair, thread)` is called for each pair of the mask class `which` of the groups the block takes (thread: the block's thread number in the grid); the
        // class's pairs are counted in `b.stats[stat]` (a batch with none ends at once).
        // `laws`: the block copies the group's rough laws into shared memory (the plain pairs read a law a draw; the other classes read it too little for the copy and its barrier to pay).
        template <bool laws_in_shared = false, class Body>
        __device__ __forceinline__ void for_each_tile_pair(const SceneView& scene, const Batch& b, int which, int stat, Body body) {
            if (b.stats[stat] == 0) {
                return;
            }
            __shared__ DirectEvent events[TILE_EVENTS];
            __shared__ RoughPrepared laws[laws_in_shared ? TILE_EVENTS : 1];  // (the rough laws of the group's events, copied here by the whole block: a lane reads its pair's law from shared memory, not from a record of its own in the frame)
            __shared__ unsigned used, bits[TILE_BLOCK];
            __shared__ int upto[TILE_BLOCK], warp_total[TILE_BLOCK / 32];
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
            const int thread = static_cast<int>(blockIdx.x * blockDim.x) + tid;
            const int groups = (batch_events(b) + 31) / 32;
            for (int group = static_cast<int>(blockIdx.x); group < groups; group += static_cast<int>(gridDim.x)) {
                const unsigned* row = b.masks + static_cast<std::size_t>(which) * b.mask_stride + static_cast<std::size_t>(group) * b.pairs;
                if (tid == 0) {
                    used = 0u;
                }
                __syncthreads();
                // The events the group's pairs of this class name.
                unsigned mine = 0u;
                for (int p = tid; p < b.pairs; p += TILE_BLOCK) {
                    mine |= row[p];
                }
                for (int d = 16; d > 0; d >>= 1) {
                    mine |= __shfl_xor_sync(0xffffffffu, mine, d);
                }
                if (lane == 0 && mine != 0u) {
                    atomicOr(&used, mine);
                }
                __syncthreads();
                const unsigned lanes = used;
                __syncthreads();
                if (lanes == 0u) {
                    continue;
                }
                for (int j = tid; j < TILE_EVENTS; j += TILE_BLOCK) {
                    if (((lanes >> j) & 1u) != 0u) {
                        events[j] = load_event(scene, b, 32 * group + j);
                        if (laws_in_shared) {
                            events[j].law = laws + j;
                        }
                    }
                }
                __syncthreads();
                if (laws_in_shared) {
                    // The law of each rough event of the group: the 128 threads of the block copy it in 16-byte pieces, one stretch (the group's laws lie one after the other in the batch).
                    for (int j = 0; j < TILE_EVENTS; ++j) {
                        if (((lanes >> j) & 1u) != 0u && events[j].kind == DK_ROUGH) {
                            const uint4* from = reinterpret_cast<const uint4*>(b.laws + 32 * group + j);
                            uint4* to = reinterpret_cast<uint4*>(laws + j);
                            for (int w = tid; w < static_cast<int>(sizeof(RoughPrepared) / sizeof(uint4)); w += TILE_BLOCK) {
                                to[w] = from[w];
                            }
                        }
                    }
                    __syncthreads();
                }
                for (int base = 0; base < b.pairs; base += TILE_BLOCK) {
                    // The pairs of this window with their lanes' bits, and the number of items before each (a scan of the block).
                    const int p = base + tid;
                    const unsigned m = p < b.pairs ? row[p] : 0u;
                    int incl = __popc(m);
                    for (int d = 1; d < 32; d <<= 1) {
                        const int o = __shfl_up_sync(0xffffffffu, incl, d);
                        if (lane >= d) {
                            incl += o;
                        }
                    }
                    if (lane == 31) {
                        warp_total[tid >> 5] = incl;
                    }
                    bits[tid] = m;
                    __syncthreads();
                    int before = 0, total = 0;
                    for (int w = 0; w < TILE_BLOCK / 32; ++w) {
                        before += w < (tid >> 5) ? warp_total[w] : 0;
                        total += warp_total[w];
                    }
                    upto[tid] = incl + before;
                    __syncthreads();
                    for (int n = tid; n < total; n += TILE_BLOCK) {
                        // The first pair whose count of items so far goes beyond n, and the lane of the event that is the n-th of the pair's.
                        int lo = 0, hi = TILE_BLOCK - 1;
                        while (lo < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (upto[mid] > n) {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        unsigned rest = bits[lo];
                        for (int r = n - (upto[lo] - __popc(rest)); r > 0; --r) {
                            rest &= rest - 1u;
                        }
                        const int j = __ffs(static_cast<int>(rest)) - 1;
                        body(events[j], 32 * group + j, base + lo, thread);
                    }
                    __syncthreads();
                }
            }
        }

        __global__ void __launch_bounds__(TILE_BLOCK) whole_tile_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            for_each_tile_pair(scene, b, MC_WHOLE, STAT_GENERAL_WHOLE, [&](const DirectEvent& e, int i, int pair, int) { whole_pair(scene, b, e, i, pair, count_work); });
        }

        __global__ void __launch_bounds__(TILE_BLOCK) clip_tile_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            for_each_tile_pair(scene, b, MC_CLIP, STAT_GENERAL_CLIP, [&](const DirectEvent& e, int i, int pair, int thread) { clip_pair(scene, b, &e, i, pair, thread, count_work, __activemask()); });
        }

        __global__ void BCU_CAP_PLAIN_TILE plain_tile_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            for_each_tile_pair<true>(scene, b, MC_PLAIN, STAT_GENERAL_PLAIN, [&](const DirectEvent& e, int i, int pair, int) { plain_pair(scene, b, e, i, pair, count_work); });
        }

        __global__ void __launch_bounds__(TILE_BLOCK) unapart_tile_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int count_work) {
            for_each_tile_pair(scene, b, MC_UNAPART, STAT_GENERAL_UNAPART, [&](const DirectEvent& e, int i, int pair, int thread) { unapart_pair(scene, b, e, i, pair, thread, count_work); });
        }

        __device__ void push_tail(const Batch& b, int item) {
            b.tail_item[atomicAdd(b.stats + STAT_TAILS, 1)] = item;
        }

        // The connections of an event: a lattice of g_direct x g_direct points of every source that has no map (connect_lattice); one thread an
        // (event, source) of the scene's connector sources, each point a line to ask. The sample of the keyed numbers is 0 (the first repetition).
        // One (event, source) of the connections for an event of either form (a LambertView of a small record, a DirectEvent).
        template <class Event>
        __device__ void connect_event(const SceneView& scene, const Batch& b, const Event& e, int i, int k, int source, int count_work) {
            const std::uint64_t stream = b.ev.stream[b.first + i], sample = b.ev.sample + static_cast<std::uint64_t>(b.ev.line_rep[b.ev.line[b.first + i]]);
            const int line = b.ev.line[b.first + i];
            if (b.ev.origin[b.first + i] != 0) {
                // An event of a reader's line: one point a source (Reader::run, PURPOSE_CONNECTION).
                LineRequest request;
                const float2 u = make2(keyed_uniform(stream, sample, e.key, PURPOSE_CONNECTION + 2 * k),
                                       keyed_uniform(stream, sample, e.key, PURPOSE_CONNECTION + 2 * k + 1));
                if (connection(scene, e, source, u, &request)) {
                    push_line(b, line, request, -2);
                    if (count_work) {
                        atomicAdd(b.ev.work + WORK_ROW * line + WORK_CONNECTIONS, 1);
                    }
                }
                return;
            }
            const int gd = scene.g_direct;
            const float ou = keyed_uniform(stream, sample, e.key, PURPOSE_POINTS + 2 * k), ov = keyed_uniform(stream, sample, e.key, PURPOSE_POINTS + 2 * k + 1);
            for (int bb = 0; bb < gd; ++bb) {
                for (int aa = 0; aa < gd; ++aa) {
                    LineRequest request;
                    if (connection(scene, e, source, lattice_point(bb * gd + aa, make2(ou + 0.5f, ov + 0.5f)), &request)) {
                        request.contribution = (1.0f / static_cast<float>(gd * gd)) * request.contribution;
                        push_line(b, line, request, -2);
                        if (count_work) {
                            atomicAdd(b.ev.work + WORK_ROW * line + WORK_CONNECTIONS, 1);
                        }
                    }
                }
            }
        }

        // The kernel of the small records' events (SMALL) or of the others: a thread an (event, source) of the scene's connector sources.
        template <bool SMALL>
        __global__ void connect_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int sources, int count_work) {
            const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= static_cast<long long>(batch_events(b)) * sources) {
                return;
            }
            const int i = static_cast<int>(t / sources), k = static_cast<int>(t % sources);
            const int source = scene.connector_sources[k];
            if (source_mapped(scene, source) || (scene.sky_broad != 0 && k == scene.sky_k) || (b.small[i] != 0) != SMALL) {
                return;
            }
            if (SMALL) {
                connect_event(scene, b, load_view(b, i), i, k, source, count_work);
            } else {
                connect_event(scene, b, load_event(scene, b, i), i, k, source, count_work);
            }
        }

        // What the sky's draws need of each event of the batch (the launch is for the batch's capacity; the events there are not get a zero normal, which is traced for nothing): its
        // point, the shift of its lattice (a camera event's numbers are PURPOSE_POINTS of the sky's connection, an event of a reader's line's PURPOSE_CONNECTION, as connect_event) and the law's
        // normal where the event takes light.
        __global__ void sky_prepare_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= b.count) {
                return;
            }
            float3 normal = make3(0.0f, 0.0f, 0.0f);
            float2 shift = make2(0.0f, 0.0f);
            float4 point = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < batch_events(b) && (b.ev.kind[b.first + i] & KIND_MASK) != DK_ZERO) {
                const int entry = b.first + i;
                std::uint64_t key;
                if (b.small[i] != 0) {
                    const LambertView v = load_view(b, i);
                    normal = v.l.law_normal;
                    key = v.key;
                } else {
                    const DirectEvent e = load_event(scene, b, i);
                    normal = event_normal(e);
                    key = e.key;
                }
                const std::uint64_t purpose = (b.ev.origin[entry] != 0 ? PURPOSE_CONNECTION : PURPOSE_POINTS) + 2 * scene.sky_k;
                const std::uint64_t sample = b.ev.sample + static_cast<std::uint64_t>(b.ev.line_rep[b.ev.line[entry]]);
                shift = make2(keyed_uniform(b.ev.stream[entry], sample, key, purpose), keyed_uniform(b.ev.stream[entry], sample, key, purpose + 1));
                point = b.ev.world[entry];
            }
            b.sky_events[2 * i] = make_float4(point.x, point.y, point.z, shift.x);
            b.sky_events[2 * i + 1] = make_float4(normal.x, normal.y, normal.z, shift.y);
        }

        // The directions of the draws `first` to `first + count` of the batch's sky (a thread a draw): the direction of the draw (the lattice point of the event's shift) and whether it is traced, that
        // is, goes above the event's surface with a density that is not zero (what the visibility's raygen traces).
        __global__ void sky_directions_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ SkyDraws q, float4* out, int count) {
            const int at = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (at >= count) {
                return;
            }
            const long long g = q.first + at;
            float4 result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g < q.total) {
                const long long event = g / q.draws;
                const int draw = static_cast<int>(g - event * q.draws);
                const float4 a = q.events[2 * event], b = q.events[2 * event + 1];
                const SkyDraw d = sky_draw(scene, sky_lattice_point(draw, q.draws, q.stride, make2(a.w, b.w)));
                // Under the surface (no kernel of an event is above zero there) or without density: not traced.
                if (d.density > 0.0f && dot(d.direction, make3(b.x, b.y, b.z)) > 0.0f) {
                    result = make_float4(d.direction.x, d.direction.y, d.direction.z, 1.0f);
                }
#ifdef BCU_SKY_VERIFY
                // (the verifying build: the same draw by the searches over the whole cdfs, against the guided one, every field by its bits; counted where they differ)
                {
                    const SkyDraw plain = sky_draw(scene, sky_lattice_point(draw, q.draws, q.stride, make2(a.w, b.w)), false);
                    if (q.traced != nullptr && (__float_as_uint(plain.direction.x) != __float_as_uint(d.direction.x) || __float_as_uint(plain.direction.y) != __float_as_uint(d.direction.y) ||
                                                __float_as_uint(plain.direction.z) != __float_as_uint(d.direction.z) || __float_as_uint(plain.radiance.x) != __float_as_uint(d.radiance.x) ||
                                                __float_as_uint(plain.radiance.y) != __float_as_uint(d.radiance.y) || __float_as_uint(plain.radiance.z) != __float_as_uint(d.radiance.z) ||
                                                __float_as_uint(plain.density) != __float_as_uint(d.density))) {
                        atomicAdd(q.traced + 1, 1ULL);
                    }
                }
#endif
            }
            out[at] = result;
        }

#ifdef BCU_SKY_VERIFY
        // (the verifying build: a sum over the visibility masks' words of a hash of the word, its place in its event and the event's point and shift (their bits), so that the sum is the same for any
        // order of the events: the events are the same set from one run to another, their order is not)
        __global__ void sky_mask_checksum_kernel(const unsigned* bits, const float4* events, long long words, int draws, unsigned long long* out) {
            const long long at = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (at < words) {
                const long long event = at * 32 / draws;
                const int place = static_cast<int>(at - event * (draws / 32));
                const float4 a = events[2 * event];
                unsigned long long h = (static_cast<unsigned long long>(bits[at]) + 1ULL) * 0x9E3779B97F4A7C15ULL ^ ((static_cast<unsigned long long>(place) + 1ULL) * 0xC2B2AE3D27D4EB4FULL);
                h ^= (static_cast<unsigned long long>(__float_as_uint(a.x)) << 32 | __float_as_uint(a.y)) * 0xD6E8FEB86659FD93ULL;
                h ^= (static_cast<unsigned long long>(__float_as_uint(a.z)) << 32 | __float_as_uint(a.w)) * 0xFF51AFD7ED558CCDULL;
                h ^= h >> 29;
                h *= 0xBF58476D1CE4E5B9ULL;
                h ^= h >> 32;
                atomicAdd(out, h);
            }
        }
#endif

        // The walk of a pair's ramp is queued at `at` (its window and answer to come).
        __device__ void push_walk_at(const Batch& b, int at, int pair, const RampRequest& request, float3 weighted) {
            WalkItem item;
            item.pair = pair;
            item.request = request;
            item.weighted = weighted;
            item.share = -1.0f;
            item.half = 0.0f;
            item.limit = 0.0f;
            item.radius = -1;
            b.walk_queue[at] = item;
        }

        // A place in a queue for each lane that wants one, with one atomic for the warp: the lanes' places are side by side, in the order of the lanes.
        __device__ __forceinline__ int warp_reserve(int* counter, bool want) {
            const unsigned lane = threadIdx.x & 31u;
            const unsigned mask = __ballot_sync(0xffffffffu, want);
            int base = 0;
            if (mask != 0u) {
                const int leader = __ffs(static_cast<int>(mask)) - 1;
                if (static_cast<int>(lane) == leader) {
                    base = atomicAdd(counter, __popc(mask));
                }
                base = __shfl_sync(0xffffffffu, base, leader);
            }
            return base + __popc(mask & ((1u << lane) - 1u));
        }

        // The events whose sky draws have at least one seen bit, in two lists (small records, the others): a thread an event looks at the bits of its draws, a warp reserves its places
        // together. The counts (b.sky_count) are zero before the launch.
        __global__ void sky_list_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            bool seen = false, small = false;
            if (i < batch_events(b) && (b.ev.kind[b.first + i] & KIND_MASK) != DK_ZERO) {
                const long long first = static_cast<long long>(i) * scene.sky_draws, last = first + scene.sky_draws;
                for (long long word = first >> 5; word <= (last - 1) >> 5 && !seen; ++word) {
                    const long long lo = max(first, word * 32), hi = min(last, word * 32 + 32);
                    const unsigned bits = (hi - lo == 32) ? 0xffffffffu : (((1u << (hi - lo)) - 1u) << (lo - word * 32));
                    seen = (b.sky_bits[word] & bits) != 0u;
                }
                small = b.small[i] != 0;
            }
            const int at_small = warp_reserve(b.sky_count, seen && small), at_general = warp_reserve(b.sky_count + 1, seen && !small);
            if (seen) {
                b.sky_list[small ? at_small : b.sky_list_size + at_general] = i;
            }
        }

        // The light of the seen draws of the sky's broad part to the events of the list: a group of `group` lanes an event (draws by lane), each seen draw's weight times the kernel
        // toward its point times the radiance over the density and the number of draws (Connector::broad), summed over the group and added to the event's line. The event's record is loaded
        // once by its group into shared memory (dynamic: a record a group of the block), small records or the others. The grid is as large as the card holds: a group takes event after event.
        template <bool SMALL>
        __global__ void sky_shade_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int group) {
            using Record = std::conditional_t<SMALL, LambertView, DirectEvent>;
            extern __shared__ __align__(16) unsigned char sky_shared[];
            Record* const record = reinterpret_cast<Record*>(sky_shared) + threadIdx.x / group;
            const int lane = static_cast<int>(threadIdx.x) % group, draws = scene.sky_draws;
            const int* const list = b.sky_list + (SMALL ? 0 : b.sky_list_size);
            const long long total = static_cast<long long>(b.sky_count[SMALL ? 0 : 1]) * group, stride = static_cast<long long>(gridDim.x) * blockDim.x;
            // (a warp's first thread decides the round, so all its lanes go through the same rounds and the shuffles below have every lane)
            for (long long first = static_cast<long long>(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); first < total; first += stride) {
                const long long t = first + (threadIdx.x & 31u);
                const bool mine = t < total;
                const int i = mine ? list[t / group] : 0;
                __syncwarp();
                if (mine && lane == 0) {
                    if constexpr (SMALL) {
                        load_view_into(b, i, record);
                    } else {
                        load_event_into(scene, b, i, record);
                    }
                }
                __syncwarp();
                float3 sum = make3(0.0f, 0.0f, 0.0f);
                if (mine) {
                    const long long at = static_cast<long long>(i) * draws;
                    const float2 shift = make2(b.sky_events[2 * i].w, b.sky_events[2 * i + 1].w);
                    const float3 xw = record->xw, weight = record->weight;
                    for (int draw = lane; draw < draws; draw += group) {
                        const long long g = at + draw;
                        if (((b.sky_bits[g >> 5] >> (g & 31)) & 1u) == 0u) {
                            continue;
                        }
                        const SkyDraw d = sky_draw(scene, sky_lattice_point(draw, scene.sky_draws, scene.sky_stride, shift));
                        if (!(d.density > 0.0f)) {
                            continue;
                        }
                        const float3 target = sky_point(scene, xw, d.direction);
                        const float3 kernel = kernel_toward_point(scene, *record, target);
                        const float scale = 1.0f / (d.density * static_cast<float>(draws));
                        sum = sum + make3(scale * weight.x * kernel.x * d.radiance.x, scale * weight.y * kernel.y * d.radiance.y, scale * weight.z * kernel.z * d.radiance.z);
                    }
                }
                for (int offset = group >> 1; offset > 0; offset >>= 1) {
                    sum.x += __shfl_xor_sync(0xffffffffu, sum.x, offset);
                    sum.y += __shfl_xor_sync(0xffffffffu, sum.y, offset);
                    sum.z += __shfl_xor_sync(0xffffffffu, sum.z, offset);
                }
                if (mine && lane == 0 && (sum.x != 0.0f || sum.y != 0.0f || sum.z != 0.0f)) {
                    add_value(b.ev, b.ev.line[b.first + i], sum);
                }
            }
        }

        // The pieces a warp's share is cut into (several a warp, so the warps that end early take the pieces left).
        __device__ constexpr int SLICES_PER_WARP = 4;

        // A warp takes 32 neighbouring events (a lane an event) and goes through the beams of a list one by one: the beam's data is read by the whole warp together. A
        // wave with few events cuts the beams among several warps (a group's beams are in slices, so a lane's chain of beams is as long as its slice).
        // `setup(group)` is called once for the group, `beam(group, pair, row)` for each beam, `finish()` at the end.
        template <class Setup, class Beam, class Finish>
        __device__ __forceinline__ void for_each_group_beam(const SceneView& scene, int first_group, int group_count, const int* list, int list_count, Setup setup, Beam beam,
                                                            Finish finish) {
            const int warps = static_cast<int>((gridDim.x * blockDim.x) >> 5);
            const int slices = max(1, min(list_count, (SLICES_PER_WARP * warps + max(group_count, 1) - 1) / max(group_count, 1)));
            for (int item = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5); item < group_count * slices; item += warps) {
                const int group = first_group + item / slices, slice = item % slices;
                const int first = static_cast<int>(static_cast<long long>(slice) * list_count / slices), end = static_cast<int>(static_cast<long long>(slice + 1) * list_count / slices);
                setup(group);
                for (int n = first; n < end; ++n) {
                    const int pair = list[n];
                    beam(group, pair, scene.beam_rows[pair]);
                }
                finish();
            }
        }

        // The event a lane holds in a group: the groups of the general beams are 32 events side by side in the batch; the groups of the parallel beams are the
        // slots (the Lambert events, then the others, each part padded to 32 lanes). -1: no event.
        template <bool SLOTS>
        __device__ __forceinline__ int lane_event(const Batch& b, int group) {
            const int at = 32 * group + static_cast<int>(threadIdx.x & 31u);
            if (SLOTS) {
                return b.slot_event[at];
            }
            return at < batch_events(b) && (b.ev.kind[b.first + at] & KIND_MASK) != DK_ZERO && (b.ev.kind[b.first + at] & KIND_FIXED) == 0 ? at : -1;
        }

        // The place of a lane's term in the term queue: the beam's first place and the lanes before it that have one.
        __device__ __forceinline__ int term_slot(const Batch& b, int at, unsigned mask) { return b.term_at[at] + __popc(mask & ((1u << (threadIdx.x & 31u)) - 1u)); }

        // The terms of a beam's pencil pairs (a lane's, if it has one: `queued`) go to the term queue, and a mask of the lanes that have one is kept for the beam's group.
        __device__ __forceinline__ void put_term(const Batch& b, int group, int pair, bool read, bool queued, float3 term) {
            warp_reserve(b.stats + STAT_PENCILS, read);
            const int term_at = warp_reserve(b.stats + STAT_TERMS, queued);
            const unsigned mask = __ballot_sync(0xffffffffu, queued);
            if (queued) {
                b.term_queue[term_at] = make_float4(term.x, term.y, term.z, 0.0f);
            }
            if ((threadIdx.x & 31u) == 0u) {
                const int at = group * b.pairs + pair;
                b.read_mask[at] = mask;
                b.term_at[at] = term_at;
#ifdef BCU_WALK_COUNTERS
                walk_add(WC_PW_BEAMS, 1);
                walk_add(WC_PW_ITERS, mask != 0u ? 1 : 0);
                walk_add(WC_PW_LANES, __popc(mask));
#endif
            }
        }

        // A pencil pair with a term whose beam has no map is not read (counted, never approximated).
        __device__ __forceinline__ void unread_term(const Batch& b, bool read, const BeamRow& beam, bool* queued, int* unread, int* passed) {
            *queued = read && beam.row >= 0;
            if (read && beam.row < 0) {
                atomicAdd(b.stats + STAT_OVERFLOW, 1);
                ++*unread;
                ++*passed;
            }
        }

        __device__ __forceinline__ void flush_unread(const Batch& b, bool valid, int line, int unread, int passed) {
            if (valid) {
                if (unread != 0) {
                    atomicAdd(&b.ev.counts[line].z, unread);
                }
                if (passed != 0) {
                    atomicAdd(b.stats + STAT_PASSED, passed);
                }
            }
        }

        // The lanes of a group that have the class `which` at a pair, as one mask (the general events' work; a pair of the class counts in `stat`).
        __device__ __forceinline__ void put_mask(const Batch& b, int group, int pair, int which, bool here, int stat) {
            const unsigned mask = __ballot_sync(0xffffffffu, here);
            if (mask != 0u && (threadIdx.x & 31u) == 0u) {
                b.masks[static_cast<std::size_t>(which) * b.mask_stride + static_cast<std::size_t>(group) * b.pairs + pair] = mask;
                if (stat >= 0) {
                    atomicAdd(b.stats + stat, __popc(mask));
                }
            }
        }

        // The first of the kernels of the general beams (the finite lamps, the spots, the hemispheres): the class of each pair, which needs the event's point and nothing
        // else. The pair of a small record goes to the queue of its class; the pair of a general event is a bit of the (group, pair)'s mask of the class; a pencil pair's
        // bit is the mask of the terms' kernel.
        template <bool COUNT>
        __global__ void __launch_bounds__(128) pairs_warp_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            __shared__ int survivors[4][SURVIVORS];
            float3 xw = make3(0.0f, 0.0f, 0.0f);
            bool valid = false, small = false;
            int line = 0, unread = 0;
            const unsigned lane = threadIdx.x & 31u;
            for_each_group_beam(
                scene, 0, (batch_events(b) + 31) / 32, scene.beam_general, scene.beam_general_count,
                [&](int group) {
                    const int i = lane_event<false>(b, group);
                    valid = i >= 0;
                    unread = 0;
                    if (valid) {
                        xw = unpack3(b.ev.world[b.first + i]);
                        line = b.ev.line[b.first + i];
                        small = b.small[i] != 0;
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    const int t = (static_cast<int>(32 * group + lane)) * b.pairs + pair;
                    PairClass klass = PC_SKIP;
                    PairGeometry g{};
                    int work[PAIR_WORK] = {};
                    if (valid) {
                        klass = pair_class_first(scene, xw, beam.cell, beam.k, &g, work);
                    }
                    if (COUNT) {
                        if (klass == PC_CLIP) {
                            klass = pair_class_scan(scene, xw, beam.cell, beam.k, g, work);
                        }
                        if (valid) {
                            flush_work(b, line, work, 1, PAIR_WORK);
                        }
                    } else if (__any_sync(0xffffffffu, klass == PC_CLIP)) {
                        // (the lanes are 32 events and one bin: the support is filtered once for the warp, the lanes test the survivors only)
                        const bool scans = klass == PC_CLIP;
                        float3 lo = make3(0.0f, 0.0f, 0.0f), hi = lo;
                        if (scans) {
                            reach_bounds(g.bin, xw, &lo, &hi);
                        }
                        Candidates cand = filter_support(scene, scans, lo, hi, survivors[threadIdx.x >> 5], b.tally ? b.tally + 4 : nullptr);
                        if (scans) {
                            klass = pair_class_scan(scene, xw, beam.cell, beam.k, g, work, &cand);
                        }
                    }
                    const bool whole = klass == PC_WHOLE, clip = klass == PC_CLIP, plain = klass == PC_UNCERTIFIED, unapart = klass == PC_UNAPART;
                    const int whole_at = warp_reserve(b.stats + STAT_WHOLE, whole && small);
                    const int clip_at = warp_reserve(b.stats + STAT_CLIP, clip && small);
                    const int plain_at = warp_reserve(b.stats + STAT_AREA, plain && small);
                    const int unapart_at = warp_reserve(b.stats + STAT_UNAPART, unapart && small);
                    if (small) {
                        if (whole) {
                            b.whole_queue[whole_at] = t;
                        } else if (clip) {
                            b.clip_queue[clip_at] = t;
                        } else if (plain) {
                            b.area_queue[plain_at] = t;
                        } else if (unapart) {
                            b.area_queue[b.queue_cap - 1 - unapart_at] = t;
                        }
                    }
                    put_mask(b, group, pair, MC_WHOLE, whole && !small, STAT_GENERAL_WHOLE);
                    put_mask(b, group, pair, MC_CLIP, clip && !small, STAT_GENERAL_CLIP);
                    put_mask(b, group, pair, MC_PLAIN, plain && !small, STAT_GENERAL_PLAIN);
                    put_mask(b, group, pair, MC_UNAPART, unapart && !small, STAT_GENERAL_UNAPART);
                    put_mask(b, group, pair, MC_PENCIL, klass == PC_PENCIL, -1);
                    if (klass == PC_UNREAD) {
                        ++unread;
                    }
                },
                [&]() { flush_unread(b, valid, line, unread, 0); });
        }

        // The terms of the pencil pairs (the kernel toward the pencil's target times its radiance): the pairs the classification marked, and the event's whole state read
        // for those lanes only. A (group, beam) with none has its masks of the beam's terms zero from the batch's start.
        __global__ void __launch_bounds__(128) pencil_term_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            DirectEvent e;
            bool valid = false, loaded = false;
            int index = 0, line = 0, unread = 0, passed = 0;
            const unsigned lane = threadIdx.x & 31u;
            for_each_group_beam(
                scene, 0, (batch_events(b) + 31) / 32, scene.beam_general, scene.beam_general_count,
                [&](int group) {
                    index = lane_event<false>(b, group);
                    valid = index >= 0;
                    loaded = false;
                    unread = passed = 0;
                    if (valid) {
                        line = b.ev.line[b.first + index];
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    const unsigned mask = b.masks[static_cast<std::size_t>(MC_PENCIL) * b.mask_stride + static_cast<std::size_t>(group) * b.pairs + pair];
                    if (mask == 0u) {
                        return;
                    }
                    PencilTerm pt;
                    pt.term = make3(0.0f, 0.0f, 0.0f);
                    bool read = false;
                    if (((mask >> lane) & 1u) != 0u) {
                        if (!loaded) {
                            e = load_event(scene, b, index);
                            loaded = true;
                        }
                        PairClass klass;
                        const PairGeometry g = pair_geometry(scene, e.xw, beam.cell, beam.k, &klass);
                        pt = pencil_term(scene, e, beam.cell, beam.k, g);
                        read = !all_dark(pt.term);
                    }
                    bool queued;
                    unread_term(b, read, beam, &queued, &unread, &passed);
                    put_term(b, group, pair, read, queued, pt.term);
                },
                [&]() { flush_unread(b, valid, line, unread, passed); });
        }

#ifdef BCU_WALK_COUNTERS
        // The research count of the parallel path against the general one: a pair's term against pair_class and pencil_term (dark in one and not in the other; value).
        __device__ void compare_term(const SceneView& scene, const DirectEvent& e, const BeamRow& beam, float3 term) {
            PairGeometry g;
            int work[WORK_ROW] = {};
            const PairClass klass = pair_class(scene, e.xw, beam.cell, beam.k, &g, work);
            const PencilTerm old = klass == PC_PENCIL ? pencil_term(scene, e, beam.cell, beam.k, g) : PencilTerm{make3(0.0f, 0.0f, 0.0f), -1};
            walk_add(WC_PB_TERM, 1);
            if (all_dark(old.term) != all_dark(term)) {
                walk_add(WC_PB_TERM_READ_DIFF, 1);
            } else {
                const float big = fmaxf(fmaxf(fabsf(old.term.x), fabsf(old.term.y)), fmaxf(fabsf(old.term.z), fmaxf(fabsf(term.x), fmaxf(fabsf(term.y), fabsf(term.z)))));
                const float d = fmaxf(fabsf(old.term.x - term.x), fmaxf(fabsf(old.term.y - term.y), fabsf(old.term.z - term.z)));
                walk_add(WC_PB_TERM_VALUE_DIFF, d > 1.0e-5f * big ? 1 : 0);
            }
        }
#endif

        // The first kernels of the parallel beams: a term is the event's kernel toward the beam's direction times its radiance. A Lambert event (one opaque Lambert
        // surface with no coat) carries its colour and two normals and a beam costs it a dot product (lambert_kernel); the other events, with their whole surface
        // and law, are the second kernel's (beam_term_kernel). The groups are the slots (Lambert events first).
        __global__ void __launch_bounds__(128, 8) lambert_term_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            LambertEvent le;
            bool valid = false;
            int line = 0, unread = 0, passed = 0;
#ifdef BCU_WALK_COUNTERS
            DirectEvent full;
#endif
            for_each_group_beam(
                scene, 0, b.stats[STAT_GROUPS_LAMBERT], scene.beam_parallel, scene.beam_parallel_count,
                [&](int group) {
                    const int i = lane_event<true>(b, group);
                    valid = i >= 0;
                    unread = passed = 0;
                    if (valid) {
                        const DirectEvent e = load_event(scene, b, i);
                        le = lambert_event(e);
#ifdef BCU_WALK_COUNTERS
                        full = e;
#endif
                        line = b.ev.line[b.first + i];
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    float3 term = make3(0.0f, 0.0f, 0.0f);
                    if (valid) {
                        term = lambert_term(le, beam.direction, beam.sp.strength);
                    }
#ifdef BCU_WALK_COUNTERS
                    if (valid) {
                        compare_term(scene, full, beam, term);
                    }
#endif
                    const bool read = valid && !all_dark(term);
                    bool queued;
                    unread_term(b, read, beam, &queued, &unread, &passed);
                    put_term(b, group, pair, read, queued, term);
                },
                [&]() { flush_unread(b, valid, line, unread, passed); });
        }

        __global__ void __launch_bounds__(128) beam_term_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            DirectEvent e;
            bool valid = false;
            int line = 0, unread = 0, passed = 0;
            for_each_group_beam(
                scene, b.stats[STAT_GROUPS_LAMBERT], b.stats[STAT_GROUPS_OTHER], scene.beam_parallel, scene.beam_parallel_count,
                [&](int group) {
                    const int i = lane_event<true>(b, group);
                    valid = i >= 0;
                    unread = passed = 0;
                    if (valid) {
                        e = load_event(scene, b, i);
                        line = b.ev.line[b.first + i];
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    float3 term = make3(0.0f, 0.0f, 0.0f);
                    if (valid) {
                        term = beam_term(scene, e, beam);
#ifdef BCU_WALK_COUNTERS
                        compare_term(scene, e, beam, term);
#endif
                    }
                    const bool read = valid && !all_dark(term);
                    bool queued;
                    unread_term(b, read, beam, &queued, &unread, &passed);
                    put_term(b, group, pair, read, queued, term);
                },
                [&]() { flush_unread(b, valid, line, unread, passed); });
        }

        // The second kernel of the general beams: the patch's state of each pencil pair that has a term. A pair the patch decides is done here (lit: its value joins
        // the event's sum; shadow: nothing); the rest is marked in the beam's mask for the look-up kernel.
        template <bool COUNT>
        __global__ void __launch_bounds__(128) patch_warp_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            DirectEvent e;
            bool valid = false;
            int line = 0;
            float3 sum = make3(0.0f, 0.0f, 0.0f);
            const unsigned lane = threadIdx.x & 31u;
            for_each_group_beam(
                scene, 0, (batch_events(b) + 31) / 32, scene.beam_general, scene.beam_general_count,
                [&](int group) {
                    const int i = lane_event<false>(b, group);
                    valid = i >= 0;
                    sum = make3(0.0f, 0.0f, 0.0f);
                    if (valid) {
                        e = load_event(scene, b, i);
                        line = b.ev.line[b.first + i];
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    const int at = group * b.pairs + pair;
                    const unsigned mask = b.read_mask[at];
                    if (mask == 0u) {
                        return;
                    }
                    bool open = false;
                    if (valid && ((mask >> lane) & 1u) != 0u) {
                        const float4 term = b.term_queue[term_slot(b, at, mask)];
                        int work[WORK_ROW] = {};
                        const int state = pair_pencil_patch(scene, e, beam.cell, beam.k, beam.sp, beam.row, work);
                        if (COUNT) {
                            flush_work(b, line, work, 1);
                        }
                        if (state == PATCH_LIT) {
                            sum = sum + make3(e.weight.x * term.x, e.weight.y * term.y, e.weight.z * term.z);
                        } else if (state != PATCH_SHADOW) {
                            open = true;
                        }
                    }
                    const unsigned open_mask = __ballot_sync(0xffffffffu, open);
                    if (lane == 0) {
                        b.open_mask[at] = open_mask;
                    }
                },
                [&]() {
                    if (valid && (sum.x != 0.0f || sum.y != 0.0f || sum.z != 0.0f)) {
                        add_pair_value(b, line, sum);
                    }
                });
        }

        // The second kernel of the parallel beams: the same, with the event's patch made once for the event (patch_geometry) and the beam's table for the rest.
        template <bool COUNT>
        __global__ void __launch_bounds__(128) patch_parallel_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            PatchGeom geo;
#ifdef BCU_WALK_COUNTERS
            DirectEvent full;
#endif
            float3 weight = make3(0.0f, 0.0f, 0.0f), sum = make3(0.0f, 0.0f, 0.0f);
            int cell = 0, line = 0;
            std::uint32_t piece = 0;
            bool valid = false;
            const unsigned lane = threadIdx.x & 31u;
            const bool patches = scene.light_i[1] > 0;
            for_each_group_beam(
                scene, 0, b.stats[STAT_GROUPS_LAMBERT] + b.stats[STAT_GROUPS_OTHER], scene.beam_parallel, scene.beam_parallel_count,
                [&](int group) {
                    const int i = lane_event<true>(b, group);
                    valid = i >= 0;
                    sum = make3(0.0f, 0.0f, 0.0f);
                    if (valid) {
                        const DirectEvent e = load_event(scene, b, i);
                        line = b.ev.line[b.first + i];
                        cell = e.cell;
                        weight = e.weight;
                        piece = static_cast<std::uint32_t>(e.m.word & 0xffffffffULL);
#ifdef BCU_WALK_COUNTERS
                        full = e;
#endif
                        if (patches) {
                            geo = patch_geometry(scene, cell, piece, e.xw);
                        }
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    const int at = group * b.pairs + pair;
                    const unsigned mask = b.read_mask[at];
                    if (mask == 0u) {
                        return;
                    }
                    bool open = false;
                    if (valid && ((mask >> lane) & 1u) != 0u) {
                        const float4 term = b.term_queue[term_slot(b, at, mask)];
                        int work[WORK_ROW] = {};
                        const int state = patches ? patch_state_parallel(scene, beam, scene.beam_views, geo, cell, piece, work) : PATCH_UNKNOWN;
#ifdef BCU_WALK_COUNTERS
                        {
                            int other[WORK_ROW] = {};
                            walk_add(WC_PB_PATCH, 1);
                            walk_add(WC_PB_PATCH_DIFF, state != (patches ? pair_pencil_patch(scene, full, beam.cell, beam.k, beam.sp, beam.row, other) : PATCH_UNKNOWN) ? 1 : 0);
                        }
#endif
                        if (state == PATCH_LIT) {
                            work[8] += 1;
                            sum = sum + make3(weight.x * term.x, weight.y * term.y, weight.z * term.z);
                        } else if (state == PATCH_SHADOW) {
                            work[9] += 1;
                        } else {
                            if (patches) {
                                work[10] += 1;
                            }
                            open = true;
                        }
                        if (COUNT) {
                            flush_work(b, line, work, 1);
                        }
                    }
                    const unsigned open_mask = __ballot_sync(0xffffffffu, open);
                    if (lane == 0) {
                        b.open_mask[at] = open_mask;
                    }
                },
                [&]() {
                    if (valid && (sum.x != 0.0f || sum.y != 0.0f || sum.z != 0.0f)) {
                        add_pair_value(b, line, sum);
                    }
                });
        }

        // The third kernel (of the general beams, and of the parallel ones: SLOTS): the map's look-up and the ramp of the pairs the patch left open: the value where
        // the map decides, the line where it cannot, the walk of the ramp where one is asked.
#ifdef BCU_DUMP_SHARES
        constexpr int LOOK_KEYS = 1 << 20;
        __device__ unsigned long long g_look_key[LOOK_KEYS];  // research: the key (as the share dump's) of every look-up that differs from pair_pencil_look
        __device__ int g_look_n;
#endif
        template <bool COUNT, bool SLOTS>
        __global__ void __launch_bounds__(128) look_warp_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            DirectEvent e;
            bool valid = false;
            int line = 0;
            float3 sum = make3(0.0f, 0.0f, 0.0f);
            const unsigned lane = threadIdx.x & 31u;
            for_each_group_beam(
                scene, 0, SLOTS ? b.stats[STAT_GROUPS_LAMBERT] + b.stats[STAT_GROUPS_OTHER] : (batch_events(b) + 31) / 32,
                SLOTS ? scene.beam_parallel : scene.beam_general, SLOTS ? scene.beam_parallel_count : scene.beam_general_count,
                [&](int group) {
                    const int i = lane_event<SLOTS>(b, group);
                    valid = i >= 0;
                    sum = make3(0.0f, 0.0f, 0.0f);
                    if (valid) {
                        e = load_event(scene, b, i);
                        line = b.ev.line[b.first + i];
                    }
                },
                [&](int group, int pair, const BeamRow& beam) {
                    const int at = group * b.pairs + pair;
                    const unsigned mask = b.read_mask[at];
                    if (mask == 0u) {
                        return;
                    }
                    const unsigned open = b.open_mask[at];
                    if (open == 0u) {
                        return;
                    }
                    const int t = (SLOTS ? b.slot_event[32 * group + lane] : static_cast<int>(32 * group + lane)) * b.pairs + pair;
                    const bool mine = valid && ((open >> lane) & 1u) != 0u;
                    PairStatus status = PAIR_DONE;
                    Unresolved done;
                    done.value = make3(0.0f, 0.0f, 0.0f);
                    done.has_line = false;
                    RampRequest request;
                    float3 weighted = make3(0.0f, 0.0f, 0.0f);
                    if (mine) {
                        const float4 term = b.term_queue[term_slot(b, at, mask)];
                        weighted = make3(e.weight.x * term.x, e.weight.y * term.y, e.weight.z * term.z);
                        int work[WORK_ROW] = {};
                        status = SLOTS ? pair_beam_look(scene, e, beam, scene.beam_views, weighted, work, &done, &request)
                                       : pair_pencil_look(scene, e, beam.cell, beam.k, beam.sp, beam.row, weighted, work, &done, &request);
#ifdef BCU_WALK_COUNTERS
                        if (SLOTS) {
                            Unresolved other;
                            RampRequest other_request;
                            int other_work[WORK_ROW] = {};
                            const PairStatus old = pair_pencil_look(scene, e, beam.cell, beam.k, beam.sp, beam.row, weighted, other_work, &other, &other_request);
                            bool differs = old != status || other.has_line != done.has_line;
                            if (!differs && status == PAIR_WALK) {
                                differs = floorf(other_request.fi + 0.5f) != floorf(request.fi + 0.5f) || floorf(other_request.fj + 0.5f) != floorf(request.fj + 0.5f) ||
                                          other_request.view != request.view;
                            }
                            if (!differs && status == PAIR_DONE && !done.has_line) {
                                const float big = fmaxf(fabsf(other.value.x), fabsf(done.value.x));
                                differs = fabsf(other.value.x - done.value.x) > 1.0e-5f * big || fabsf(other.value.y - done.value.y) > 1.0e-5f * fmaxf(fabsf(other.value.y), fabsf(done.value.y)) ||
                                          fabsf(other.value.z - done.value.z) > 1.0e-5f * fmaxf(fabsf(other.value.z), fabsf(done.value.z));
                            }
                            walk_add(WC_PB_LOOK, 1);
                            walk_add(WC_PB_LOOK_DIFF, differs ? 1 : 0);
#ifdef BCU_DUMP_SHARES
                            if (differs) {
                                const int at_look = atomicAdd(&g_look_n, 1);
                                if (at_look < LOOK_KEYS) {
                                    unsigned long long h = 1469598103934665603ull;
                                    const unsigned bits[4] = {__float_as_uint(e.xw.x), __float_as_uint(e.xw.y), __float_as_uint(e.xw.z), static_cast<unsigned>(pair)};
                                    for (int q = 0; q < 4; ++q) {
                                        h = (h ^ bits[q]) * 1099511628211ull;
                                        h ^= h >> 29;
                                    }
                                    g_look_key[at_look] = h;
                                }
                            }
#endif
                        }
#endif
                        if (COUNT) {
                            flush_work(b, line, work, 1);
                        }
                    }
                    const bool walk = mine && status == PAIR_WALK;
                    const bool queued_line = mine && status == PAIR_DONE && done.has_line;
                    const int walk_at = warp_reserve(b.stats + STAT_WALKS, walk);
                    const int line_at = warp_reserve(b.stats + STAT_LINES, queued_line);
                    if (walk) {
                        push_walk_at(b, walk_at, t, request, weighted);
                    } else if (queued_line) {
                        push_line_at(b, line_at, line, done.line, t);
                    }
                    if (mine && status == PAIR_DONE) {
                        sum = sum + done.value;
                    }
                },
                [&]() {
                    if (valid && (sum.x != 0.0f || sum.y != 0.0f || sum.z != 0.0f)) {
                        add_pair_value(b, line, sum);
                    }
                });
        }

        // The slots of the parallel beams' groups: the class of each event of the batch (0: no kernel the parallel beams could read, 1: Lambert, 2: any other with a wide
        // line), then the places of the Lambert events side by side and the others after them, from the next multiple of 32.
        __global__ void event_class_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i > b.count) {
                return;
            }
            int klass = 0;
            if (i < batch_events(b) && (b.ev.kind[b.first + i] & KIND_MASK) != DK_ZERO && (b.ev.kind[b.first + i] & KIND_FIXED) == 0) {
                const DirectEvent e = load_event(scene, b, i);
                klass = lambert_only(e) ? 1 : (e.wide.count > 0 ? 2 : 0);
            }
            b.slot_class[i] = klass;
            b.slot_rank[i] = klass == 1 ? 1 : 0;
            b.slot_rank[b.count + 1 + i] = klass == 2 ? 1 : 0;
        }

        __global__ void slot_kernel(const __grid_constant__ Batch b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int lambert = b.slot_rank[b.count], others = b.slot_rank[b.count + 1 + b.count];
            if (i == 0) {
                b.stats[STAT_GROUPS_LAMBERT] = (lambert + 31) / 32;
                b.stats[STAT_GROUPS_OTHER] = (others + 31) / 32;
            }
            if (i < b.count) {
                const int klass = b.slot_class[i];
                if (klass == 1) {
                    b.slot_event[b.slot_rank[i]] = i;
                } else if (klass == 2) {
                    b.slot_event[(lambert + 31) / 32 * 32 + b.slot_rank[b.count + 1 + i]] = i;
                }
            }
        }

        // The walks of the pencil pairs' ramps (the nearest edge and the footprint's share), in three steps. walk_classify_kernel: the window of each (its radius,
        // and the usable distance); a walk with no usable edge is done there. The rest go by the size of their window to a list: windows of 16, 32 and 64 columns
        // (window_kernel: a group of lanes holds the lit bits of the window, and every lane does the same on every row), and the larger to the walk of levels.
        constexpr int WINDOW_SIZES = 3;

        __device__ int window_class(int radius) {
            if (radius <= BitWindow<16>::RADIUS) {
                return 0;
            }
            return radius <= BitWindow<32>::RADIUS ? 1 : (radius <= BitWindow<64>::RADIUS ? 2 : WINDOW_SIZES);  // WINDOW_SIZES: the walk of levels
        }

        // The range of the walk queue the next walks are: all that are queued (mode 0), then those queued after the first range.
        __global__ void walk_range_kernel(const __grid_constant__ Batch b, int mode) {
            const int from = mode == 0 ? 0 : b.stats[STAT_WALK_FROM] + b.stats[STAT_WALK_N];
            b.stats[STAT_WALK_FROM] = from;
            b.stats[STAT_WALK_N] = b.stats[STAT_WALKS] - from;
        }

        // The list of walks a kernel of walks takes: one of the four sizes of window (0 to 3), the walks that left their window (4), or the walks of the size 32 or 64
        // a first pass did not end (5, 6).
        __device__ const int* walk_list_of(const Batch& b, int which, int* count) {
            if (which == 4) {
                *count = b.stats[STAT_REDO];
                return b.walk_redo;
            }
            if (which >= 5) {
                *count = b.stats[STAT_AGAIN + which - 5];
                return b.walk_again + b.stats[STAT_OFFSET + which - 4];
            }
            *count = b.stats[STAT_CLASS + which];
            return b.walk_list + b.stats[STAT_OFFSET + which];
        }

        __global__ void walk_classify_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int from = b.stats[STAT_WALK_FROM];
            for_each_item(b.stats[STAT_WALK_N], [&](int m) {
                const int n = from + m;
                WalkItem item = b.walk_queue[n];
                const MapView pv = load_map_view(scene, scene.lview_f_first[item.request.row] + item.request.view);
                WalkJob job;
                walk_prepare(scene, pv, item.request.depth, unpack3(b.ev.world[b.first + item.pair / b.pairs]), item.request.normal, &job);
                walk_point(job, item.request.fi, item.request.fj, item.request.width, step_a(pv) * length(pv.ax));
                float limit;
                item.share = -1.0f;
                item.half = 0.0f;
                if (!walk_window(job, &limit)) {
                    walk_add(WC_NONE, 1);
                    item.radius = -1;
                } else {
                    item.limit = limit;
                    item.radius = job.radius;
                }
                b.walk_queue[n] = item;
            });
        }

        // The walks go to their lists by the size of their window, in the order they are queued (the neighbours of a warp stay neighbours): in chunks of
        // WALK_CHUNK items, the count of each class of a chunk (walk_chunk_count_kernel), the scan of those counts that gives each chunk's first place in its class's
        // list and the class's size and first place (walk_chunk_scan_kernel), and the chunk's items to their places (walk_scatter_kernel).
        constexpr int WALK_CHUNK = 256;
        constexpr int WALK_CLASSES = 4;  // the three sizes of window, and the walk of levels

        // The class of a queued walk (-1: no usable edge, it is done).
        __device__ int walk_class_of(const Batch& b, int n) {
            const int radius = b.walk_queue[n].radius;
            return radius < 0 ? -1 : window_class(radius);
        }

        __global__ void __launch_bounds__(WALK_CHUNK) walk_chunk_count_kernel(const __grid_constant__ Batch b) {
            __shared__ int counts[WALK_CLASSES];
            const int from = b.stats[STAT_WALK_FROM], total = b.stats[STAT_WALK_N];
            const int chunks = (total + WALK_CHUNK - 1) / WALK_CHUNK;
            for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
                if (threadIdx.x < WALK_CLASSES) {
                    counts[threadIdx.x] = 0;
                }
                __syncthreads();
                const int m = chunk * WALK_CHUNK + threadIdx.x;
                const int c = m < total ? walk_class_of(b, from + m) : -1;
                for (int k = 0; k < WALK_CLASSES; ++k) {
                    const unsigned mask = __ballot_sync(0xffffffffu, c == k);
                    if ((threadIdx.x & 31u) == 0u && mask != 0u) {
                        atomicAdd(&counts[k], __popc(mask));
                    }
                }
                __syncthreads();
                if (threadIdx.x < WALK_CLASSES) {
                    b.walk_chunks[chunk * WALK_CLASSES + threadIdx.x] = counts[threadIdx.x];
                }
                __syncthreads();
            }
        }

        // One block: for each class the exclusive scan of its chunks' counts (in place); the class's size, then each class's first place in the list.
        __global__ void __launch_bounds__(256) walk_chunk_scan_kernel(const __grid_constant__ Batch b) {
            using Scan = cub::BlockScan<int, 256>;
            __shared__ typename Scan::TempStorage temp;
            const int chunks = (b.stats[STAT_WALK_N] + WALK_CHUNK - 1) / WALK_CHUNK;
            int at = 0;
            for (int c = 0; c < WALK_CLASSES; ++c) {
                int running = 0;
                for (int first = 0; first < chunks; first += 256) {
                    const int chunk = first + static_cast<int>(threadIdx.x);
                    int v = chunk < chunks ? b.walk_chunks[chunk * WALK_CLASSES + c] : 0, prefix, sum;
                    Scan(temp).ExclusiveSum(v, prefix, sum);
                    if (chunk < chunks) {
                        b.walk_chunks[chunk * WALK_CLASSES + c] = running + prefix;
                    }
                    running += sum;
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    b.stats[STAT_CLASS + c] = running;
                    b.stats[STAT_OFFSET + c] = at;
                }
                at += running;
            }
        }

        __global__ void __launch_bounds__(WALK_CHUNK) walk_scatter_kernel(const __grid_constant__ Batch b) {
            __shared__ int warp_counts[WALK_CLASSES][WALK_CHUNK / 32];
            const int from = b.stats[STAT_WALK_FROM], total = b.stats[STAT_WALK_N];
            const int chunks = (total + WALK_CHUNK - 1) / WALK_CHUNK;
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
            for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
                const int m = chunk * WALK_CHUNK + threadIdx.x;
                const int c = m < total ? walk_class_of(b, from + m) : -1;
                unsigned rank_in_warp = 0;
                for (int k = 0; k < WALK_CLASSES; ++k) {
                    const unsigned mask = __ballot_sync(0xffffffffu, c == k);
                    if (c == k) {
                        rank_in_warp = __popc(mask & ((1u << lane) - 1u));
                    }
                    if (lane == 0) {
                        warp_counts[k][warp] = __popc(mask);
                    }
                }
                __syncthreads();
                if (c >= 0) {
                    int before = 0;
                    for (unsigned w = 0; w < warp; ++w) {
                        before += warp_counts[c][w];
                    }
                    b.walk_list[b.stats[STAT_OFFSET + c] + b.walk_chunks[chunk * WALK_CLASSES + c] + before + static_cast<int>(rank_in_warp)] = from + m;
                }
                __syncthreads();
            }
        }

        // The windows of one size: a group of lanes (the window's columns; 16 lanes, or a warp) takes a walk from the list, builds the lit bits of its window,
        // finds the nearest edge and sums the share, and goes on to the next walk; the warp goes on while any group has one. `first`: the walks are of the next size up
        // (class `which`), taken in this smaller window first: one that ends in it (its nearest edge is nearer than the window's sure distance, and its share, if any,
        // is inside) is done, the others go to the list of their own size (window_walk, docs/design.md "The first pass in a smaller window").
        template <int W>
        __global__ void __launch_bounds__(128) window_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int which, int first) {
            constexpr int G = BitWindow<W>::GROUP;
            int count;
            const int* const list = walk_list_of(b, which, &count);
            const unsigned full = 0xffffffffu;
            const unsigned lig = (threadIdx.x & 31u) % G;
            for (;;) {
                int n = 0;
                if (lig == 0) {
                    n = atomicAdd(b.stats + STAT_WALK_NEXT, 1);
                }
                n = __shfl_sync(full, n, 0, G);
                const bool active = n < count;
                if (!__any_sync(full, active)) {
                    break;
                }
                const int index = list[min(n, count - 1)];
                const WalkItem item = b.walk_queue[index];
                const MapView pv = load_map_view(scene, scene.lview_f_first[item.request.row] + item.request.view);
                WalkJob job;
                walk_prepare(scene, pv, item.request.depth, unpack3(b.ev.world[b.first + item.pair / b.pairs]), item.request.normal, &job);
                walk_point(job, item.request.fi, item.request.fj, item.request.width, step_a(pv) * length(pv.ax));
#ifdef BCU_WALK_COUNTERS
                job.own_cell = b.ev.cell[b.first + item.pair / b.pairs];
                job.own_piece = static_cast<int>(b.ev.surface.word[b.first + item.pair / b.pairs] & 0xffffffffULL);
                job.hit_cell = scene.lhit_cell + scene.lhit_cell_first[pv.gv];
                job.hit_key = scene.lhit_key + scene.lhit_cell_first[pv.gv];
                job.hit_f = scene.lhit_f + 7 * scene.lhit_cell_first[pv.gv];
#endif
                constexpr int RADIUS = BitWindow<W>::RADIUS;
                const bool small = first == 1;  // (first 2: the check of the first pass, the walk in its own size, compared with what the queue holds)
                const int radius = small ? RADIUS : item.radius;
                const float sure = small ? window_sure_distance(item.request.fi, item.request.fj, RADIUS) : WINDOW_NOT_FIRST;
                const WindowAnswer answer = window_walk<W>(job, active, item.limit, radius, lig, sure);
                if (active && lig == 0) {
                    walk_add(W == 16 ? WC_WINDOWS_16 : (W == 32 ? WC_WINDOWS_32 : WC_WINDOWS_64), 1);
#ifdef BCU_WALK_COUNTERS
                    if (small) {
                        // the cells read: this window's and the walk's own (before the first pass), and how the walk ended
                        const int own = window_cells(job, item.radius), small = window_cells(job, RADIUS), at = W == 16 ? 0 : 1;
                        walk_add(at == 0 ? WC_FIRST32_WALKS : WC_FIRST64_WALKS, 1);
                        walk_add(at == 0 ? WC_FIRST32_CELLS_OWN : WC_FIRST64_CELLS_OWN, own);
                        walk_add(at == 0 ? WC_FIRST32_CELLS_FIRST : WC_FIRST64_CELLS_FIRST, small);
                        walk_add((at == 0 ? WC_FIRST32_UNSURE : WC_FIRST64_UNSURE) + answer.ending, 1);
                        if (answer.ending == WIN_NO_RAMP || answer.ending == WIN_SHARE) {
                            walk_add(at == 0 ? WC_FIRST32_CELLS_DONE_OWN : WC_FIRST64_CELLS_DONE_OWN, own);
                            walk_add(at == 0 ? WC_FIRST32_CELLS_DONE_FIRST : WC_FIRST64_CELLS_DONE_FIRST, small);
                        }
                    }
#endif
#ifdef BCU_VERIFY_FIRST
                    if (first == 2) {
                        walk_add(WC_VERIFY_WALKS, 1);
                        if (!answer.contained) {
                            walk_add(WC_VERIFY_LEFT, 1);
                        } else {
                            const WalkItem now = b.walk_queue[index];
                            const float diff = fabsf(answer.result - now.share) / fmaxf(fabsf(answer.result), 1.0f);
                            walk_add(WC_VERIFY_SHARE_DIFF, answer.result != now.share ? 1 : 0);
                            walk_add(WC_VERIFY_SHARE_BIG, diff > 1.0e-5f ? 1 : 0);
                            walk_add(WC_VERIFY_HALF_DIFF, answer.half != now.half ? 1 : 0);
                            walk_max(WC_VERIFY_SHARE_MAX, __float_as_int(diff));
                        }
                        continue;
                    }
#endif
                    if (small && !(answer.ending == WIN_NO_RAMP || answer.ending == WIN_SHARE)) {
                        const int c = which;
                        b.walk_again[b.stats[STAT_OFFSET + c] + atomicAdd(b.stats + STAT_AGAIN + c - 1, 1)] = index;
                    } else if (answer.contained) {
                        b.walk_queue[index].share = answer.result;
                        b.walk_queue[index].half = answer.half;
                    } else {
                        walk_add(WC_WINDOWS_LEFT, 1);
                        b.walk_redo[atomicAdd(b.stats + STAT_REDO, 1)] = index;
                    }
                }
            }
        }

        // The walks of levels for the windows that are larger (or whose footprint left theirs): a persistent kernel, a job a lane. A lane whose job is done takes
        // the next item of the list (one atomic a warp), and every step of every lane is the same step (walk_step), so a warp goes on while any of its lanes has a job.
        constexpr int WALK_BLOCK = 64;
        __global__ void __launch_bounds__(WALK_BLOCK) walk_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, int which) {
            int count;
            const int* const list = walk_list_of(b, which, &count);
            __shared__ WalkJob jobs[WALK_BLOCK];
            int stack[WALK_STACK];
            WalkJob& job = jobs[threadIdx.x];
            const unsigned full = 0xffffffffu;
            const unsigned lane = threadIdx.x & 31u;
            int mine = -1;
            bool drained = false;
            for (;;) {
                const unsigned want = __ballot_sync(full, mine < 0);
                if (want != 0u && !drained) {
                    const unsigned first = static_cast<unsigned>(__ffs(static_cast<int>(want)) - 1);
                    int base = 0;
                    if (lane == first) {
                        base = atomicAdd(b.stats + STAT_WALK_NEXT, __popc(want));
                    }
                    base = __shfl_sync(full, base, static_cast<int>(first));
                    drained = base >= count;
                    const int n = base + __popc(want & ((1u << lane) - 1u));
                    if (mine < 0 && n < count) {
                        mine = list[n];
                        const WalkItem item = b.walk_queue[mine];
                        const int entry = b.first + item.pair / b.pairs;
                        const MapView pv = load_map_view(scene, scene.lview_f_first[item.request.row] + item.request.view);
                        walk_prepare(scene, pv, item.request.depth, unpack3(b.ev.world[entry]), item.request.normal, &job);
                        walk_add(WC_KIND_BEGIN, 1);
                        walk_begin(job, stack, item.request.fi, item.request.fj, item.request.width, step_a(pv) * length(pv.ax));
                    }
                }
                if (mine >= 0) {
                    walk_lanes();
                    if (job.done == 0) {
                        walk_step(job, stack);
                    }
                    if (job.done != 0) {
                        b.walk_queue[mine].share = job.result;
                        b.walk_queue[mine].half = job.half;
                        mine = -1;
                    }
                }
                if (drained && !__any_sync(full, mine >= 0)) {
                    break;
                }
            }
        }

        // What a pair does with the walk's answer: its value, or its tail where the receiver's own shadows are still to be taken.
        __global__ void walk_finish_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            const int from = b.stats[STAT_WALK_FROM];
            for_each_item(b.stats[STAT_WALK_N], [&](int m) {
                const int n = from + m;
                const WalkItem item = b.walk_queue[n];
                const int t = item.pair;
                const int i = t / b.pairs;
                const int line = b.ev.line[b.first + i];
                Unresolved done;
                done.has_line = false;
                const PairStatus status = pair_pencil_walked(scene, b.ev.cell[b.first + i], item.request, item.share, item.weighted, &done.value);
                if (status == PAIR_TAIL) {
                    push_tail(b, n);
                    return;
                }
                settle(b, line, status, done, t);
            });
        }

        // The ramp's second part (the receiver's own shadows on the ramp's share), a job a pencil pair. The pair's share is the map's answer t.share cut by
        // the shadows of the receiver's triangles over the strips of its footprint. A job's cones are made once (setup); its strips (a row of the footprint is a
        // few, or the whole square where the map's cell is the receiver) are each against the cones: open at once, dark, or a number of lines, and the strips with
        // lines go by that number to the kernels of their class, which find the open area directly (strip_area.cuh).
        constexpr int TAIL_OVER = 2, TAIL_DEFERRED = 4, TAIL_PENDING = 16;  // bits of a job's state (pending: it has strips in the pool and ends when the pool is emptied)

        struct TailJob {
            RampTail tail;
            int cone_first, cone_count, item, pair;
        };

        struct RowItem {
            int job, row, x;
        };

        struct StripItem {
            int job;
            float left, right, bottom, top;
        };

        constexpr float STRIP_SMALLEST = 1.0e-6f;  // the half size below which a strip is not cut again
        constexpr int QUEUE_SLOTS = 65536;         // the items the queue of the strip kernel holds at once
        constexpr int QUEUE_LIST = 256;            // the cones a part inherits (more than these: the job's whole list)
        constexpr int QUEUE_FEW = 32;              // the lines of a strip the small room takes
        constexpr int QUEUE_BLOCK_WARPS = 8;       // the warps of a block of the queue kernel

        // A strip in the queue: where it came from (the lines of the strip it was cut from and of the one before) and the number of cones in its slot's list.
        struct QueueItem {
            StripItem strip;
            int list_count;  // -1: the job's own list
            int lines_up, lines_up2;
        };
        static_assert(sizeof(QueueItem) == 8 * sizeof(int), "the queue's items are read as eight words");

        // The counters of the window (zeroed with it, up to TC_DEFERRED) and of the round.
        enum TailCounter : int {
            TC_ROWS = 0,
            TC_CONES,
            TC_STRIPS,
            TC_NEXT,
            TC_HAND0,  // the strips handed to the room of 128 lines, and of 512
            TC_HAND1,
            TC_UNFIT0,  // the strips of the two lists of those the largest room did not fit
            TC_UNFIT1,
            TC_QHEAD,  // the queue's items taken and reserved, those announced and not taken, the strips of the input taken, the items not yet finished
            TC_QTAIL,
            TC_QAVAIL,
            TC_QINIT,
            TC_OUTSTANDING,
            TC_CLASS,
            TC_CURSOR = TC_CLASS + STRIP_CLASSES,
            TC_JOBS = TC_CURSOR + STRIP_CLASSES,  // the jobs with cones of the window
            TC_HAND_LINES,                        // the lines of the strips the queue handed over (the room they need in the pool, at most)
            TC_DEFERRED,  // the jobs the pools of a window had no room for, in the rounds of a pass (two, taken in turn)
            TC_STREAM = TC_DEFERRED + 2,  // the cones of a round the count wrote to the stream (zeroed with the round)
            TC_COUNT = TC_STREAM + 1
        };

        // A cone of a job in the round's stream (the count's walk of the job's tree writes one for each cone it finds): the job's place in the round's list, the cone's number
        // in the job and its triangle. After the scans each goes to its place in the round's order (the job's first cone and its number), a pair of job and triangle.
        struct ConeEntry {
            int job, number, triangle;
        };

        // The pool's own counters, after the room kernels' ones: the strips, the cones and the pending jobs in it, and the strips whose parent is the pending job already.
        enum PoolCounter : int { POOL_STRIPS = TC_COUNT, POOL_CONES, POOL_PENDING, POOL_FIXED, POOL_COUNT };

        // A window of a round: the jobs of the round's list from `first` to `last` (those with cones, `jobs` of them, take the window's places), with their cones and
        // rows; `over`: the job alone (or the rest of the list, where the plan has no more windows) fits no window and is not read.
        struct WindowPlan {
            int first, last, jobs, cones, rows, over;
        };

        // A job with strips in the pool: what its end needs (the event's line, the pair's term, the share the map gave, the open area so far), and its state.
        struct PendingJob {
            float3 weighted;
            float share, area;
            int line, state;
#ifdef BCU_DUMP_SHARES
            unsigned long long key;
#endif
        };

        // The strips the small room of the queue did not take, kept until a wave's end: each a job of its own (its cones are the lines it needs, as cones that have
        // those sides only, in the strip's own coordinates) and a strip of the whole of it; `parent` is the window's job, then the pending job. The counters are the
        // room kernels' (TailCounter), then the pool's own.
        struct TailPool {
            PendingJob* pending;
            TailJob* jobs;
            StripItem* strips;
            int *parent, *lines, *state;
            float* area;
            SkyCone* cones;
            int* counters;
            int strip_capacity, cone_capacity;
        };
        struct TailBatch {
            TailJob* jobs;
            float* area;
            int* state;
            SkyCone* cones;
            RowItem* rows;
            StripItem* staged;  // the strips with lines, as the rows made them
            StripItem* sorted;  // and by class
            StripItem* split[2];  // the strips handed to the larger rooms (up to 128 lines, more)
            StripItem* unfit[2];  // the strips the largest room did not fit: the input of the next round of cutting, and what that round leaves
            QueueItem* queue;  // the queue of the strip kernel: its items, the cones each inherits, and the stamp of each slot (2 g: free for generation g, 2 g + 1: full)
            unsigned short* queue_list;
            int* queue_stamp;
            unsigned char* klass;
            int* counters;
            int job_capacity, cone_capacity, row_capacity, strip_capacity, stream_capacity;
            // The round's cones are written by the count to a stream (the memory of the window's strip lists, which are not in use yet), then placed in the plan's order into
            // two arrays (the lists of walks, which are done): the job (its place in the round's list) and the triangle of each. The frames, what a cone needs of its job's
            // source, a slot of the window's jobs each, take the last strip list for the time between the job kernel and the first strips.
            ConeEntry* stream;
            int *ordered_job, *ordered_triangle;
            ConeFrame* frames;
            // The plan of a round: for each job of the round's list its cones and rows, then (scanned) the sums up to it and the number of jobs with cones up to it; the windows
            // cut from them; a window's job is `pend`ing (its pending job, or -1).
            int *plan_cones, *plan_rows, *plan_rank;
            WindowPlan* plan;
            int plan_capacity;
            int* pend;
            TailPool pool;
        };

        // A job of the tail list: its ramp's tail, the cone source and the event. False where the job has no cone source (no triangle can shadow it).
        __device__ inline bool tail_prepare(const SceneView& scene, const Batch& b, int index, TailJob& job, ConeSource* source, MapView* pv, DirectEvent* e) {
            const WalkItem item = b.walk_queue[index];
            const int t = item.pair;
            *e = load_event(scene, b, t / b.pairs);
            job.item = index;
            job.pair = t;
            job.cone_first = job.cone_count = 0;
            const RampEvent ev = ramp_event(*e);
            *pv = load_map_view(scene, scene.lview_f_first[item.request.row] + item.request.view);
            ramp_tail_make(scene, *pv, item.request.row, item.request.view, item.request.fi, item.request.fj, item.request.depth, item.request.width, item.half, item.share, e->xw,
                           item.request.normal, ev, &job.tail);
            return cone_source(scene, *pv, ev, job.tail.width, source);
        }

        // The rows of a job with cones.
        __device__ inline int tail_rows(const TailJob& job) {
            return job.tail.map_cell_is_receiver ? 1 : max(0, job.tail.y1 - job.tail.y0);
        }

        // One thread a job of the round's list: the cones its walk of the cell's tree finds, each written to the round's stream (a warp's cones of one step by one atomic
        // add) with the job and the cone's number, and the job's rows. A job with none ends here (its value is the map's share); the others are counted for the plan of the
        // windows. A job the stream has no room for (some of its cones had none) goes to the next round's list. The warp walks while any lane has a cone to find.
        __global__ void tail_count_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, const __grid_constant__ TailBatch tb, const int* item_in, int count, const int* live,
                                          int* spare_item, int mine) {
            const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const unsigned full = 0xffffffffu, lane = threadIdx.x & 31u;
            const bool taken = j < count && j < *live;
            if (j < count) {
                tb.plan_cones[j] = tb.plan_rows[j] = tb.plan_rank[j] = 0;
            }
            TailJob job;
            ConeSource source;
            MapView pv;
            DirectEvent e;
            bool walking = false;
            if (taken) {
                walk_add(WC_JOBS, 1);
                walking = tail_prepare(scene, b, item_in[j], job, &source, &pv, &e);
            }
            ConeCursor cursor;
            if (walking) {
                cursor_start(source, &cursor);
            }
            int cones = 0;
            bool dropped = false;
            const bool had_source = walking;
            while (__any_sync(full, walking)) {
                SkyCone cone;
                int id = 0;
                bool got = false;
                if (walking) {
                    got = next_cone(source, &cursor, &cone, &id);
                    walking = got;
                }
                const unsigned found = __ballot_sync(full, got);
                if (found != 0u) {
                    const int leader = __ffs(static_cast<int>(found)) - 1;
                    int base = 0;
                    if (static_cast<int>(lane) == leader) {
                        base = atomicAdd(tb.counters + TC_STREAM, __popc(found));
                    }
                    base = __shfl_sync(full, base, leader);
                    if (got) {
                        const int at = base + __popc(found & ((1u << lane) - 1u));
                        if (at < tb.stream_capacity) {
                            tb.stream[at] = ConeEntry{j, cones, id};
                            ++cones;
                        } else {
                            dropped = true;
                            walking = false;
                        }
                    }
                }
            }
            if (!taken) {
                return;
            }
            if (dropped) {
                spare_item[atomicAdd(tb.counters + mine, 1)] = item_in[j];
                return;
            }
#ifdef BCU_WALK_COUNTERS
            if (had_source) {
                walk_add(cones > 0 ? WC_CONE_JOBS_WITH : WC_CONE_JOBS_WITHOUT, 1);
                walk_add(cones > 0 ? WC_CONE_NODES_WITH : WC_CONE_NODES_WITHOUT, cursor.nodes);
                walk_add(cones > 0 ? WC_CONE_TESTED_WITH : WC_CONE_TESTED_WITHOUT, cursor.tested);
                walk_exact(cones > 0 ? WE_NODES_WITH : WE_NODES_WITHOUT, cursor.nodes);
                walk_exact(cones > 0 ? WE_TESTED_WITH : WE_TESTED_WITHOUT, cursor.tested);
                walk_max(WC_CONE_MAX_NODES, cursor.nodes);
                walk_max(WC_CONE_MAX_TESTED, cursor.tested);
            }
#endif
            if (had_source) {
                walk_add(WC_JOBS_CONES, cones > 0 ? 1 : 0);
                walk_hist(WH_CONES, cones);
            }
            if (cones == 0) {
                const float share = job.tail.share;
                walk_add(share > 0.0f ? WC_END_SAME : WC_END_ZERO, 1);
                if (share > 0.0f) {
                    const int line = b.ev.line[b.first + job.pair / b.pairs];
                    add_pair_value(b, line, share * b.walk_queue[job.item].weighted);
                }
                return;
            }
            const int rows = tail_rows(job);
            walk_hist(WH_ROWS, rows);
            tb.plan_cones[j] = cones;
            tb.plan_rows[j] = rows;
            tb.plan_rank[j] = 1;
        }

        // The stream's cones to the round's order (after the scans): a cone's place is its job's first (the scanned count before it) and its number. The entries of a job the
        // stream had no room for (its count is 0) are not placed.
        __global__ void tail_place_kernel(const __grid_constant__ TailBatch tb) {
            for_each_item(min(tb.counters[TC_STREAM], tb.stream_capacity), [&](int i) {
                const ConeEntry entry = tb.stream[i];
                const int before = entry.job > 0 ? tb.plan_cones[entry.job - 1] : 0;
                if (entry.number < tb.plan_cones[entry.job] - before) {
                    tb.ordered_job[before + entry.number] = entry.job;
                    tb.ordered_triangle[before + entry.number] = entry.triangle;
                }
            });
        }

        // The windows: from the list's start the most jobs whose cones, rows and number (of those with cones) the pools take (the three arrays are the scans of the counts). A job
        // that fills the pools alone is a window of its own, not read; so is the rest of the list where the plan has no more windows.
        __global__ void tail_plan_kernel(const __grid_constant__ TailBatch tb, int n, int* windows) {
            int first = 0, w = 0;
            while (first < n) {
                const int base_c = first > 0 ? tb.plan_cones[first - 1] : 0, base_r = first > 0 ? tb.plan_rows[first - 1] : 0, base_z = first > 0 ? tb.plan_rank[first - 1] : 0;
                int lo = first, hi = n;  // the last end that fits
                while (lo < hi) {
                    const int mid = lo + (hi - lo + 1) / 2;
                    const bool fits = tb.plan_cones[mid - 1] - base_c <= tb.cone_capacity && tb.plan_rows[mid - 1] - base_r <= tb.row_capacity && tb.plan_rank[mid - 1] - base_z <= tb.job_capacity;
                    if (fits) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                int over = 0, last = lo;
                if (w == tb.plan_capacity - 1 && last < n) {
                    over = 1;
                    last = n;
                } else if (last < n && lo == first) {
                    over = 1;
                    last = first + 1;
                }
                WindowPlan plan;
                plan.first = first;
                plan.last = last;
                plan.jobs = tb.plan_rank[last - 1] - base_z;
                plan.cones = tb.plan_cones[last - 1] - base_c;
                plan.rows = tb.plan_rows[last - 1] - base_r;
                plan.over = over;
                tb.plan[w++] = plan;
                first = last;
            }
            *windows = w;
        }

        // The window's counters from its plan.
        __global__ void tail_window_kernel(const __grid_constant__ TailBatch tb, int w) {
            const WindowPlan plan = tb.plan[w];
            tb.counters[TC_JOBS] = plan.over != 0 ? 0 : plan.jobs;
            tb.counters[TC_ROWS] = plan.over != 0 ? 0 : plan.rows;
            tb.counters[TC_CONES] = plan.over != 0 ? 0 : plan.cones;
        }

        // The window's jobs, a thread each job of its range of the list: those with cones take the next place of the window, set up their job (the cones' place, the rows,
        // the frame their cones are made from). The jobs of a window that is `over` are not read.
        __global__ void tail_job_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, const __grid_constant__ TailBatch tb, const int* item_in, int w) {
            const WindowPlan plan = tb.plan[w];
            const int base_c = plan.first > 0 ? tb.plan_cones[plan.first - 1] : 0, base_r = plan.first > 0 ? tb.plan_rows[plan.first - 1] : 0, base_z = plan.first > 0 ? tb.plan_rank[plan.first - 1] : 0;
            for_each_item(plan.last - plan.first, [&](int k) {
                const int j = plan.first + k;
                const int cones = tb.plan_cones[j] - (j > 0 ? tb.plan_cones[j - 1] : 0);
                if (cones == 0) {
                    return;
                }
                if (plan.over != 0) {
                    const WalkItem item = b.walk_queue[item_in[j]];
                    walk_add(WC_END_OVER, 1);
                    atomicAdd(b.stats + STAT_OVERFLOW, 1);
                    atomicAdd(&b.ev.counts[b.ev.line[b.first + item.pair / b.pairs]].z, 1);
                    return;
                }
                const int slot = tb.plan_rank[j] - 1 - base_z;
                const int rows = tb.plan_rows[j] - (j > 0 ? tb.plan_rows[j - 1] : 0);
                const int first = tb.plan_cones[j] - cones - base_c, r0 = tb.plan_rows[j] - rows - base_r;
                TailJob& job = tb.jobs[slot];
                ConeSource source;
                MapView pv;
                DirectEvent e;
                tail_prepare(scene, b, item_in[j], job, &source, &pv, &e);
                tb.frames[slot] = source.frame;
                tb.area[slot] = 0.0f;
                tb.state[slot] = 0;
                tb.pend[slot] = -1;
                job.cone_first = first;
                job.cone_count = cones;
                atomicAdd(b.stats + STAT_CONES_MADE, cones);
                for (int r = 0; r < rows; ++r) {
                    tb.rows[r0 + r] = RowItem{slot, job.tail.map_cell_is_receiver ? -1 : job.tail.y0 + r, job.tail.x0};
                }
            });
        }

        // The window's cones, a thread each cone of its range of the round's order: the cone of its triangle from its job's frame, into its place in the window.
        __global__ void tail_cone_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ TailBatch tb, int w) {
            const WindowPlan plan = tb.plan[w];
            if (plan.over != 0) {
                return;
            }
            const int base_c = plan.first > 0 ? tb.plan_cones[plan.first - 1] : 0, base_z = plan.first > 0 ? tb.plan_rank[plan.first - 1] : 0;
            for_each_item(plan.cones, [&](int c) {
                SkyCone cone;
                triangle_cone(scene, tb.frames[tb.plan_rank[tb.ordered_job[base_c + c]] - 1 - base_z], tb.ordered_triangle[base_c + c], &cone);
                tb.cones[c] = cone;
            });
        }

        // One thread a row of a job: its strips (the lit runs of the row, or the whole square) against the cones. A strip no cone is on adds its area to the job
        // at once, a covered one adds nothing, the others are staged with their class.
        __global__ void strip_classify_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ TailBatch tb) {
            for_each_item(min(tb.counters[TC_ROWS], tb.row_capacity), [&](int r) {
                if (tb.rows[r].job < 0) {
                    return;
                }
                const RowItem item = tb.rows[r];
                const TailJob& job = tb.jobs[item.job];
                const RampTail& t = job.tail;
                const SkyCone* cones = tb.cones + job.cone_first;
                float open = 0.0f;
                const auto strip = [&](float left, float right, float bottom, float top) {
                    int lines;
                    const int kind = strip_kind(cones, job.cone_count, 0.5f * (left + right), 0.5f * (bottom + top), 0.5f * (right - left), 0.5f * (top - bottom), &lines);
                    walk_add(WC_STRIPS, 1);
                    if (kind == STRIP_OPEN) {
                        walk_add(WC_STRIPS_OPEN, 1);
                        open += (right - left) * (top - bottom);
                    } else if (kind == STRIP_DARK) {
                        walk_add(WC_STRIPS_DARK, 1);
                    } else {
                        walk_hist(WH_LINES, lines);
                        const int at = atomicAdd(tb.counters + TC_STRIPS, 1);
                        if (at >= tb.strip_capacity) {
                            atomicOr(tb.state + item.job, TAIL_DEFERRED);
                        } else {
                            const int klass = strip_class(lines);
                            tb.staged[at] = StripItem{item.job, left, right, bottom, top};
                            tb.klass[at] = static_cast<unsigned char>(klass);
                            atomicAdd(tb.counters + TC_CLASS + klass, 1);
                        }
                    }
                };
                if (item.row < 0) {
                    strip(-0.5f, 0.5f, -0.5f, 0.5f);
                } else {
                    const MapView pv = load_map_view(scene, scene.lview_f_first[t.row] + t.view);
                    tail_row(scene, t, pv, item.row, item.x, [&](float left, float right, float bottom, float top, int) {
                        strip(left, right, bottom, top);
                        return true;
                    });
                }
                if (open > 0.0f) {
                    atomicAdd(tb.area + item.job, open);
                }
            });
        }

        // The staged strips by class: a thread a strip puts it at its class's next place.
        __global__ void strip_sort_kernel(const __grid_constant__ TailBatch tb, int* total) {
            int staged = 0, at[STRIP_CLASSES];
            for (int c = 0; c < STRIP_CLASSES; ++c) {
                at[c] = staged;
                staged += tb.counters[TC_CLASS + c];
            }
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                atomicAdd(total, staged);
            }
            for_each_item(staged, [&](int s) {
                const int c = tb.klass[s];
                tb.sorted[at[c] + atomicAdd(tb.counters + TC_CURSOR + c, 1)] = tb.staged[s];
            });
        }

        // The area the strips leave open. One kernel of persistent warps shares a queue in device memory: a warp takes an item (the queue's first, else the next of
        // the strips the rows made, the heaviest class first), finds the strip's area in a small room (32 lines) or, where the strip has more lines (or more
        // distinct break heights than the room holds), cuts it in four (in two along the longer side where the sides differ by more than 2) and pushes the parts that
        // have lines; a part that no cone is on is open, one a cone covers is dark, and both end at the cut. A part inherits the cones that are on its parent (the
        // list is kept with its slot, up to QUEUE_LIST of them). A warp never waits while it holds work: it waits for an item only with none in hand, and the
        // counter of the items not yet finished tells when all are done. A strip that cutting does not help (its lines are not fewer than three quarters of those
        // two cuts above, or it has become too small), or that the queue has no room for, goes to the larger rooms, which run after the queue kernel.
        __device__ inline int load_now(const int* p) {
            return *reinterpret_cast<const volatile int*>(p);
        }

        // A strip no cutting helps goes to the larger rooms' list (the first for up to 128 lines, the second above).
        __device__ inline void strip_hand_over(const TailBatch& tb, const StripItem& strip, int lines) {
            const int k = lines <= 128 ? 0 : 1;
            const int at = atomicAdd(tb.counters + TC_HAND0 + k, 1);
            atomicAdd(tb.counters + TC_HAND_LINES, lines);
            if (at < tb.strip_capacity) {
                tb.split[k][at] = strip;
            } else {
                atomicOr(tb.state + strip.job, TAIL_OVER);
            }
        }

        template <int W>
        __global__ void __launch_bounds__(32 * W, 4) strip_queue_kernel(const __grid_constant__ TailBatch tb, const StripItem* in, int in_counter) {
            using Room = WarpRoom<QUEUE_FEW, 128>;
            __shared__ Room rooms[W];
            __shared__ unsigned short lists[W][QUEUE_LIST];
            const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
            Room& room = rooms[warp];
            unsigned short* mine = lists[warp];
            int* const c = tb.counters;
            const int count = min(load_now(c + in_counter), tb.strip_capacity);
            for (;;) {
                int act = 0, n = 0;  // 1: the queue's item n, 2: the strip n of the input, 3: all done, 0: nothing yet
                if (lane == 0) {
                    if (load_now(c + TC_QAVAIL) > 0) {
                        if (atomicSub(c + TC_QAVAIL, 1) > 0) {
                            n = atomicAdd(c + TC_QHEAD, 1);  // (an item is announced for each ticket: it is, or soon will be, in its slot)
                            act = 1;
                        } else {
                            atomicAdd(c + TC_QAVAIL, 1);
                        }
                    }
                    if (act == 0 && load_now(c + TC_QINIT) < count) {
                        n = atomicAdd(c + TC_QINIT, 1);
                        act = n < count ? 2 : 0;
                    }
                    if (act == 0 && load_now(c + TC_OUTSTANDING) == 0) {
                        act = 3;
                    }
                }
                act = __shfl_sync(WARP_FULL, act, 0);
                n = __shfl_sync(WARP_FULL, n, 0);
                if (act == 3) {
                    return;
                }
                if (act == 0) {
                    __nanosleep(128);
                    continue;
                }
                QueueItem item;
                if (act == 2) {
                    item.strip = in[count - 1 - n];
                    item.list_count = -1;
                    item.lines_up = item.lines_up2 = 0;
                } else {
                    const int slot = n % QUEUE_SLOTS, gen = n / QUEUE_SLOTS;
                    if (lane == 0) {
                        while (load_now(tb.queue_stamp + slot) != 2 * gen + 1) {
                            __nanosleep(32);
                        }
                        __threadfence();
                    }
                    __syncwarp();
                    const int word = lane < 8 ? __ldcg(reinterpret_cast<const int*>(tb.queue + slot) + lane) : 0;
                    int w[8];
                    for (int k = 0; k < 8; ++k) {
                        w[k] = __shfl_sync(WARP_FULL, word, k);
                    }
                    item.strip.job = w[0];
                    item.strip.left = __int_as_float(w[1]);
                    item.strip.right = __int_as_float(w[2]);
                    item.strip.bottom = __int_as_float(w[3]);
                    item.strip.top = __int_as_float(w[4]);
                    item.list_count = w[5];
                    item.lines_up = w[6];
                    item.lines_up2 = w[7];
                    for (int k = lane; k < item.list_count; k += 32) {
                        mine[k] = __ldcg(tb.queue_list + static_cast<std::size_t>(slot) * QUEUE_LIST + k);
                    }
                    __syncwarp();
                    if (lane == 0) {
                        __threadfence();
                        *reinterpret_cast<volatile int*>(tb.queue_stamp + slot) = 2 * gen + 2;  // (the slot is free: the item is in this warp's hands)
                    }
                }
#ifdef BCU_WALK_COUNTERS
                const long long began = clock64();
#endif
                const int job_id = item.strip.job;
                const TailJob& job = tb.jobs[job_id];
                const SkyCone* cones = tb.cones + job.cone_first;
                const unsigned short* list = item.list_count >= 0 ? mine : nullptr;
                const int cone_count = item.list_count >= 0 ? item.list_count : job.cone_count;
                const float left = item.strip.left, right = item.strip.right, bottom = item.strip.bottom, top = item.strip.top;
                const float cx = 0.5f * (left + right), cy = 0.5f * (bottom + top), hx = 0.5f * (right - left), hy = 0.5f * (top - bottom);
                float sum = 0.0f;
                bool cut = false;
                int lines = 0;
                const WarpPart state = warp_part_state(cones, list, cone_count, cx, cy, hx, hy, lane);
                if (!state.dark) {
                    lines = state.lines;
                    if (lines == 0) {
                        sum = 4.0f * hx * hy;
                    } else if (lines <= QUEUE_FEW) {
                        int kind = 0, lines_here = 0, breaks_here = 0;
                        float area = 0.0f;
                        if (warp_strip_area(room, cones, list, cone_count, cx, cy, hx, hy, lane, &kind, &area, &lines_here, &breaks_here) == WARP_AREA) {
                            sum = area;
                            if (lane == 0) {
                                walk_add(WC_WARP_STRIPS, 1);
                                walk_add(WC_WARP_LINES, lines_here);
                                walk_add(WC_WARP_BREAKS, breaks_here);
                                walk_fine(WF_LEAF_LINES, static_cast<float>(lines_here));
                                walk_fine(WF_LEAF_BREAKS, static_cast<float>(breaks_here));
                            }
                        } else {
                            cut = true;
                        }
                    } else {
                        cut = true;
                    }
                }
#ifdef BCU_WALK_COUNTERS
                if (lane == 0 && !cut) {
                    walk_fine(WF_AREA_CYCLES, static_cast<float>(clock64() - began));
                }
                const long long cut_began = clock64();
#endif
                if (cut) {
                    const bool helps = !(item.lines_up2 > 0 && 4 * lines > 3 * item.lines_up2) && fminf(hx, hy) >= STRIP_SMALLEST;
                    if (!helps) {
                        if (lane == 0) {
                            walk_add(WC_WARP_HANDOFFS, 1);
                            strip_hand_over(tb, item.strip, lines);
                        }
                    } else {
                        if (lane == 0) {
                            walk_add(WC_STRIP_SPLITS, 1);
                            walk_fine(WF_CUT_LINES, static_cast<float>(lines));
                        }
                        const int nx = hy > 2.0f * hx ? 1 : 2, ny = hx > 2.0f * hy ? 1 : 2;
#ifdef BCU_WALK_COUNTERS
                        const long long t_state = clock64();
#endif
                        StripItem part[4];
                        WarpPart seen[4];
                        unsigned push_mask = 0;
                        int pushes = 0;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            if (p >= nx * ny) {
                                continue;
                            }
                            const int i = p % nx, j = p / nx;
                            part[p] = StripItem{job_id, nx == 1 ? left : (i == 0 ? left : cx), nx == 1 ? right : (i == 0 ? cx : right), ny == 1 ? bottom : (j == 0 ? bottom : cy),
                                                ny == 1 ? top : (j == 0 ? cy : top)};
                            const float pcx = 0.5f * (part[p].left + part[p].right), pcy = 0.5f * (part[p].bottom + part[p].top);
                            const float phx = 0.5f * (part[p].right - part[p].left), phy = 0.5f * (part[p].top - part[p].bottom);
                            seen[p] = warp_part_state(cones, list, cone_count, pcx, pcy, phx, phy, lane);
                            if (seen[p].dark) {
                                continue;
                            }
                            if (seen[p].lines == 0) {
                                sum += 4.0f * phx * phy;
                            } else {
                                push_mask |= 1u << p;
                                ++pushes;
                            }
                        }
#ifdef BCU_WALK_COUNTERS
                        const long long t_reserve = clock64();
                        if (lane == 0) {
                            walk_add(WC_CUT_STATE_CYCLES, t_reserve - t_state);
                        }
#endif
                        if (pushes > 0) {
                            int queued = 0, first = 0;
                            if (lane == 0) {
                                atomicAdd(c + TC_OUTSTANDING, pushes);  // (raised before the parts are pushed)
                                // Room is looked for with a margin for what the other warps reserve meanwhile (four parts each at most).
                                const int margin = 4 * static_cast<int>(gridDim.x) * W;
                                if (load_now(c + TC_QTAIL) - load_now(c + TC_QHEAD) + pushes <= QUEUE_SLOTS - margin) {
                                    queued = 1;
                                    first = atomicAdd(c + TC_QTAIL, pushes);
                                } else {
                                    atomicAdd(c + TC_OUTSTANDING, -pushes);
                                }
                            }
                            queued = __shfl_sync(WARP_FULL, queued, 0);
                            first = __shfl_sync(WARP_FULL, first, 0);
#ifdef BCU_WALK_COUNTERS
                            const long long t_write = clock64();
                            if (lane == 0) {
                                walk_add(WC_CUT_RESERVE_CYCLES, t_write - t_reserve);
                            }
#endif
                            int taken = 0;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                if ((push_mask & (1u << p)) == 0) {
                                    continue;
                                }
                                if (queued == 0) {
                                    if (lane == 0) {
                                        walk_add(WC_QUEUE_FULL, 1);
                                        strip_hand_over(tb, part[p], seen[p].lines);
                                    }
                                    continue;
                                }
                                const int q = first + taken++, slot = q % QUEUE_SLOTS, gen = q / QUEUE_SLOTS;
                                if (lane == 0) {
#ifdef BCU_WALK_COUNTERS
                                    const long long t_wait = clock64();
#endif
                                    while (load_now(tb.queue_stamp + slot) != 2 * gen) {
                                        __nanosleep(32);
                                    }
#ifdef BCU_WALK_COUNTERS
                                    walk_add(WC_CUT_WAIT_CYCLES, clock64() - t_wait);
#endif
                                }
                                __syncwarp();
                                const bool inherit = seen[p].touching <= QUEUE_LIST;
                                if (inherit) {
                                    const float pcx = 0.5f * (part[p].left + part[p].right), pcy = 0.5f * (part[p].bottom + part[p].top);
                                    warp_part_list(cones, list, cone_count, pcx, pcy, 0.5f * (part[p].right - part[p].left), 0.5f * (part[p].top - part[p].bottom), lane,
                                                   tb.queue_list + static_cast<std::size_t>(slot) * QUEUE_LIST);
                                }
                                __threadfence();
                                __syncwarp();
                                if (lane == 0) {
                                    tb.queue[slot] = QueueItem{part[p], inherit ? seen[p].touching : -1, lines, item.lines_up};
                                    __threadfence();
                                    *reinterpret_cast<volatile int*>(tb.queue_stamp + slot) = 2 * gen + 1;
                                    __threadfence();
                                    atomicAdd(c + TC_QAVAIL, 1);
                                    walk_add(WC_QUEUE_PUSHED, 1);
                                }
                            }
#ifdef BCU_WALK_COUNTERS
                            if (lane == 0) {
                                walk_add(WC_CUT_WRITE_CYCLES, clock64() - t_write);
                            }
#endif
                        }
                    }
                }
                if (lane == 0) {
                    if (sum > 0.0f) {
                        atomicAdd(tb.area + job_id, sum);
                    }
                    atomicAdd(c + TC_OUTSTANDING, -1);
#ifdef BCU_WALK_COUNTERS
                    if (cut) {
                        walk_fine(WF_CUT_CYCLES, static_cast<float>(clock64() - cut_began));
                    }
#endif
#ifdef BCU_WALK_COUNTERS
                    walk_add(WC_WARP_CYCLES, clock64() - began);
                    walk_fine(WF_STRIP_CYCLES, static_cast<float>(clock64() - began));
#endif
                }
                __syncwarp();
            }
        }

        // The queue's start: its counters are zero, the strips of the input (those in the counter `from`) are all still to do, and the list the
        // round leaves of the strips the largest room does not fit is empty.
        __global__ void strip_queue_start_kernel(const __grid_constant__ TailBatch tb, int from, int leaves) {
            int* const c = tb.counters;
            c[TC_QHEAD] = c[TC_QTAIL] = c[TC_QAVAIL] = c[TC_QINIT] = c[TC_HAND0] = c[TC_HAND1] = c[TC_NEXT] = 0;
            c[TC_OUTSTANDING] = min(c[from], tb.strip_capacity);
            if (leaves >= 0) {
                c[leaves] = 0;
            }
        }

        // A larger room's pass over the strips handed to it: a strip each time, in a room of L lines; one it does not fit goes to `out` (the next room), or, with
        // none, the job is not read.
        template <int L, int B, int W>
        __global__ void __launch_bounds__(32 * W) strip_room_kernel(const __grid_constant__ TailBatch tb, const StripItem* in, int in_counter, StripItem* out, int out_counter, bool recut) {
            __shared__ WarpRoom<L, B> rooms[W];
            const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
            WarpRoom<L, B>& room = rooms[warp];
            const int total = min(load_now(tb.counters + in_counter), tb.strip_capacity);
            for (;;) {
                int n = 0;
                if (lane == 0) {
                    n = atomicAdd(tb.counters + TC_NEXT, 1);
                }
                n = __shfl_sync(WARP_FULL, n, 0);
                if (n >= total) {
                    return;
                }
                const StripItem cur = in[n];
                const TailJob& job = tb.jobs[cur.job];
                const float cx = 0.5f * (cur.left + cur.right), cy = 0.5f * (cur.bottom + cur.top), hx = 0.5f * (cur.right - cur.left), hy = 0.5f * (cur.top - cur.bottom);
                int kind = 0, lines_here = 0, breaks_here = 0;
                float area = 0.0f;
#ifdef BCU_WALK_COUNTERS
                const long long began = clock64();
#endif
                const int result = warp_strip_area(room, tb.cones + job.cone_first, nullptr, job.cone_count, cx, cy, hx, hy, lane, &kind, &area, &lines_here, &breaks_here);
#ifdef BCU_WALK_COUNTERS
                if (lane == 0) {
                    walk_add(WC_WARP_CYCLES, clock64() - began);
                    walk_fine(WF_ROOM_CYCLES, static_cast<float>(clock64() - began));
                }
#endif
                if (lane == 0) {
                    if (result == WARP_AREA) {
                        if (area > 0.0f) {
                            atomicAdd(tb.area + cur.job, area);
                        }
                    } else if (out != nullptr && (!recut || fminf(hx, hy) >= STRIP_SMALLEST)) {
                        // (what the last room does not fit is cut again; a strip too small to cut that no room fits is not read, so the cuts end)
                        const int at = atomicAdd(tb.counters + out_counter, 1);
                        if (at < tb.strip_capacity) {
                            out[at] = cur;
                        } else {
                            atomicOr(tb.state + cur.job, TAIL_OVER);
                        }
                    } else {
                        walk_add(WC_WARP_UNFIT, 1);
                        atomicOr(tb.state + cur.job, TAIL_OVER);
                    }
                }
                __syncwarp();
            }
        }

        // One launch of a kernel of persistent warps: as many blocks as are resident. The resident warps of a multiprocessor are kept in *resident.
        template <class Kernel, class... Args>
        void launch_persistent(Kernel kernel, int block, int sms, int* resident, cudaStream_t stream, Args... args) {
            int per_sm = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, 0);
            *resident = per_sm * (block / 32);
            kernel<<<std::max(1, sms * per_sm), block, 0, stream>>>(args...);
        }

        // The jobs of the window that were deferred (for want of room in the pool of strips) go to the retry list, the next round's input.
        __global__ void tail_collect_kernel(const __grid_constant__ TailBatch tb, int* defer_item, int deferred_counter) {
            for_each_item(tb.counters[TC_JOBS], [&](int j) {
                if ((tb.state[j] & TAIL_DEFERRED) != 0) {
                    defer_item[atomicAdd(tb.counters + deferred_counter, 1)] = tb.jobs[j].item;
                }
            });
        }

        // The end of a job: min(share, open), the pair's term times it (the share the map gave, the open area, the pair's term, the line it adds to).
        __device__ inline void tail_end(const Batch& b, int line, float tail_share, float area, float3 weighted) {
            const float share = fminf(tail_share, area);
            walk_add(share > 0.0f ? (share == tail_share ? WC_END_SAME : WC_END_BETWEEN) : WC_END_ZERO, 1);
            if (share > 0.0f) {
                add_pair_value(b, line, share * weighted);
            }
        }

        // The area a strip adds to its window's job: to the pending job where it has one.
        __device__ inline void tail_add_area(const TailBatch& tb, int slot, float v) {
            const int p = tb.pend[slot];
            atomicAdd(p >= 0 ? &tb.pool.pending[p].area : tb.area + slot, v);
        }

#ifdef BCU_DUMP_SHARES
        __device__ unsigned long long g_dump_key[1 << 24];  // research: the share of every job with cones, by a hash of its point and pair (tools/compare_shares.py)
        __device__ float g_dump_share[1 << 24];
        __device__ int g_dump_n;
        __device__ inline void dump_share(unsigned long long key, float share) {
            const int at = atomicAdd(&g_dump_n, 1);
            if (at < (1 << 24)) {
                g_dump_key[at] = key;
                g_dump_share[at] = share;
            }
        }
        __device__ inline unsigned long long share_key(float3 xw, int pair) {
            unsigned long long h = 1469598103934665603ull;
            const unsigned bits[4] = {__float_as_uint(xw.x), __float_as_uint(xw.y), __float_as_uint(xw.z), static_cast<unsigned>(pair)};
            for (int q = 0; q < 4; ++q) {
                h = (h ^ bits[q]) * 1099511628211ull;
                h ^= h >> 29;
            }
            return h;
        }
#endif

        // The strips the queue handed over (a list of `in_counter`) go to the pool, each as a job of its own with the cones that are its lines: a warp a strip counts its lines
        // and cones, takes room in the pool and writes the cones in the strip's coordinates (a side that holds on the strip is dropped to a plane that holds; a line of kind 0, 1 or
        // 2 is the plane (1, -a, -b), (-1, a, b) or (0, a, b), so the lines come out as they went in). A strip with no line adds its area at once, a dark one nothing, one the pool
        // has no room for leaves its job not read, and a deferred job's strips are not kept.
        __global__ void __launch_bounds__(128) tail_stash_kernel(const __grid_constant__ TailBatch tb, const StripItem* in, int in_counter) {
            const int lane = static_cast<int>(threadIdx.x & 31);
            const TailPool& pool = tb.pool;
            for_each_warp(min(tb.counters[in_counter], tb.strip_capacity), [&](int n) {
                const StripItem st = in[n];
                if ((tb.state[st.job] & TAIL_DEFERRED) != 0) {
                    return;
                }
                const TailJob& job = tb.jobs[st.job];
                const SkyCone* cones = tb.cones + job.cone_first;
                const float cx = 0.5f * (st.left + st.right), cy = 0.5f * (st.bottom + st.top), hx = 0.5f * (st.right - st.left), hy = 0.5f * (st.top - st.bottom);
                int mine_lines = 0, mine_cones = 0;
                bool dark = false;
                for (int base = 0; base < job.cone_count; base += 32) {
                    const int c = base + lane;
                    ConeAgainst a{true, {true, true, true, true}, 0};
                    if (c < job.cone_count) {
                        a = strip_cone_against(cones[c], cx, cy, hx, hy);
                    }
                    dark = dark || __any_sync(WARP_FULL, c < job.cone_count && !a.off && a.kept == 0);
                    mine_lines += a.off ? 0 : a.kept;
                    mine_cones += !a.off && a.kept > 0 ? 1 : 0;
                }
                if (dark) {
                    return;
                }
                int lines = mine_lines, kept = mine_cones;
                for (int s = 16; s > 0; s >>= 1) {
                    lines += __shfl_xor_sync(WARP_FULL, lines, s);
                    kept += __shfl_xor_sync(WARP_FULL, kept, s);
                }
                if (lines == 0) {
                    if (lane == 0) {
                        tail_add_area(tb, st.job, 4.0f * hx * hy);
                    }
                    return;
                }
                int at[2] = {};
                if (lane == 0) {
                    at[0] = atomicAdd(pool.counters + POOL_STRIPS, 1);
                    at[1] = atomicAdd(pool.counters + POOL_CONES, kept);
                }
                const int slot = __shfl_sync(WARP_FULL, at[0], 0), first = __shfl_sync(WARP_FULL, at[1], 0);
                if (slot >= pool.strip_capacity || first + kept > pool.cone_capacity) {
                    if (lane == 0) {
                        walk_add(WC_POOL_FAIL, 1);
                        walk_add(WC_POOL_FAIL_STRIPS, slot >= pool.strip_capacity ? 1 : 0);
                        if (slot < pool.strip_capacity) {
                            pool.lines[slot] = -1;
                            pool.parent[slot] = -1;
                        }
                        atomicOr(tb.state + st.job, TAIL_OVER);
                    }
                    return;
                }
                if (lane == 0) {
                    walk_add(WC_POOL_STRIPS, 1);
                    pool.jobs[slot].cone_first = first;
                    pool.jobs[slot].cone_count = kept;
                    pool.strips[slot] = StripItem{slot, -hx, hx, -hy, hy};
                    pool.lines[slot] = lines;
                    pool.parent[slot] = st.job;
                    pool.area[slot] = 0.0f;
                    pool.state[slot] = 0;
                    atomicOr(tb.state + st.job, TAIL_PENDING);
                }
                int put = 0;
                for (int base = 0; base < job.cone_count; base += 32) {
                    const int c = base + lane;
                    ConeAgainst a{true, {true, true, true, true}, 0};
                    if (c < job.cone_count) {
                        a = strip_cone_against(cones[c], cx, cy, hx, hy);
                    }
                    const bool keep = !a.off && a.kept > 0;
                    const unsigned m = __ballot_sync(WARP_FULL, keep);
                    if (keep) {
                        SkyCone out;
                        for (int side = 0; side < 4; ++side) {
                            if (a.hold[side]) {
                                out.p[side] = make_float3(0.0f, 0.0f, 1.0f);
                                continue;
                            }
                            signed char kind;
                            float la, lb;
                            strip_line(cones[c].p[side], cx, cy, &kind, &la, &lb);
                            out.p[side] = kind == 0 ? make_float3(1.0f, -la, -lb) : (kind == 1 ? make_float3(-1.0f, la, lb) : make_float3(0.0f, la, lb));
                        }
                        pool.cones[first + put + __popc(m & ((1u << lane) - 1u))] = out;
                    }
                    put += __popc(m);
                }
            });
        }

        // The window's jobs that have strips in the pool become pending jobs (what their end needs, the open area so far).
        __global__ void tail_assign_kernel(const __grid_constant__ Batch b, const __grid_constant__ TailBatch tb) {
            for_each_item(tb.counters[TC_JOBS], [&](int j) {
                if ((tb.state[j] & TAIL_PENDING) == 0 || tb.pend[j] >= 0) {
                    return;
                }
                const TailJob& job = tb.jobs[j];
                const int p = atomicAdd(tb.pool.counters + POOL_PENDING, 1);
                PendingJob& r = tb.pool.pending[p];
                r.weighted = b.walk_queue[job.item].weighted;
                r.share = job.tail.share;
                r.area = tb.area[j];
                r.line = b.ev.line[b.first + job.pair / b.pairs];
                r.state = tb.state[j] & ~TAIL_PENDING;
#ifdef BCU_DUMP_SHARES
                r.key = share_key(job.tail.xw, job.pair % b.pairs);
#endif
                tb.pend[j] = p;
            });
        }

        // The strips put in the pool since the last time have their pending job as parent.
        __global__ void tail_fix_kernel(const __grid_constant__ TailBatch tb) {
            const int from = tb.pool.counters[POOL_FIXED], to = min(tb.pool.counters[POOL_STRIPS], tb.pool.strip_capacity);
            for_each_item(to - from, [&](int k) {
                const int s = from + k;
                if (tb.pool.lines[s] >= 0) {
                    tb.pool.parent[s] = tb.pend[tb.pool.parent[s]];
                }
            });
        }

        __global__ void tail_fixed_kernel(const __grid_constant__ TailBatch tb) {
            tb.pool.counters[POOL_FIXED] = min(tb.pool.counters[POOL_STRIPS], tb.pool.strip_capacity);
        }

        // The strips of the pool by their class (the number of lines), counted; then each put in the list of the room it goes to (the strips with more than 128 lines
        // to the second, the others to the first), the heaviest class first, and the lists' lengths set.
        __global__ void pool_count_kernel(const __grid_constant__ TailPool pool, int count) {
            for_each_item(count, [&](int s) {
                if (pool.lines[s] >= 0) {
                    atomicAdd(pool.counters + TC_CLASS + strip_class(pool.lines[s]), 1);
                }
            });
        }

        __global__ void pool_place_kernel(const __grid_constant__ TailBatch tb, int count) {
            int base[STRIP_CLASSES];
            int sum[2] = {};
            for (int c = STRIP_CLASSES - 1; c >= 0; --c) {
                const int list = c >= 6 ? 1 : 0;
                base[c] = sum[list];
                sum[list] += tb.pool.counters[TC_CLASS + c];
            }
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                tb.pool.counters[TC_HAND0] = sum[0];
                tb.pool.counters[TC_HAND1] = sum[1];
            }
            for_each_item(count, [&](int s) {
                if (tb.pool.lines[s] >= 0) {
                    const int c = strip_class(tb.pool.lines[s]);
                    tb.split[c >= 6 ? 1 : 0][base[c] + atomicAdd(tb.pool.counters + TC_CURSOR + c, 1)] = tb.pool.strips[s];
                }
            });
        }

        // The areas the pool's strips found go to their pending jobs.
        __global__ void pool_end_kernel(const __grid_constant__ TailPool pool, int count) {
            for_each_item(count, [&](int s) {
                if (pool.lines[s] >= 0) {
                    const int p = pool.parent[s];
                    atomicAdd(&pool.pending[p].area, pool.area[s]);
                    if ((pool.state[s] & TAIL_OVER) != 0) {
                        atomicOr(&pool.pending[p].state, TAIL_OVER);
                    }
                }
            });
        }

        // The end of the pending jobs.
        __global__ void pending_finish_kernel(const __grid_constant__ Batch b, const __grid_constant__ TailPool pool, int count) {
            for_each_item(count, [&](int p) {
                const PendingJob r = pool.pending[p];
                if ((r.state & TAIL_OVER) != 0) {
                    walk_add(WC_END_OVER, 1);
                    atomicAdd(b.stats + STAT_OVERFLOW, 1);
                    atomicAdd(&b.ev.counts[r.line].z, 1);
                    return;
                }
#ifdef BCU_DUMP_SHARES
                dump_share(r.key, fminf(r.share, r.area));
#endif
                tail_end(b, r.line, r.share, r.area, r.weighted);
            });
        }

        // The pairs no window had room for: not read.
        __global__ void tail_over_kernel(const __grid_constant__ Batch b, const int* item, const int* live, int count) {
            const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (j < count && j < *live) {
                atomicAdd(b.stats + STAT_OVERFLOW, 1);
                atomicAdd(&b.ev.counts[b.ev.line[b.first + b.walk_queue[item[j]].pair / b.pairs]].z, 1);
            }
        }

        // The end of the window's jobs: those with strips in the pool end when it is emptied.
        __global__ void tail_finish_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b, const __grid_constant__ TailBatch tb) {
            for_each_item(tb.counters[TC_JOBS], [&](int j) {
                if ((tb.state[j] & TAIL_DEFERRED) != 0 || tb.pend[j] >= 0) {
                    return;
                }
                const TailJob& job = tb.jobs[j];
                const int line = b.ev.line[b.first + job.pair / b.pairs];
                if ((tb.state[j] & TAIL_OVER) != 0) {
                    walk_add(WC_END_OVER, 1);
                    atomicAdd(b.stats + STAT_OVERFLOW, 1);
                    atomicAdd(&b.ev.counts[line].z, 1);
                    return;
                }
#ifdef BCU_DUMP_SHARES
                dump_share(share_key(job.tail.xw, job.pair % b.pairs), fminf(job.tail.share, tb.area[j]));
#endif
                tail_end(b, line, job.tail.share, tb.area[j], b.walk_queue[job.item].weighted);
            });
        }

        // The lines traced: what each adds to its event is its contribution times the share that got through.
        __global__ void apply_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            for_each_item(b.stats[STAT_LINES], [&](int n) {
                if (b.pair_of[n] >= 0) {
                    return;
                }
                const float share = b.segments.result[n];
                const float4 c = b.contribution[n];
                if (b.pair_of[n] == -1) {
                    add_pair_value(b, b.line_of[n], make3(share * c.x, share * c.y, share * c.z));
                } else {
                    add_value(b.ev, b.line_of[n], make3(share * c.x, share * c.y, share * c.z));
                }
            });
        }

        // The lines of the pencil pairs: the share that got through goes through the ramp (where it is 0 or 1): a walk to make, or the value.
        __global__ void finish_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ Batch b) {
            for_each_item(b.stats[STAT_LINES], [&](int n) {
                if (b.pair_of[n] < 0) {
                    return;
                }
                const int t = b.pair_of[n];
                const int i = t / b.pairs, pair = t % b.pairs;
                const DirectEvent e = load_event(scene, b, i);
                int k;
                const int cell = pair_cell(scene, pair, &k);
                RampRequest request;
                float3 value;
                const float4 c = b.contribution[n];
                if (pair_pencil_finish(scene, e, cell, k, make3(c.x, c.y, c.z), b.segments.result[n], &request, &value) == PAIR_WALK) {
                    push_walk_at(b, atomicAdd(b.stats + STAT_WALKS, 1), t, request, make3(c.x, c.y, c.z));
                    return;
                }
                add_pair_value(b, b.line_of[n], value);
            });
        }

    }  // namespace

    namespace {

        // The sizes of what the direct stage keeps in the memory it is given once (docs/design.md 3): the pairs' queues of a batch of events and the lists of the clip and
        // area kernels, then the ramp's second part (the window of jobs, its cones, rows and strips, the queue of the strip kernel). The batch is the events whose
        // pairs are queued at once: the budget decides, and no more than the lines of a wave.
        struct DirectLayout {
            int slots, batch;
            std::size_t per_event, per_pair, retry_bytes, retry_blocks, tier1_bytes, tier1_blocks, arena_bytes, arena_jobs, clip_jobs, cap, memory_bytes, tail_scale, tail_total_bytes, total;
        };

        // The sizes of the pools of the ramp's second part for a scale (per thousand): the window's jobs, cones, rows and strips (the strips as the rows made them, by class,
        // and the lists handed on), the queue of the strip kernel, and the pool of the strips kept for the wave's end (its strips and cones, its pending jobs).
        constexpr std::size_t TAIL_WINDOWS = 4096;  // the windows a round's plan holds

        struct TailSizes {
            std::size_t jobs, cones, rows, strips, pool_strips, pool_cones;
        };

        TailSizes tail_sizes(std::size_t per_thousand) {
            TailSizes t;
            t.jobs = std::max<std::size_t>(64, 65536 * per_thousand / 1000);
            t.cones = std::max<std::size_t>(1024, (1u << 20) * per_thousand / 1000);
            t.rows = std::max<std::size_t>(1024, (1u << 21) * per_thousand / 1000);
            t.strips = std::max<std::size_t>(1024, (1u << 20) * per_thousand / 1000);
            t.pool_strips = std::max<std::size_t>(256, 262144 * per_thousand / 1000);
            t.pool_cones = std::max<std::size_t>(1024, (1u << 21) * per_thousand / 1000);
            return t;
        }

        std::size_t tail_scan_bytes(std::size_t jobs) {
            std::size_t bytes = 0;
            cub::DeviceScan::InclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), static_cast<int>(jobs));
            return bytes;
        }

        std::size_t tail_pool_bytes(std::size_t per_thousand, std::size_t scan_bytes) {
            const TailSizes t = tail_sizes(per_thousand);
            return t.jobs * (sizeof(TailJob) + 3 * sizeof(int) + sizeof(float)) + t.cones * sizeof(SkyCone) + t.rows * sizeof(RowItem) + t.strips * (6 * sizeof(StripItem) + 1) +
                   t.pool_strips * (sizeof(TailJob) + sizeof(StripItem) + sizeof(PendingJob) + 3 * sizeof(int) + sizeof(float)) + t.pool_cones * sizeof(SkyCone) +
                   (TC_COUNT + POOL_COUNT) * sizeof(int) + TAIL_WINDOWS * sizeof(WindowPlan) + scan_bytes + 40 * 256 +
                   QUEUE_SLOTS * (sizeof(QueueItem) + QUEUE_LIST * sizeof(unsigned short) + sizeof(int)) + 64;
        }

        DirectLayout direct_layout(const SceneView& scene, int max_events, std::size_t budget) {
            DirectLayout l{};
            // Per event: a pair a line at most, and a connection of a lattice's point a line.
            l.slots = scene.light_pairs * scene.direct_queries + scene.connector_count * scene.g_direct * scene.g_direct;  // (a pair asks at most dq lines, a connector source gd x gd)
            if (l.slots <= 0) {
                return l;
            }
            // The worst case of a batch is every pair of every event in one queue, so no queue can overflow: three queues of ints, the lines (a pair at most one) and the laws.
            const std::size_t line_bytes = 2 * sizeof(float4) + 2 * sizeof(int) + sizeof(std::uint64_t) + sizeof(float) + sizeof(float4) + sizeof(int);
            // (the queues of ints, the walk's record, a byte for the chunks' counts of the walk queue, and the term queue's entry)
            l.per_pair = line_bytes + 9 * sizeof(int) + sizeof(WalkItem) + 2 + sizeof(float4);  // (the retry's queue: an int and a byte a pair)
            // The arena (the lists and fans of the clip and unapart kernels): the clip's threads have PairLists each and PairFans a warp, the unapart's threads PairFans each.
            // (only a scene with a finite bin has clipped or unapart pairs: SceneView::finite_bins_possible; any other has no arena)
            l.arena_bytes = scene.finite_bins_possible != 0 ? std::min<std::size_t>(budget / 4, 256u << 20) & ~static_cast<std::size_t>(255) : 0;
            // The retry's slices of the arena (a block of one thread each): the pieces at most the lattice's cells and one more, their corners, the fans: see retry_pair.
            const std::size_t polys = static_cast<std::size_t>(scene.largest_lattice) + 1, verts = LIT_POLY_MAX * polys;
            l.retry_bytes = retry_slice_bytes(static_cast<int>(polys), static_cast<int>(verts), static_cast<int>(verts));
            l.retry_blocks = l.arena_bytes / l.retry_bytes;  // (a block of one thread each slice of the arena)
            // The first tier: slices of what the pairs reach, a thread each, in blocks of 64 (none where the lattice's lists are no larger).
            l.tier1_bytes = retry_slice_bytes(RETRY_SMALL_POLYS, RETRY_SMALL_VERTS, RETRY_SMALL_VERTS);
            l.tier1_blocks = polys <= static_cast<std::size_t>(RETRY_SMALL_POLYS) && verts <= static_cast<std::size_t>(RETRY_SMALL_VERTS) ? 0 : l.arena_bytes / l.tier1_bytes / 64;
            if (l.retry_blocks == 0 && l.arena_bytes > 0) {
                throw std::runtime_error("the direct stage's arena holds no slice of the lattice's lists for the pairs whose own lists are full (raise --budget-mb)");
            }
            l.arena_jobs = std::max<std::size_t>(1, l.arena_bytes / sizeof(PairFans));
            l.clip_jobs = std::max<std::size_t>(TILE_BLOCK, (l.arena_bytes - std::min(l.arena_bytes, sizeof(PairFans))) / (sizeof(PairLists) + sizeof(PairFans) / 32 + sizeof(SmallFans)) / TILE_BLOCK * TILE_BLOCK);
            // (the sky's draws: two float4 an event and a bit a draw)
            const std::size_t sky_per_event = scene.sky_broad != 0 ? 2 * sizeof(float4) + 2 * sizeof(int) + (static_cast<std::size_t>(scene.sky_draws) + 7) / 8 : 0;
            l.per_event = sizeof(RoughPrepared) + sizeof(LambertRecord) + 1 + sky_per_event + l.per_pair * static_cast<std::size_t>(l.slots);
            l.batch = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(std::max(max_events, 1)), std::max<std::size_t>(1, budget / l.per_event)));
            if (static_cast<long long>(l.batch) * l.slots >= (1LL << 31)) {
                l.batch = static_cast<int>((1LL << 31) / l.slots) - 1;
            }
            l.cap = static_cast<std::size_t>(l.batch) * static_cast<std::size_t>(l.slots);
            l.memory_bytes = static_cast<std::size_t>(l.batch) * (sizeof(RoughPrepared) + sizeof(LambertRecord) + 1) + l.cap * l.per_pair + (3 + MASK_CLASSES) * sizeof(int) * (static_cast<std::size_t>(l.batch) / 32 + 2) * static_cast<std::size_t>(std::max(1, scene.light_pairs)) + (4 * static_cast<std::size_t>(l.batch) + 140) * sizeof(int) + l.arena_bytes + STAT_COUNT * sizeof(int) + 16 * 24 + static_cast<std::size_t>(l.batch) * sky_per_event + (scene.sky_broad != 0 ? 128 + SKY_CHUNK * sizeof(float4) + 2 * sizeof(unsigned long long) : 0);
            // The tail pools are reserved only where a pair of the scene can have a ramp that is a walk (SceneView::ramp_tails_possible).
            l.tail_scale = scene.ramp_tails_possible != 0 ? 1024 : 0;  // per thousand of the sizes of the tail pools
            const std::size_t scan_bytes = tail_scan_bytes(l.cap);
            while (l.tail_scale > 16 && tail_pool_bytes(l.tail_scale, scan_bytes) > budget / 2) {
                l.tail_scale /= 2;
            }
            l.tail_total_bytes = l.tail_scale > 0 ? tail_pool_bytes(l.tail_scale, scan_bytes) : 0;
            l.total = ((l.memory_bytes + 255) & ~static_cast<std::size_t>(255)) + l.tail_total_bytes;
            return l;
        }

    }  // namespace

    std::size_t direct_scratch_bytes(const SceneView& scene, int max_events, std::size_t budget) {
        return direct_layout(scene, max_events, budget).total;
    }

    // Calls `show(name, kernel)` for each kernel of the direct stage that is launched in a frame.
    template <class Show>
    static void each_direct_kernel(Show&& show) {
        show("pairs_warp_kernel", reinterpret_cast<const void*>(pairs_warp_kernel<false>));
        show("pencil_term_kernel", reinterpret_cast<const void*>(pencil_term_kernel));
        show("whole_small_kernel", reinterpret_cast<const void*>(whole_small_kernel));
        show("plain_small_kernel", reinterpret_cast<const void*>(plain_small_kernel));
        show("whole_tile_kernel", reinterpret_cast<const void*>(whole_tile_kernel));
        show("plain_tile_kernel", reinterpret_cast<const void*>(plain_tile_kernel));
        show("clip_small_kernel", reinterpret_cast<const void*>(clip_small_kernel));
        show("clip_tile_kernel", reinterpret_cast<const void*>(clip_tile_kernel));
        show("unapart_small_kernel", reinterpret_cast<const void*>(unapart_small_kernel));
        show("unapart_tile_kernel", reinterpret_cast<const void*>(unapart_tile_kernel));
        show("patch_warp_kernel", reinterpret_cast<const void*>(patch_warp_kernel<false>));
        show("look_warp_kernel", reinterpret_cast<const void*>(look_warp_kernel<false, false>));
        show("lambert_term_kernel", reinterpret_cast<const void*>(lambert_term_kernel));
        show("beam_term_kernel", reinterpret_cast<const void*>(beam_term_kernel));
        show("patch_parallel_kernel", reinterpret_cast<const void*>(patch_parallel_kernel<false>));
        show("look_parallel_kernel", reinterpret_cast<const void*>(look_warp_kernel<false, true>));
        show("walk_finish_kernel", reinterpret_cast<const void*>(walk_finish_kernel));
        show("finish_kernel", reinterpret_cast<const void*>(finish_kernel));
        show("retry_small_kernel", reinterpret_cast<const void*>(retry_small_kernel));
        show("retry_kernel", reinterpret_cast<const void*>(retry_kernel));
    }

    void print_direct_frames(std::FILE* out) {
        std::fprintf(out, "kernel frames:");
        each_direct_kernel([&](const char* name, const void* kernel) {
            cudaFuncAttributes a{};
            cudaFuncGetAttributes(&a, kernel);
            std::fprintf(out, " %s: %d registers, %zu bytes of local memory a thread;", name, a.numRegs, static_cast<std::size_t>(a.localSizeBytes));
        });
        std::fprintf(out, "\n");
    }

    std::size_t direct_largest_frame() {
        std::size_t largest = 0;
        each_direct_kernel([&](const char*, const void* kernel) {
            cudaFuncAttributes a{};
            cudaFuncGetAttributes(&a, kernel);
            largest = std::max(largest, static_cast<std::size_t>(a.localSizeBytes));
        });
        return largest;
    }

    std::size_t direct_scan_bytes(int lines) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), lines + 1);
        return bytes;
    }

    int launch_direct(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, const DirectEvents& queue,
                      std::size_t budget, bool count_work, const TraceFn& trace, const SkyFn& sky, Profile* profile, char* scratch, std::size_t scratch_bytes, cudaStream_t stream) {
        cudaMemsetAsync(queue.queued, 0, sizeof(int), stream);
        const auto t0 = profile ? profile->begin(stream) : Profile::Mark{};
        select_flag_kernel<<<(lines.count + 128) / 128, 128, 0, stream>>>(scene, lines, events, picture, queue);
        {
            std::size_t bytes = queue.scan_bytes;
            cub::DeviceScan::ExclusiveSum(queue.scan_storage, bytes, queue.rank, queue.rank, lines.count + 1, stream);
        }
        select_total_kernel<<<1, 1, 0, stream>>>(lines, queue);
        select_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(scene, lines, events, picture, queues, kept, queue);
        if (profile) {
            profile->end(t0, stream, "direct: select", lines.count);
        }
        const DirectLayout layout = direct_layout(scene, lines.count, budget);
        const int slots = layout.slots;
        if (slots <= 0) {
            return 0;
        }
        static std::size_t printed = 0;  // (a line of the profile for each layout, not for each reading)
        if (profile && printed != layout.total + static_cast<std::size_t>(layout.batch)) {
            printed = layout.total + static_cast<std::size_t>(layout.batch);
            const auto mb = [](std::size_t bytes) { return static_cast<float>(bytes) / 1048576.0f; };
            std::printf("direct layout: %d queue places an event, %zu bytes an event, a batch of %d events (the frame's lines %d); the batch's memory %.1f MB (the clip and area arena %.1f MB of it), "
                        "the ramp's tail pools %.1f MB (%zu per thousand of their size), in all %.1f MB; the batch's events if the arena and the pools were given to the batch: %zu\n",
                        slots, layout.per_event, layout.batch, lines.count, mb(layout.memory_bytes), mb(layout.arena_bytes), mb(layout.tail_total_bytes), layout.tail_scale, mb(layout.total),
                        std::min<std::size_t>(static_cast<std::size_t>(lines.count), (budget + layout.arena_bytes + layout.tail_total_bytes) / layout.per_event));
        }
        if (scratch_bytes < layout.total) {
            throw std::runtime_error("the direct stage was given less memory than it needs");
        }
        const std::size_t arena_jobs = layout.arena_jobs, clip_jobs = layout.clip_jobs;
        const bool arena_possible = layout.arena_bytes > 0;
        const int batch = layout.batch;
        // The persistent kernels fill the card: the blocks of a kernel that are resident at once.
        int sms = 1;
        {
            int device = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        }
        const auto resident = [&](auto kernel, int block) {
            int per_sm = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, 0);
            return std::max(1, sms * per_sm);
        };
        Batch b{};
        b.ev = queue;
        b.pairs = std::max(1, scene.light_pairs);
        b.kept_direct = kept.direct;  // (the lines of the first repetition record, those of a later one find `mapped`'s w zero)
        b.pixel = lines.pixel;
        const std::size_t cap = layout.cap;
        char* const memory = scratch;
        std::size_t at = 0;
        const auto carve = [&](std::size_t bytes) {
            at = (at + 15) & ~static_cast<std::size_t>(15);
            void* p = memory + at;
            at += bytes;
            return p;
        };
        b.laws = static_cast<RoughPrepared*>(carve(static_cast<std::size_t>(batch) * sizeof(RoughPrepared)));
        b.records = static_cast<LambertRecord*>(carve(static_cast<std::size_t>(batch) * sizeof(LambertRecord)));
        b.small = static_cast<char*>(carve(static_cast<std::size_t>(batch)));
        b.queue_cap = static_cast<int>(cap);
        b.whole_queue = static_cast<int*>(carve(cap * sizeof(int)));
        b.clip_queue = static_cast<int*>(carve(cap * sizeof(int)));
        b.area_queue = static_cast<int*>(carve(cap * sizeof(int)));
        b.walk_queue = static_cast<WalkItem*>(carve(cap * sizeof(WalkItem)));
        b.pair_of = static_cast<int*>(carve(cap * sizeof(int)));
        b.walk_list = static_cast<int*>(carve(cap * sizeof(int)));
        b.walk_chunks = static_cast<int*>(carve(static_cast<std::size_t>(WALK_CLASSES) * (cap / WALK_CHUNK + 2) * sizeof(int)));
        b.walk_redo = static_cast<int*>(carve(cap * sizeof(int)));
        const std::size_t group_beams = (static_cast<std::size_t>(batch) / 32 + 2) * static_cast<std::size_t>(b.pairs);
        b.read_mask = static_cast<unsigned*>(carve(group_beams * sizeof(unsigned)));
        b.term_at = static_cast<int*>(carve(group_beams * sizeof(int)));
        b.open_mask = static_cast<unsigned*>(carve(group_beams * sizeof(unsigned)));
        b.masks = static_cast<unsigned*>(carve(MASK_CLASSES * group_beams * sizeof(unsigned)));
        b.mask_stride = static_cast<int>(group_beams);
        b.term_queue = static_cast<float4*>(carve(cap * sizeof(float4)));
        b.slot_class = static_cast<int*>(carve((static_cast<std::size_t>(batch) + 1) * sizeof(int)));
        b.slot_rank = static_cast<int*>(carve(2 * (static_cast<std::size_t>(batch) + 1) * sizeof(int)));
        b.slot_event = static_cast<int*>(carve((static_cast<std::size_t>(batch) + 64) * sizeof(int)));
        b.tail_item = static_cast<int*>(carve(cap * sizeof(int)));
        b.retry_item = static_cast<int*>(carve(cap * sizeof(int)));
        b.walk_again = b.retry_item;
        b.overflow_pair = static_cast<int*>(carve(cap * sizeof(int)));
        b.overflow_kind = static_cast<char*>(carve(cap));
        b.retry_polys = scene.largest_lattice + 1;
        b.retry_verts = LIT_POLY_MAX * b.retry_polys;
        b.retry_fans = b.retry_verts;
        b.retry_bytes = layout.retry_bytes;
        b.tier1_bytes = layout.tier1_bytes;
        b.arena = static_cast<char*>(carve(layout.arena_bytes));
        b.fans_at = (clip_jobs * sizeof(PairLists) + 255) & ~static_cast<std::size_t>(255);
        b.smalls_at = (b.fans_at + (clip_jobs / 32 + 1) * sizeof(PairFans) + 255) & ~static_cast<std::size_t>(255);
        b.segments.start = static_cast<float4*>(carve(cap * sizeof(float4)));
        b.segments.target = static_cast<float4*>(carve(cap * sizeof(float4)));
        b.contribution = static_cast<float4*>(carve(cap * sizeof(float4)));
        b.line_of = static_cast<int*>(carve(cap * sizeof(int)));
        b.segments.result = static_cast<float*>(carve(cap * sizeof(float)));
        b.segments.capacity = static_cast<int>(cap);
        b.stats = static_cast<int*>(carve(STAT_COUNT * sizeof(int)));
        unsigned long long* sky_traced = nullptr;
        if (scene.sky_broad != 0) {
            b.sky_events = static_cast<float4*>(carve(2 * static_cast<std::size_t>(batch) * sizeof(float4)));
            b.sky_bits = static_cast<unsigned*>(carve(sizeof(unsigned) * ((static_cast<std::size_t>(batch) * scene.sky_draws + 31) / 32 + 2)));
            b.sky_list = static_cast<int*>(carve(2 * static_cast<std::size_t>(batch) * sizeof(int)));
            b.sky_count = static_cast<int*>(carve(2 * sizeof(int)));
            b.sky_list_size = batch;
            b.sky_directions = static_cast<float4*>(carve(SKY_CHUNK * sizeof(float4)));
            sky_traced = static_cast<unsigned long long*>(carve(3 * sizeof(unsigned long long)));
            cudaMemsetAsync(sky_traced, 0, 3 * sizeof(unsigned long long), stream);
        }
        b.tally = profile ? b.stats + STAT_FILTER : nullptr;
        cudaMemsetAsync(b.stats, 0, STAT_COUNT * sizeof(int), stream);
        // The room of the ramp's second part, out of the frame's budget (a half of it at most): the window of jobs, the cones of the window, its rows, its strips
        // (as the rows made them, and by class), after the batch's memory.
        const std::size_t tail_scale = layout.tail_scale;
        const bool tails_possible = tail_scale > 0;  // (the scene can have the ramp's second part: SceneView::ramp_tails_possible)
        TailBatch tb{};
        const TailSizes sizes = tail_sizes(tail_scale);
        tb.job_capacity = static_cast<int>(sizes.jobs);
        tb.cone_capacity = static_cast<int>(sizes.cones);
        tb.row_capacity = static_cast<int>(sizes.rows);

        tb.strip_capacity = static_cast<int>(sizes.strips);
        tb.plan_capacity = static_cast<int>(TAIL_WINDOWS);
        char* const tail_memory = scratch + ((layout.memory_bytes + 255) & ~static_cast<std::size_t>(255));
        std::size_t scan_bytes = tail_scan_bytes(cap);
        void* scan_storage = nullptr;
        int* plan_windows = nullptr;
        if (tails_possible) {
            std::size_t t_at = 0;
            const auto t_carve = [&](std::size_t bytes) {
                t_at = (t_at + 255) & ~static_cast<std::size_t>(255);
                void* p = tail_memory + t_at;
                t_at += bytes;
                return p;
            };
            tb.jobs = static_cast<TailJob*>(t_carve(sizes.jobs * sizeof(TailJob)));
            tb.cones = static_cast<SkyCone*>(t_carve(sizes.cones * sizeof(SkyCone)));
            tb.rows = static_cast<RowItem*>(t_carve(sizes.rows * sizeof(RowItem)));
            StripItem* const strip_lists = static_cast<StripItem*>(t_carve(6 * sizes.strips * sizeof(StripItem)));  // (one block: the count's stream lies over it)
            tb.staged = strip_lists;
            tb.sorted = strip_lists + sizes.strips;
            tb.split[0] = strip_lists + 2 * sizes.strips;
            tb.split[1] = strip_lists + 3 * sizes.strips;
            tb.unfit[0] = strip_lists + 4 * sizes.strips;
            tb.unfit[1] = strip_lists + 5 * sizes.strips;
            tb.stream = reinterpret_cast<ConeEntry*>(strip_lists);
            tb.stream_capacity = static_cast<int>(std::min<std::size_t>(cap, 6 * sizes.strips * sizeof(StripItem) / sizeof(ConeEntry)));
            tb.frames = reinterpret_cast<ConeFrame*>(tb.unfit[1]);
            if (sizes.jobs * sizeof(ConeFrame) > sizes.strips * sizeof(StripItem)) {
                throw std::runtime_error("the strip list is too small for the frames of the window's jobs");
            }
            tb.queue = static_cast<QueueItem*>(t_carve(static_cast<std::size_t>(QUEUE_SLOTS) * sizeof(QueueItem)));
            tb.queue_list = static_cast<unsigned short*>(t_carve(static_cast<std::size_t>(QUEUE_SLOTS) * QUEUE_LIST * sizeof(unsigned short)));
            tb.queue_stamp = static_cast<int*>(t_carve(static_cast<std::size_t>(QUEUE_SLOTS) * sizeof(int)));
            tb.klass = static_cast<unsigned char*>(t_carve(sizes.strips));
            tb.state = static_cast<int*>(t_carve(sizes.jobs * sizeof(int)));
            tb.area = static_cast<float*>(t_carve(sizes.jobs * sizeof(float)));
            tb.pend = static_cast<int*>(t_carve(sizes.jobs * sizeof(int)));
            tb.counters = static_cast<int*>(t_carve(TC_COUNT * sizeof(int)));
            tb.plan = static_cast<WindowPlan*>(t_carve(TAIL_WINDOWS * sizeof(WindowPlan)));
            plan_windows = static_cast<int*>(t_carve(sizeof(int)));
            scan_storage = t_carve(scan_bytes);
            TailPool& pool = tb.pool;
            pool.strip_capacity = static_cast<int>(sizes.pool_strips);
            pool.cone_capacity = static_cast<int>(sizes.pool_cones);
            pool.pending = static_cast<PendingJob*>(t_carve(sizes.pool_strips * sizeof(PendingJob)));
            pool.jobs = static_cast<TailJob*>(t_carve(sizes.pool_strips * sizeof(TailJob)));
            pool.strips = static_cast<StripItem*>(t_carve(sizes.pool_strips * sizeof(StripItem)));
            pool.parent = static_cast<int*>(t_carve(sizes.pool_strips * sizeof(int)));
            pool.lines = static_cast<int*>(t_carve(sizes.pool_strips * sizeof(int)));
            pool.state = static_cast<int*>(t_carve(sizes.pool_strips * sizeof(int)));
            pool.area = static_cast<float*>(t_carve(sizes.pool_strips * sizeof(float)));
            pool.cones = static_cast<SkyCone*>(t_carve(sizes.pool_cones * sizeof(SkyCone)));
            pool.counters = static_cast<int*>(t_carve(POOL_COUNT * sizeof(int)));
        }
        // The plan's counts of a round take the three queues of ints the pairs' first kernels have done with.
        tb.plan_cones = b.whole_queue;
        tb.plan_rows = b.clip_queue;
        tb.plan_rank = b.area_queue;
        tb.ordered_job = b.walk_list;
        tb.ordered_triangle = b.walk_redo;
        if (tails_possible) {
            cudaMemsetAsync(tb.pool.counters, 0, POOL_COUNT * sizeof(int), stream);
        }
        // (the pool as the room kernels see it: its strips are the jobs, its cones the cones)
        TailBatch pb = tb;
        pb.jobs = tb.pool.jobs;
        pb.cones = tb.pool.cones;
        pb.area = tb.pool.area;
        pb.state = tb.pool.state;
        pb.counters = tb.pool.counters;
        pb.split[0] = tb.staged;  // (the lists the pool's strips are sorted into: the window's own lists hold its handed-over strips then)
        pb.split[1] = tb.sorted;
        int room_warps[3] = {};  // the warps of each room's kernel that are resident on a multiprocessor
        long long tail_strips = 0, tail_launches = 0, tail_deferred = 0, tail_pool_flushes = 0, tail_windows = 0, tail_window_jobs = 0, tail_window_jobs_most = 0, tail_big_windows = 0, pool_strips_most = 0, pool_cones_most = 0, whole_total = 0, clip_total = 0, area_total = 0, class_small[4] = {}, class_general[4] = {}, line_total = 0, pencil_total = 0, tail_total = 0, walk_total = 0;
        const auto timed = [&](const char* name, long long items, auto&& launch) {
            const auto mark = profile ? profile->begin(stream) : Profile::Mark{};
            launch();
            if (profile) {
                profile->end(mark, stream, name, items);
            }
        };
        // The profile reads the stage's counts (it waits for the device for its timers anyway); a frame without it never does.
        const auto read_stats = [&](int* out, int n) {
            if (profile) {
                cudaMemcpyAsync(out, b.stats, n * sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
        };
        const int batches = (lines.count + batch - 1) / batch;
        // How many events the queue holds (the one wait of a frame that has no ramp needing the receiver's own shadows): a batch past them is not launched.
        int stops = 0, known = lines.count;
        {
            cudaMemcpyAsync(&known, queue.queued, sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            ++stops;
        }
            const auto blocks = [](long long n, int block) { return static_cast<unsigned>((n + block - 1) / block); };
            // A launch made for an upper bound has no more blocks than the card holds at once; a thread takes item after item.
            const auto capped = [&](auto kernel, long long n, int block) { return std::min(blocks(n, block), static_cast<unsigned>(resident(kernel, block))); };
        // A cut of strips: the queue kernel on them (the heaviest class first), then what cutting did not help in the larger rooms, a launch each; the strips the largest room does
        // not fit are the input of the next cut. `t` is the window's pools or the pool's.
        const auto cut = [&](const TailBatch& t, int from, const StripItem* strips, int leaves) {
            cudaMemsetAsync(t.queue_stamp, 0, static_cast<std::size_t>(QUEUE_SLOTS) * sizeof(int), stream);
            strip_queue_start_kernel<<<1, 1, 0, stream>>>(t, from, leaves);
            tail_launches += 3;
            launch_persistent(strip_queue_kernel<QUEUE_BLOCK_WARPS>, 32 * QUEUE_BLOCK_WARPS, sms, &room_warps[0], stream, t, strips, from);
            launch_persistent(strip_room_kernel<128, 256, 2>, 64, sms, &room_warps[1], stream, t, static_cast<const StripItem*>(t.split[0]), static_cast<int>(TC_HAND0), t.split[1],
                              static_cast<int>(TC_HAND1), false);
            cudaMemsetAsync(t.counters + TC_NEXT, 0, sizeof(int), stream);
            launch_persistent(strip_room_kernel<512, 1024, 2>, 64, sms, &room_warps[2], stream, t, static_cast<const StripItem*>(t.split[1]), static_cast<int>(TC_HAND1),
                              t.unfit[leaves == TC_UNFIT0 ? 0 : 1], leaves, true);
        };
        // The pool emptied: its strips (as the counters `pc` say) by class into the two rooms' lists, the heaviest first, the rooms, the strips the largest room did not fit cut again
        // by the queue (from the lines the pool holds), then the areas to the pending jobs and their end. The host waits for the strips cut again only.
        const auto flush_pool = [&](const int* pc) {
            const int strips = std::min(pc[POOL_STRIPS], pb.pool.strip_capacity), pending = std::min(pc[POOL_PENDING], pb.pool.strip_capacity);
            pool_strips_most = std::max<long long>(pool_strips_most, strips);
            pool_cones_most = std::max<long long>(pool_cones_most, std::min(pc[POOL_CONES], pb.pool.cone_capacity));
            cudaMemsetAsync(pb.counters, 0, TC_COUNT * sizeof(int), stream);
            if (strips > 0) {
                pool_count_kernel<<<blocks(strips, 128), 128, 0, stream>>>(pb.pool, strips);
                pool_place_kernel<<<blocks(strips, 128), 128, 0, stream>>>(pb, strips);
                tail_launches += 4;
                launch_persistent(strip_room_kernel<128, 256, 2>, 64, sms, &room_warps[1], stream, pb, static_cast<const StripItem*>(pb.split[0]), static_cast<int>(TC_HAND0),
                                  pb.split[1], static_cast<int>(TC_HAND1), false);
                cudaMemsetAsync(pb.counters + TC_NEXT, 0, sizeof(int), stream);
                launch_persistent(strip_room_kernel<512, 1024, 2>, 64, sms, &room_warps[2], stream, pb, static_cast<const StripItem*>(pb.split[1]), static_cast<int>(TC_HAND1),
                                  pb.unfit[0], static_cast<int>(TC_UNFIT0), true);
                for (int again = 0;; ++again) {
                    int made_here[TC_COUNT] = {};
                    cudaMemcpyAsync(made_here, pb.counters, sizeof(made_here), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    ++stops;
                    if (made_here[TC_UNFIT0 + again % 2] <= 0) {
                        break;
                    }
                    cut(pb, TC_UNFIT0 + again % 2, pb.unfit[again % 2], TC_UNFIT0 + (again + 1) % 2);
                }
                pool_end_kernel<<<blocks(strips, 128), 128, 0, stream>>>(pb.pool, strips);
            }
            if (pending > 0) {
                pending_finish_kernel<<<blocks(pending, 128), 128, 0, stream>>>(b, pb.pool, pending);
            }
            cudaMemsetAsync(pb.pool.counters, 0, POOL_COUNT * sizeof(int), stream);
            tail_pool_flushes += 1;
        };
        bool pool_used = false;
        // The kernels are launched for what a batch can hold; what the device counts (the queues' lengths in b.stats) decides what they do.
        for (int index = 0; index < batches; ++index) {
            const int first = index * batch;
            if (first >= known) {
                break;
            }
            b.first = first;
            b.count = std::min(batch, known - first);  // (the events there are: no launch index is past them)
            const long long events_bound = b.count, pairs_bound = scene.light_pairs > 0 ? static_cast<long long>(b.count) * b.pairs : 0, lines_bound = static_cast<long long>(b.count) * layout.slots;
            // What the profile counts as the batch's events: those there are (the launches are made for the batch's capacity, `events_bound`, and the threads past the events return).
            long long events_items = events_bound;
            if (profile) {
                int queued_now = 0;
                cudaMemcpy(&queued_now, b.ev.queued, sizeof(int), cudaMemcpyDeviceToHost);
                events_items = std::max(0, std::min(b.count, queued_now - first));
            }
            cudaMemsetAsync(b.stats + STAT_WHOLE, 0, BATCH_STATS * sizeof(int), stream);
            // (the masks of the batch's classes, and the terms' masks of the general beams: a (group, beam) the classification does not mark has none)
            cudaMemsetAsync(b.masks, 0, MASK_CLASSES * group_beams * sizeof(unsigned), stream);
            cudaMemsetAsync(b.read_mask, 0, group_beams * sizeof(unsigned), stream);
            cudaMemsetAsync(b.term_at, 0, group_beams * sizeof(int), stream);
            timed("direct: law", events_items, [&] { law_kernel<<<blocks(events_bound, 128), 128, 0, stream>>>(scene, b); });
            // The kernels of the pencil pairs take a warp for 32 neighbouring events and a list of beams (each launched for what the batch can hold). Their warps fill the
            // card: where the batch has fewer groups of events than the card has warps, a group's beams are cut among several warps.
            const long long groups_bound = (events_bound + 31) / 32 + 1;
            const auto warp_launch = [&](auto kernel, int beams) {
                kernel<<<std::min(blocks(groups_bound * beams, 4), static_cast<unsigned>(resident(kernel, 128))), 128, 0, stream>>>(scene, b);
            };
            const long long general_pairs = events_items * scene.beam_general_count, parallel_pairs = events_items * scene.beam_parallel_count;
            const int general = scene.beam_general_count, parallel = scene.beam_parallel_count, pencil_general = scene.pencil_general_beams;  // (the pencil kernels read pairs of the general beams that are not finite bins)
            // The finite lamps, the spots and the hemispheres: the general kernels.
            timed("direct: pairs", general_pairs, [&] {
                if (general > 0) {
                    count_work ? warp_launch(pairs_warp_kernel<true>, general) : warp_launch(pairs_warp_kernel<false>, general);
                }
            });
            timed("direct: pencil terms", general_pairs, [&] {
                if (pencil_general > 0) {
                    warp_launch(pencil_term_kernel, general);
                }
            });
            timed("direct: patch states", general_pairs, [&] {
                if (pencil_general > 0) {
                    count_work ? warp_launch(patch_warp_kernel<true>, general) : warp_launch(patch_warp_kernel<false>, general);
                }
            });
            timed("direct: map look-ups", general_pairs, [&] {
                if (pencil_general > 0) {
                    count_work ? warp_launch((look_warp_kernel<true, false>), general) : warp_launch((look_warp_kernel<false, false>), general);
                }
            });
            // The parallel beams (the sky): the events in their slots, the terms (Lambert events, then the others), the patches, the look-ups.
            timed("direct: beam slots", parallel > 0 ? events_items : 0, [&] {
                if (parallel > 0) {
                    cudaMemsetAsync(b.slot_event, 0xff, (static_cast<std::size_t>(b.count) + 64) * sizeof(int), stream);
                    event_class_kernel<<<blocks(b.count + 1, 128), 128, 0, stream>>>(scene, b);
                    std::size_t bytes = queue.scan_bytes;
                    cub::DeviceScan::ExclusiveSum(queue.scan_storage, bytes, b.slot_rank, b.slot_rank, b.count + 1, stream);
                    bytes = queue.scan_bytes;
                    cub::DeviceScan::ExclusiveSum(queue.scan_storage, bytes, b.slot_rank + b.count + 1, b.slot_rank + b.count + 1, b.count + 1, stream);
                    slot_kernel<<<blocks(b.count + 1, 128), 128, 0, stream>>>(b);
                }
            });
            timed("direct: beam terms", parallel_pairs, [&] {
                if (parallel > 0) {
                    warp_launch(lambert_term_kernel, parallel);
                    warp_launch(beam_term_kernel, parallel);
                }
            });
            timed("direct: beam patch states", parallel_pairs, [&] {
                if (parallel > 0) {
                    count_work ? warp_launch(patch_parallel_kernel<true>, parallel) : warp_launch(patch_parallel_kernel<false>, parallel);
                }
            });
            timed("direct: beam map look-ups", parallel_pairs, [&] {
                if (parallel > 0) {
                    count_work ? warp_launch((look_warp_kernel<true, true>), parallel) : warp_launch((look_warp_kernel<false, true>), parallel);
                }
            });
            int made[BATCH_STATS] = {};
            read_stats(made, BATCH_STATS);
            for (int c = 0; c < 4; ++c) {
                class_small[c] += made[c == 0 ? STAT_WHOLE : c == 1 ? STAT_CLIP : c == 2 ? STAT_AREA : STAT_UNAPART];
                class_general[c] += made[STAT_GENERAL_WHOLE + c];
            }
            whole_total += made[STAT_WHOLE] + made[STAT_GENERAL_WHOLE];
            clip_total += made[STAT_CLIP] + made[STAT_GENERAL_CLIP];
            area_total += made[STAT_AREA] + made[STAT_UNAPART] + made[STAT_GENERAL_PLAIN] + made[STAT_GENERAL_UNAPART];
            // The pairs of the small records: a lane a pair (the clip and unapart kernels take the queue's places 32 at a time as their warps come, each thread with a slice of the arena:
            // as many threads as the card holds at once or slices there are, or as pairs there can be). The general events' pairs: a block a group of events at a time, each thread of the
            // block with a slice of its own where the class has lists.
            const auto threads_of = [&](auto kernel, long long jobs) {
                return static_cast<int>(std::min<long long>(std::min<long long>(jobs, std::max<long long>(pairs_bound, 1)), static_cast<long long>(resident(kernel, 64)) * 64) / 64 * 64);
            };
            if (!arena_possible && made[STAT_CLIP] + made[STAT_GENERAL_CLIP] + made[STAT_UNAPART] + made[STAT_GENERAL_UNAPART] > 0) {
                throw std::runtime_error("a pair was classed as clipped or unapart in a scene that has no finite bin");
            }
            const int clip_threads = std::max(64, threads_of(clip_small_kernel, static_cast<long long>(clip_jobs)));
            const int unapart_threads = std::max(64, threads_of(unapart_small_kernel, static_cast<long long>(arena_jobs)));
            const unsigned tiles = static_cast<unsigned>(std::max<long long>(1, groups_bound));
            const auto tile_launch = [&](auto kernel, long long jobs) {
                const unsigned cap_blocks = std::max<unsigned>(1, static_cast<unsigned>(std::min<long long>(jobs / TILE_BLOCK, resident(kernel, TILE_BLOCK))));
                kernel<<<std::min(tiles, cap_blocks), TILE_BLOCK, 0, stream>>>(scene, b, count_work ? 1 : 0);
            };
            timed("direct: whole bins", made[STAT_WHOLE] + made[STAT_GENERAL_WHOLE], [&] {
                if (pairs_bound > 0) {
                    whole_small_kernel<<<capped(whole_small_kernel, pairs_bound, 128), 128, 0, stream>>>(scene, b, count_work ? 1 : 0);
                    tile_launch(whole_tile_kernel, 1LL << 40);
                }
            });
            timed("direct: clipped bins", made[STAT_CLIP] + made[STAT_GENERAL_CLIP], [&] {
                if (pairs_bound > 0 && arena_possible) {
                    clip_small_kernel<<<std::min(clip_threads / 64, (scene.excluded_bounds > 0 ? CLIP_BLOCKS_UNRESOLVED : CLIP_BLOCKS_PLAIN) * sms), 64, 0, stream>>>(scene, b, count_work ? 1 : 0);
                    tile_launch(clip_tile_kernel, static_cast<long long>(clip_jobs));
                }
            });
            timed("direct: area draws, plain", made[STAT_AREA] + made[STAT_GENERAL_PLAIN], [&] {
                if (pairs_bound > 0) {
                    plain_small_kernel<<<capped(plain_small_kernel, pairs_bound, 128), 128, 0, stream>>>(scene, b, count_work ? 1 : 0);
                    tile_launch(plain_tile_kernel, 1LL << 40);
                }
            });
            timed("direct: area draws, unapart", made[STAT_UNAPART] + made[STAT_GENERAL_UNAPART], [&] {
                if (pairs_bound > 0 && arena_possible) {
                    unapart_small_kernel<<<unapart_threads / 64, 64, 0, stream>>>(scene, b, count_work ? 1 : 0);
                    tile_launch(unapart_tile_kernel, static_cast<long long>(arena_jobs));
                }
            });
            // The pairs whose own lists were full (none in most batches: the blocks end at once): read again in the lattice's lists.
            if (pairs_bound > 0 && arena_possible) {
                int retry_items = 0;
                if (profile) {
                    cudaMemcpyAsync(&retry_items, b.stats + STAT_RETRY, sizeof(int), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                }
                timed("direct: retries", retry_items, [&] {
                    if (layout.tier1_blocks > 0) {
                        retry_small_kernel<<<static_cast<unsigned>(layout.tier1_blocks), 64, 0, stream>>>(scene, b, count_work ? 1 : 0);
                    }
                    retry_kernel<<<static_cast<unsigned>(layout.retry_blocks), 1, 0, stream>>>(scene, b, count_work ? 1 : 0);
                });
            }
            int pencils = 0;
            if (profile) {
                cudaMemcpyAsync(&pencils, b.stats + STAT_PENCILS, sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
            pencil_total += pencils;
            // The walks of the ramps (a range of the walk queue, set on the device): the windows (classify), the lists by size, the three sizes of window, the walk of
            // levels for the larger and for those that left their window, then each pair's end.
            const auto run_walks = [&](int mode) {
                if (pairs_bound <= 0 || scene.ramp_walks_possible == 0) {
                    return;  // (a scene in which no pair can have a ramp that is a walk launches none of the walk's kernels)
                }
                walk_range_kernel<<<1, 1, 0, stream>>>(b, mode);
                cudaMemsetAsync(b.stats + STAT_CLASS, 0, (STAT_OFFSET - STAT_CLASS) * sizeof(int), stream);
                walk_classify_kernel<<<capped(walk_classify_kernel, pairs_bound, 64), 64, 0, stream>>>(scene, b);
                walk_chunk_count_kernel<<<capped(walk_chunk_count_kernel, pairs_bound / WALK_CHUNK + 1, WALK_CHUNK), WALK_CHUNK, 0, stream>>>(b);
                walk_chunk_scan_kernel<<<1, 256, 0, stream>>>(b);
                walk_scatter_kernel<<<capped(walk_scatter_kernel, pairs_bound / WALK_CHUNK + 1, WALK_CHUNK), WALK_CHUNK, 0, stream>>>(b);
                const auto windows = [&](auto kernel, int which, int first) {
                    cudaMemsetAsync(b.stats + STAT_WALK_NEXT, 0, sizeof(int), stream);
                    kernel<<<resident(kernel, 128), 128, 0, stream>>>(scene, b, which, first);
                };
                const auto levels = [&](int which) {
                    cudaMemsetAsync(b.stats + STAT_WALK_NEXT, 0, sizeof(int), stream);
                    walk_kernel<<<resident(walk_kernel, WALK_BLOCK), WALK_BLOCK, 0, stream>>>(scene, b, which);
                };
                // the walks of the sizes 32 and 64 first in the window of the size below; the rest in their own (the lists of what the first pass did not end: 5, 6)
                windows(window_kernel<16>, 0, 0);
                windows(window_kernel<16>, 1, 1);
                windows(window_kernel<32>, 2, 1);
                windows(window_kernel<32>, 5, 0);
                windows(window_kernel<64>, 6, 0);
                levels(3);
                levels(4);
#ifdef BCU_VERIFY_FIRST
                // (the check of the first pass: every walk of the sizes 32 and 64 in its own window, against the answer the queue holds)
                windows(window_kernel<32>, 1, 2);
                windows(window_kernel<64>, 2, 2);
#endif
                walk_finish_kernel<<<capped(walk_finish_kernel, pairs_bound, 64), 64, 0, stream>>>(scene, b);
            };
            int walks = 0;
            if (profile) {
                cudaMemcpyAsync(&walks, b.stats + STAT_WALKS, sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
            walk_total += walks;
            timed("direct: ramp walks", walks, [&] { run_walks(0); });
            timed("direct: connections", events_items * scene.connector_count, [&] {
                if (scene.connector_count > 0) {
                    const long long n = static_cast<long long>(b.count) * scene.connector_count;
                    connect_kernel<true><<<blocks(n, 128), 128, 0, stream>>>(scene, b, scene.connector_count, count_work ? 1 : 0);
                    connect_kernel<false><<<blocks(n, 128), 128, 0, stream>>>(scene, b, scene.connector_count, count_work ? 1 : 0);
                }
            });
            // The sky's broad part: the events' points, the visibility of each draw (one bit, the raygen makes the direction itself), the seen draws' light.
            if (scene.sky_broad != 0) {
                const int draws = scene.sky_draws;
                int group = 1;
                while (group < draws && group < 32) {
                    group *= 2;
                }
                timed("direct: sky events", events_items, [&] { sky_prepare_kernel<<<blocks(events_bound, 128), 128, 0, stream>>>(scene, b); });
                timed("direct: sky visibility", events_items * draws, [&] {
                    cudaMemsetAsync(b.sky_bits, 0, sizeof(unsigned) * ((static_cast<std::size_t>(events_bound) * draws + 31) / 32 + 2), stream);
                    SkyDraws q{};
                    q.events = b.sky_events;
                    q.directions = b.sky_directions;
                    q.bits = b.sky_bits;
                    q.total = events_bound * draws;
                    q.draws = draws;
                    q.stride = scene.sky_stride;
                    q.traced = profile ? sky_traced : nullptr;
                    for (long long first = 0; first < q.total; first += SKY_CHUNK) {
                        q.first = first;
                        const int span = static_cast<int>((std::min(SKY_CHUNK, q.total - first) + 31) / 32 * 32);
                        sky_directions_kernel<<<(span + 127) / 128, 128, 0, stream>>>(scene, q, b.sky_directions, span);
                        sky(q, span, stream);
                    }
                });
#ifdef BCU_SKY_VERIFY
                if (profile) {
                    const long long words = (static_cast<long long>(events_bound) * draws + 31) / 32;
                    sky_mask_checksum_kernel<<<static_cast<unsigned>((words + 127) / 128), 128, 0, stream>>>(b.sky_bits, b.sky_events, words, draws, sky_traced + 2);
                }
#endif
                timed("direct: sky shading", events_items * draws, [&] {
                    // (the events with a seen bit, then the light of their draws; a group of a block keeps its event's record in shared memory)
                    cudaMemsetAsync(b.sky_count, 0, 2 * sizeof(int), stream);
                    sky_list_kernel<<<blocks(events_bound, 128), 128, 0, stream>>>(scene, b);
                    const auto shade = [&](auto kernel, std::size_t record_bytes) {
                        const std::size_t bytes = record_bytes * (128 / group);
                        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
                        int per_sm = 0;
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 128, bytes);
                        kernel<<<std::max(1, sms * per_sm), 128, bytes, stream>>>(scene, b, group);
                    };
                    shade(sky_shade_kernel<true>, sizeof(LambertView));
                    shade(sky_shade_kernel<false>, sizeof(DirectEvent));
                });
            }
            int lines_asked[4] = {};
            read_stats(lines_asked, 4);
            line_total += lines_asked[3];
            b.segments.count = b.stats + STAT_LINES;
            timed("direct: visibility lines", lines_asked[3], [&] {
                if (lines_bound > 0) {
                    trace(b.segments, static_cast<int>(lines_bound), stream);
                }
            });
            timed("direct: add lines", lines_asked[3], [&] {
                if (lines_bound > 0) {
                    apply_kernel<<<capped(apply_kernel, lines_bound, 128), 128, 0, stream>>>(scene, b);
                    finish_kernel<<<capped(finish_kernel, lines_bound, 64), 64, 0, stream>>>(scene, b);
                }
            });
            // The pairs whose line decided the map's answer take their ramp now: the walks of those.
            int walks_all = 0;
            if (profile) {
                cudaMemcpyAsync(&walks_all, b.stats + STAT_WALKS, sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
            walk_total += walks_all - walks;
            timed("direct: ramp walks of the lines", walks_all - walks, [&] { run_walks(1); });
            // The place the host waits for the device in a batch: how many ramps need the receiver's own shadows. A scene with no cell that lends triangles has no such ramp,
            // and the batch does not wait (the stage waited once, for the number of events).
            int tails = 0;
            if (tails_possible) {
                cudaMemcpyAsync(&tails, b.stats + STAT_TAILS, sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                ++stops;
            }
            tail_total += tails;
            timed("direct: ramp with the receiver's own shadows", tails, [&] {
                // The round's list of jobs (the walks whose ramp needs the receiver's own shadows), counted once: a job with no cone ends at once, the others are cut into windows
                // by the sums of their cones and rows (all of a window's jobs have cones). A window is made once, its strips cut by the queue; the strips that cutting did not help
                // are kept in the pool with the lines they need until the pool is full or the call ends, and their jobs end then. What the pools had no room for goes to the retry
                // list, the next round's input, and the rounds go on until none is left. A job that no window can take (it fills the pools alone) is not read.
                int* in_item = b.tail_item;
                int* spare_item = b.retry_item;
                const int* live = b.stats + STAT_TAILS;
                int n_in = tails;
                int made[TC_COUNT] = {};
                for (int round = 0; n_in > 0; ++round) {
                    const int mine = TC_DEFERRED + round % 2;
                    cudaMemsetAsync(tb.counters + mine, 0, sizeof(int), stream);
                    cudaMemsetAsync(tb.counters + TC_STREAM, 0, sizeof(int), stream);
                    tail_count_kernel<<<blocks(n_in, 64), 64, 0, stream>>>(scene, b, tb, in_item, n_in, live, spare_item, mine);
                    for (int* counts : {tb.plan_cones, tb.plan_rows, tb.plan_rank}) {
                        std::size_t bytes = scan_bytes;
                        cub::DeviceScan::InclusiveSum(scan_storage, bytes, counts, counts, n_in, stream);
                    }
                    tail_place_kernel<<<capped(tail_place_kernel, tb.stream_capacity, 128), 128, 0, stream>>>(tb);
                    tail_plan_kernel<<<1, 1, 0, stream>>>(tb, n_in, plan_windows);
                    int windows = 0;
                    cudaMemcpyAsync(&windows, plan_windows, sizeof(int), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    ++stops;
                    tail_windows += windows;
                    for (int w = 0; w < windows; ++w) {
                        cudaMemsetAsync(tb.counters, 0, TC_DEFERRED * sizeof(int), stream);
                        tail_window_kernel<<<1, 1, 0, stream>>>(tb, w);
                        tail_job_kernel<<<capped(tail_job_kernel, 1 << 20, 64), 64, 0, stream>>>(scene, b, tb, in_item, w);
                        tail_cone_kernel<<<capped(tail_cone_kernel, 1 << 20, 64), 64, 0, stream>>>(scene, tb, w);
                        strip_classify_kernel<<<capped(strip_classify_kernel, tb.row_capacity, 64), 64, 0, stream>>>(scene, tb);
                        strip_sort_kernel<<<capped(strip_sort_kernel, tb.strip_capacity, 128), 128, 0, stream>>>(tb, b.stats + STAT_TAIL_STRIPS);
                        tail_collect_kernel<<<capped(tail_collect_kernel, tb.job_capacity, 64), 64, 0, stream>>>(tb, spare_item, mine);
                        cudaMemsetAsync(tb.queue_stamp, 0, static_cast<std::size_t>(QUEUE_SLOTS) * sizeof(int), stream);
                        strip_queue_start_kernel<<<1, 1, 0, stream>>>(tb, static_cast<int>(TC_STRIPS), static_cast<int>(TC_UNFIT0));
                        tail_launches += 2;
                        launch_persistent(strip_queue_kernel<QUEUE_BLOCK_WARPS>, 32 * QUEUE_BLOCK_WARPS, sms, &room_warps[0], stream, tb, static_cast<const StripItem*>(tb.sorted),
                                          static_cast<int>(TC_STRIPS));
                        // The one wait of the window: what the queue handed over, and the pool's room for it (a pool that cannot take it is emptied first).
                        int pc[POOL_COUNT];
                        cudaMemcpyAsync(made, tb.counters, sizeof(made), cudaMemcpyDeviceToHost, stream);
                        cudaMemcpyAsync(pc, tb.pool.counters, sizeof(pc), cudaMemcpyDeviceToHost, stream);
                        cudaStreamSynchronize(stream);
                        ++stops;
                        tail_window_jobs += made[TC_JOBS];
                        tail_window_jobs_most = std::max<long long>(tail_window_jobs_most, made[TC_JOBS]);
                        const int handed[2] = {std::min(made[TC_HAND0], tb.strip_capacity), std::min(made[TC_HAND1], tb.strip_capacity)};
                        const int handed_strips = handed[0] + handed[1];
                        if (handed_strips > 0 && (handed_strips > tb.pool.strip_capacity || made[TC_HAND_LINES] > tb.pool.cone_capacity)) {
                            // (more than the pool can hold at all: this window's strips are done in the window, in its own cones, as before)
                            tail_launches += 3;
                            launch_persistent(strip_room_kernel<128, 256, 2>, 64, sms, &room_warps[1], stream, tb, static_cast<const StripItem*>(tb.split[0]), static_cast<int>(TC_HAND0),
                                              tb.split[1], static_cast<int>(TC_HAND1), false);
                            cudaMemsetAsync(tb.counters + TC_NEXT, 0, sizeof(int), stream);
                            launch_persistent(strip_room_kernel<512, 1024, 2>, 64, sms, &room_warps[2], stream, tb, static_cast<const StripItem*>(tb.split[1]), static_cast<int>(TC_HAND1),
                                              tb.unfit[0], static_cast<int>(TC_UNFIT0), true);
                            for (int again = 0;; ++again) {
                                cudaMemcpyAsync(made, tb.counters, sizeof(made), cudaMemcpyDeviceToHost, stream);
                                cudaStreamSynchronize(stream);
                                ++stops;
                                if (made[TC_UNFIT0 + again % 2] <= 0) {
                                    break;
                                }
                                cut(tb, TC_UNFIT0 + again % 2, tb.unfit[again % 2], TC_UNFIT0 + (again + 1) % 2);
                            }
                            tail_big_windows += 1;
                        } else if (handed_strips > 0) {
                            if (pc[POOL_STRIPS] > 0 && (pc[POOL_STRIPS] + handed_strips > tb.pool.strip_capacity || pc[POOL_CONES] + made[TC_HAND_LINES] > tb.pool.cone_capacity)) {
                                flush_pool(pc);
                            }
                            pool_used = true;
                            for (int k = 0; k < 2; ++k) {
                                if (handed[k] > 0) {
                                    tail_stash_kernel<<<capped(tail_stash_kernel, 32LL * handed[k], 128), 128, 0, stream>>>(tb, k == 0 ? tb.split[0] : tb.split[1], TC_HAND0 + k);
                                }
                            }
                            tail_assign_kernel<<<capped(tail_assign_kernel, tb.job_capacity, 64), 64, 0, stream>>>(b, tb);
                            tail_fix_kernel<<<capped(tail_fix_kernel, tb.pool.strip_capacity, 64), 64, 0, stream>>>(tb);
                            tail_fixed_kernel<<<1, 1, 0, stream>>>(tb);
                            tail_launches += 4;
                        }
                        tail_finish_kernel<<<capped(tail_finish_kernel, tb.job_capacity, 64), 64, 0, stream>>>(scene, b, tb);
                    }
                    const int deferred = made[mine];
                    tail_deferred += deferred;
                    if (deferred <= 0) {
                        break;
                    }
                    if (deferred >= n_in) {
                        // (none of them took room in a window of its own: a job larger than the pools, not read)
                        tail_over_kernel<<<blocks(deferred, 64), 64, 0, stream>>>(b, spare_item, tb.counters + mine, deferred);
                        break;
                    }
                    live = tb.counters + mine;
                    std::swap(in_item, spare_item);
                    n_in = deferred;
                }
            });
        }
        // The wave's end: the strips kept in the pool are found and their jobs end, before the picture takes the lines' values.
        if (pool_used) {
            int pc[POOL_COUNT];
            cudaMemcpyAsync(pc, tb.pool.counters, sizeof(pc), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            ++stops;
            flush_pool(pc);
        }
#if defined(BCU_DUMP_SHARES) && defined(BCU_WALK_COUNTERS)
        {
            int n = 0;
            cudaMemcpyFromSymbol(&n, g_look_n, sizeof(n));
            n = std::min(n, LOOK_KEYS);
            std::vector<unsigned long long> keys(static_cast<std::size_t>(n));
            cudaMemcpyFromSymbol(keys.data(), g_look_key, keys.size() * sizeof(unsigned long long));
            if (FILE* f = std::fopen(BCU_DUMP_SHARES ".looks", "ab")) {
                std::fwrite(keys.data(), sizeof(unsigned long long), keys.size(), f);
                std::fclose(f);
            }
        }
#endif
        picture_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(picture, queue);
        int stats[STAT_COUNT] = {}, count = 0;
        read_stats(stats, STAT_COUNT);
        if (profile) {
            if (scene.sky_broad != 0) {
                unsigned long long rays[3] = {};
                cudaMemcpy(rays, sky_traced, sizeof(rays), cudaMemcpyDeviceToHost);
                std::printf("sky draws: %d an event, %llu rays traced\n", scene.sky_draws, rays[0]);
#ifdef BCU_SKY_VERIFY
                std::printf("sky verify: draws that differ from the one made by the searches over the whole cdfs or in the raygen: %llu; checksum of the visibility masks %llu\n", rays[1], rays[2]);
#endif
            }
            std::printf("direct stage pairs (of the small records / of the general events): whole bins %lld / %lld, clipped bins %lld / %lld, plain area draws %lld / %lld, unapart area draws %lld / %lld\n",
                        class_small[0], class_general[0], class_small[1], class_general[1], class_small[2], class_general[2], class_small[3], class_general[3]);
            cudaMemcpy(&count, queue.queued, sizeof(int), cudaMemcpyDeviceToHost);
            tail_strips = stats[STAT_TAIL_STRIPS];
            for (int f = 0; f < 2; ++f) {
                const int* tally = stats + STAT_FILTER + 4 * f;
                if (tally[0] > 0) {
                    std::printf("joint filter of the support (%s): %d calls of a warp, %.1f support triangles each, %.1f left after the filter, %d stopped for want of room (%d places)\n",
                                f == 0 ? "clip kernels" : "pair classes", tally[0], static_cast<float>(tally[1]) / tally[0], static_cast<float>(tally[2]) / tally[0], tally[3], SURVIVORS);
                }
            }
            if (!tails_possible && stats[STAT_TAILS] > 0) {
                throw std::runtime_error("a pair needed the ramp's second part in a scene the beam table said cannot have it");
            }
#ifdef BCU_R32V
            {
                unsigned long long check[2] = {};
                cudaMemcpyFromSymbol(check, g_pair_check, sizeof(check));
                std::printf("pair check: %llu results, checksum %llu\n", check[1], check[0]);
            }
#endif
            if (stats[STAT_RETRIED_SMALL] > 0 || stats[STAT_RETRIED] > 0) {
                std::printf("direct stage: pairs whose own lists were full (%d pieces, %d corners) were read again: %d in lists of %d pieces and %d corners (%zu bytes a slice, a thread each), %d of them (or draws of them) in the lattice's lists "
                            "(%d pieces, %zu bytes a slice, %zu blocks)\n", LIT_POLYS, LIT_VERTS, stats[STAT_RETRIED_SMALL], RETRY_SMALL_POLYS, RETRY_SMALL_VERTS, b.tier1_bytes, stats[STAT_RETRIED], b.retry_polys,
                            b.retry_bytes, layout.retry_blocks);
            }
            std::printf("direct stage: %d events in %d batches; pairs: whole bins %lld, clipped bins %lld, area draws %lld with %lld visibility lines; "
                        "pencil pairs %lld (%lld walks of the map's levels, %lld with the receiver's own shadows: %d cones, %lld strips with lines in %lld launches by class, "
                        "%lld pairs deferred to a later window; %lld windows with %lld jobs (%lld at most), %lld emptyings of the pool and %lld windows with more strips than it holds (most held: %lld strips of %d, %lld cones of %d), %d stops of the host; strip kernels' resident warps a multiprocessor %d, %d, %d); not read: ramp %d; clip lists reached %d pieces, %d corners (capacity %d, %d)\n",
                        count, (count + batch - 1) / batch, whole_total, clip_total, area_total, line_total, pencil_total, walk_total, tail_total, stats[STAT_CONES_MADE], tail_strips,
                        tail_launches, tail_deferred, tail_windows, tail_window_jobs, tail_window_jobs_most, tail_pool_flushes, tail_big_windows, pool_strips_most, tb.pool.strip_capacity, pool_cones_most, tb.pool.cone_capacity, stops, room_warps[0], room_warps[1], room_warps[2], stats[STAT_OVERFLOW], stats[STAT_MAX_PIECES], stats[STAT_MAX_CORNERS], LIT_POLYS, LIT_VERTS);
        }
#ifdef BCU_WALK_COUNTERS
        {
            unsigned long long w[WC_COUNT] = {};
            cudaMemcpyFromSymbol(w, g_walk_counters, sizeof(w));
            static const char* const names[WC_COUNT] = {
#define BCU_WC_NAME(id, name) name,
                BCU_WALK_COUNTERS_LIST(BCU_WC_NAME)
#undef BCU_WC_NAME
            };
            std::printf("walk counters:");
            for (int c = 0; c < WC_COUNT; ++c) {
                std::printf(" %s=%llu", names[c], w[c]);
            }
            std::printf("\n");
            unsigned long long hist[WH_COUNT * WH_BUCKETS] = {};
            cudaMemcpyFromSymbol(hist, g_walk_hist, sizeof(hist));
            static const char* const hist_names[WH_COUNT] = {"cones a job", "rows a job", "lines a cut strip"};
            for (int h = 0; h < WH_COUNT; ++h) {
                std::printf("walk histogram %s (0, 1, 2, 3-4, 5-8, ...):", hist_names[h]);
                for (int c = 0; c < WH_BUCKETS; ++c) {
                    std::printf(" %llu", hist[h * WH_BUCKETS + c]);
                }
                std::printf("\n");
            }
            {
                static const char* const exact_names[WE_COUNT] = {"ring of the nearest edge, window 16", "ring of the nearest edge, window 32", "ring of the nearest edge, window 64",
                                                                  "half width needed, window 16", "half width needed, window 32", "half width needed, window 64",
                                                                  "tree nodes of a tail job with cones", "tree nodes of a tail job without cones", "triangles of a tail job with cones", "triangles of a tail job without cones"};
                std::vector<unsigned long long> exact(static_cast<std::size_t>(WE_COUNT * WE_BUCKETS));
                cudaMemcpyFromSymbol(exact.data(), g_walk_exact, exact.size() * sizeof(unsigned long long));
                for (int h = 0; h < WE_COUNT; ++h) {
                    std::printf("walk exact %s (value:count):", exact_names[h]);
                    for (int c = 0; c < WE_BUCKETS; ++c) {
                        if (exact[static_cast<std::size_t>(h * WE_BUCKETS + c)] != 0) {
                            std::printf(" %d:%llu", c, exact[static_cast<std::size_t>(h * WE_BUCKETS + c)]);
                        }
                    }
                    std::printf("\n");
                }
            }
            unsigned long long fine[WF_COUNT * WF_BUCKETS] = {};
            cudaMemcpyFromSymbol(fine, g_walk_fine, sizeof(fine));
            unsigned long long fine_sum[WF_COUNT * WF_BUCKETS];
            cudaMemcpyFromSymbol(fine_sum, g_walk_fine_sum, sizeof(fine_sum));
            static const char* const fine_names[WF_COUNT] = {"steps a walk", "lines of a leaf", "breaks of a leaf", "cycles of a warp a strip", "lines of a strip that was cut", "cycles of an area", "cycles of a cut", "cycles of a strip in a larger room", "cycles of a classified event"};
            for (int h = 0; h < WF_COUNT; ++h) {
                std::printf("walk fine %s (0, then 4 a doubling from 1):", fine_names[h]);
                for (int c = 0; c < WF_BUCKETS; ++c) {
                    std::printf(" %llu", fine[h * WF_BUCKETS + c]);
                }
                std::printf("\n");
                std::printf("walk fine sums %s:", fine_names[h]);
                for (int c = 0; c < WF_BUCKETS; ++c) {
                    std::printf(" %llu", fine_sum[h * WF_BUCKETS + c]);
                }
                std::printf("\n");
            }
            const unsigned long long zero[WC_COUNT] = {};
            cudaMemcpyToSymbol(g_walk_counters, zero, sizeof(zero));
            const unsigned long long zero_hist[WH_COUNT * WH_BUCKETS] = {};
            cudaMemcpyToSymbol(g_walk_hist, zero_hist, sizeof(zero_hist));
            const unsigned long long zero_fine[WF_COUNT * WF_BUCKETS] = {};
            cudaMemcpyToSymbol(g_walk_fine, zero_fine, sizeof(zero_fine));
            cudaMemcpyToSymbol(g_walk_fine_sum, zero_fine, sizeof(zero_fine));
            const std::vector<unsigned long long> zero_exact(static_cast<std::size_t>(WE_COUNT * WE_BUCKETS));
            cudaMemcpyToSymbol(g_walk_exact, zero_exact.data(), zero_exact.size() * sizeof(unsigned long long));
        }
#endif
        return stops;
    }

}  // namespace bcu
