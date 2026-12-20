// The walk of the lines through the scene (docs/design.md 3, stage "walk"): one trace of the world's acceleration structure a line, the closest piece
// along it, and from the piece's row everything else (its cell, its place in the cell, the local point). The CPU program marches cell by cell and
// meets the same first piece (frontend/triangles/region_content.cpp march); a cell is the carrier of a piece, not a step of the line.
#include <optix.h>

#include "src/read/physics/camera_line.cuh"
#include "src/read/physics/cell.cuh"
#include "src/read/physics/coverage.cuh"
#include "src/read/physics/face_offset.cuh"
#include "src/read/physics/hit_event.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/shell.cuh"
#include "src/read/physics/spawn.cuh"
#include "src/read/physics/tail_event.cuh"
#include "src/read/programs/params.cuh"

using namespace bcu;

extern "C" {
__constant__ WalkParams params;
}

namespace {

    // The per-line record of the counting build (programs/params.cuh LineRecord): one thread owns its line, the any-hit runs in that thread.
#ifdef BCU_WALK_COUNTERS
#define LINE_COUNT(slot, n) (params.record[LR_COUNT * optixGetLaunchIndex().x + (slot)] += static_cast<unsigned>(n))
#else
#define LINE_COUNT(slot, n) ((void)0)
#endif

    constexpr float RAY_FAR = 1.0e30f;
    // The hit groups of the pipeline: the closest piece along a line, and the share a visibility segment keeps.
    constexpr unsigned GROUP_CLOSEST = 0u, GROUP_SHARE = 1u;
    constexpr unsigned MISS_NONE = 0u, MISS_VISIBLE = 1u;

    struct Answer {
        bool hit;
        float t;
        int row;
    };

    // The closest piece along the line from o in direction d, not one of the plane `skip_plane` (-1: none is skipped; the any-hit then runs only for the partly
    // covering pieces, the structure's other pieces having none).
    __device__ Answer closest(float3 o, float3 d, int skip_plane, float tmin) {
        unsigned p0 = __float_as_uint(0.0f), p1 = 0xffffffffu, p2 = static_cast<unsigned>(skip_plane);
        LINE_COUNT(LR_TRACES, 1);
        optixTrace(params.world, o, d, tmin, RAY_FAR, 0.0f, OptixVisibilityMask(255), skip_plane >= 0 ? OPTIX_RAY_FLAG_ENFORCE_ANYHIT : OPTIX_RAY_FLAG_NONE, GROUP_CLOSEST, 0,
                   MISS_NONE, p0, p1, p2);
        if (p1 == 0xffffffffu) {
            return {false, 0.0f, -1};
        }
        return {true, __uint_as_float(p0), params.scene.gas_row[p1]};
    }

}  // namespace

#include "src/read/programs/transmittance.cuh"
#include "src/read/programs/sky.cuh"

namespace {

#ifdef BCU_WALK_COUNTERS
// What the walk of a line keeps for the record of the long lines (device/long_lines.cuh).
struct LongTrack {
    long long begin;
    int traces, self_close, same_piece, total_reflect, reason;
    float min_t, max_t, sum_t, min_ratio;
    float close_t, close_cos;
    int close[8];
};

__device__ __forceinline__ void long_answer(LongTrack& track, const Answer& a, float clearance, int start_row) {
    ++track.traces;
    if (a.hit) {
        if (a.t < 8.0f * clearance && track.close_t == 0.0f) {
            const SceneView& s = params.scene;
            const int hit_cell = cell_of_row(s, a.row), start_cell = cell_of_row(s, start_row);
            const float* fh = s.piece_frame + 9 * a.row;
            const float* fs = s.piece_frame + 9 * start_row;
            const float3 nh = to_world_direction(load_placement(s, hit_cell), make3(fh[6], fh[7], fh[8])), ns = to_world_direction(load_placement(s, start_cell), make3(fs[6], fs[7], fs[8]));
            track.close_t = a.t;
            track.close_cos = dot(nh, ns);
            track.close[0] = hit_cell, track.close[1] = s.piece_i[5 * a.row + col::PIECE_PLANE], track.close[2] = s.piece_face[a.row];
            track.close[3] = start_cell, track.close[4] = s.piece_i[5 * start_row + col::PIECE_PLANE], track.close[5] = s.piece_face[start_row];
            track.close[6] = a.row, track.close[7] = start_row;
        }
        track.min_t = fminf(track.min_t, a.t);
        track.max_t = fmaxf(track.max_t, a.t);
        track.sum_t += a.t;
        track.min_ratio = fminf(track.min_ratio, clearance > 0.0f ? a.t / clearance : 0.0f);
        track.self_close += a.t < 8.0f * clearance ? 1 : 0;
        track.same_piece += a.row == start_row ? 1 : 0;
    }
}

// The step of a followed pixel's deep line: the event it met and the way it went (after the pass, where it passed).
__device__ __forceinline__ void long_follow(int line, float3 incoming, float t, int info) {
    const LongLines& L = params.long_lines;
    const int pixel = params.lines.pixel[line];
    if (L.steps == nullptr || params.lines.events[line] < 16 || (pixel != L.follow[0] && pixel != L.follow[1] && pixel != L.follow[2])) {
        return;
    }
    const int at = atomicAdd(L.step_count, 1);
    if (at >= L.step_capacity) {
        return;
    }
    FollowStep& f = L.steps[at];
    const float4 w = params.events.world[line], d = params.lines.direction[line], wt = params.lines.weight[line];
    float3 side = make3(0.0f, 0.0f, 0.0f), law = side;
    if (params.events.kind[line] == KIND_EVENT) {
        smooth_normals(params.scene, params.lines, params.events, params.pool, line, &side, &law);
    }
    f.pixel = pixel;
    f.events = params.lines.events[line];
    f.steps = params.lines.steps[line];
    f.info = info;
    f.key = params.lines.key[line];
    f.point[0] = w.x, f.point[1] = w.y, f.point[2] = w.z, f.point[3] = t;
    f.incoming[0] = incoming.x, f.incoming[1] = incoming.y, f.incoming[2] = incoming.z, f.incoming[3] = dot(incoming, side);
    f.outgoing[0] = d.x, f.outgoing[1] = d.y, f.outgoing[2] = d.z, f.outgoing[3] = dot(make3(d.x, d.y, d.z), side);
    f.side[0] = side.x, f.side[1] = side.y, f.side[2] = side.z, f.side[3] = 0.0f;
    f.law[0] = law.x, f.law[1] = law.y, f.law[2] = law.z, f.law[3] = dot(incoming, law);
    f.weight[0] = wt.x, f.weight[1] = wt.y, f.weight[2] = wt.z, f.weight[3] = params.lines.share[line];
}

__device__ __forceinline__ void long_end(const LongTrack& track, int line, int passes) {
    const LongLines& L = params.long_lines;
    if (L.hist == nullptr) {
        return;
    }
    const int events = params.lines.events[line];
    const int bucket = long_bucket(events);
    const unsigned long long cycles = static_cast<unsigned long long>(clock64() - track.begin);
    atomicAdd(L.hist + 2 * bucket, 1ULL);
    atomicAdd(L.hist + 2 * bucket + 1, cycles);
    L.slot_bucket[line] = bucket;
    L.slot_record[line] = -1;
    if (events < LONG_MIN_EVENTS) {
        return;
    }
    const int at = atomicAdd(L.count, 1);
    if (at >= L.capacity) {
        return;
    }
    L.slot_record[line] = at;
    LongRecord& r = L.record[at];
    const int kind = params.events.kind[line];
    const SceneView& s = params.scene;
    r.pixel = params.lines.pixel[line];
    r.events = events;
    r.passes = passes;
    r.steps = params.lines.steps[line];
    r.end_kind = kind;
    r.cell = kind == KIND_EVENT ? params.events.cell[line] : -1;
    r.material = kind == KIND_EVENT ? s.piece_mat[s.piece_first[r.cell] + params.events.piece[line]] : -1;
    r.reason = track.reason;
    r.self_close = track.self_close;
    r.same_piece = track.same_piece;
    r.total_reflect = track.total_reflect;
    r.traces = track.traces;
    r.min_t = track.min_t;
    r.max_t = track.max_t;
    r.sum_t = track.sum_t;
    r.min_ratio = track.min_ratio;
    r.close_t = track.close_t;
    r.close_cos = track.close_cos;
    r.close_hit_cell = track.close[0], r.close_hit_plane = track.close[1], r.close_hit_face = track.close[2];
    r.close_start_cell = track.close[3], r.close_start_plane = track.close[4], r.close_start_face = track.close[5];
    r.close_hit_row = track.close[6], r.close_start_row = track.close[7];
    const float4 w = params.lines.weight[line];
    r.weight[0] = w.x, r.weight[1] = w.y, r.weight[2] = w.z, r.weight[3] = params.lines.share[line];
    r.contribution = 0.0f;
    r.cycles = cycles;
}
#endif

// The line of the slot `line`: from where the slot says it starts to the next event. Where the event is a smooth glass or mirror that owes nothing, the line goes on past it
// (device/spawn.cuh smooth_pass) at most `pass_bound` times: the slot takes its state, and only the last event is left in it. The paths a pass lets go on besides the line's own go
// to the sink (the pool in the steps, the stack of the thread in the walk of the last lines).
template <class Sink>
__device__ __forceinline__ void walk_slot(int line, int pass_bound, const Sink& sink) {
    const SceneView& s = params.scene;
#ifdef BCU_WALK_COUNTERS
    LongTrack track{clock64(), 0, 0, 0, 0, LL_NOT_SMOOTH, 3.0e38f, 0.0f, 0.0f, 3.0e38f, 0.0f, 0.0f, {-1, -1, -1, -1, -1, -1, -1, -1}};
#endif
    for (int passes = 0;; ++passes) {
#ifdef BCU_TAIL_COUNTERS
        sink.at_pass(passes);
#endif
        const float4 ow = params.lines.origin[line];
        const float3 origin = make3(ow.x, ow.y, ow.z);
        const float4 dw = params.lines.direction[line];
        const float3 dir = make3(dw.x, dw.y, dw.z);
        if (params.lines.steps[line] + 1 > params.max_steps) {
            end_answer(params.lines, params.events, line, params.lines.start_cell[line], origin);
#ifdef BCU_WALK_COUNTERS
            track.reason = LL_STEPS;
            long_end(track, line, passes);
#endif
            return;
        }
        // A line leaving a piece (RegionContent::leave): a surface lying in a face looks out of its cell, so a line leaving it below the face is in matter and
        // absorbed unless the surface transmits, and one leaving it above goes out by the face and meets what lies in the face of the cell across (nothing of the
        // cell's own is in its way: the pieces in faces are put inside their cells in the structure). Otherwise the plane of the piece is the one the line does not
        // meet again, whatever cell its pieces are of.
        const int cell = params.lines.start_cell[line];
        const int row = s.piece_first[cell] + params.lines.start_piece[line];
        const int face = s.piece_face[row];
        const bool inward = face >= 0 && !(dot(to_local_direction(load_placement(s, cell), dir), face_normal(load_face(s, cell, face))) > 0.0f);
        if (inward && s.piece_i[5 * row + col::PIECE_TWO_SIDED] == 0) {
            end_answer(params.lines, params.events, line, cell, origin);
#ifdef BCU_WALK_COUNTERS
            track.reason = LL_ENDED;
            long_end(track, line, passes);
#endif
            return;
        }
        const int skip_plane = face < 0 || inward ? s.piece_i[5 * row + col::PIECE_PLANE] : -1;
        const float clearance = start_clearance(origin);
#ifdef BCU_TAIL_COUNTERS
        const long long c0 = clock64();
#endif
        const Answer a = closest(origin, dir, skip_plane, clearance);
#ifdef BCU_TAIL_COUNTERS
        const long long c1 = clock64();
        sink.note(TS_TRACE, c1 - c0);
        sink.trace();
#endif
        event_at_hit(s, params.lines, params.events, line, origin, dir, a.hit ? a.row : -1, a.t, params.max_steps);
        if ((params.lines.flags[line] & PF_SHELL) != 0) {
            // A lattice line's first crossing is the shell control's. In a step the line that may take it is listed and waits (no pass of a smooth event) for the rule's kernel after the launch;
            // the others are done with it. In the walk of the last lines the thread decides at once.
            if (Sink::DEFERS_SHELL) {
                if (shell_candidate(s, params.lines, params.events, line)) {
                    params.lines.shell_list[atomicAdd(params.lines.shell_stats + SS_LISTED, 1)] = line;
                    return;
                }
                params.lines.flags[line] = params.lines.flags[line] & ~PF_SHELL;
            } else {
                shell_rule(s, params.lines, params.events, line);
            }
        }
#ifdef BCU_WALK_COUNTERS
        long_answer(track, a, clearance, row);
        int info = -1;
        const bool bounded = passes >= pass_bound;
        const bool passed = !bounded && smooth_pass(s, params.lines, params.events, params.pool, line, &info, sink);
        track.total_reflect += passed && info == 1 && sharp_kind(s, s.piece_mat[a.row]) == SK_GLASS ? 1 : 0;
        long_follow(line, dir, a.t, bounded ? -4 : info);
        if (!passed) {
            const int kind = params.events.kind[line];
            track.reason = bounded ? LL_BOUND : (info == -2 ? LL_BUDGET : (info == -3 ? LL_NO_CHILD : (kind == KIND_ENDED ? LL_ENDED : (kind == KIND_EVENT ? LL_NOT_SMOOTH : LL_OUT))));
            long_end(track, line, passes);
            return;
        }
#else
        const bool passed = passes < pass_bound && smooth_pass(s, params.lines, params.events, params.pool, line, nullptr, sink);
#ifdef BCU_TAIL_COUNTERS
        sink.note(TS_WALK, clock64() - c1);
#endif
        if (!passed) {
            return;
        }
#endif
    }
}

// The line of the launch index in a step: the path the step's start kernel put in its slot.
__device__ __forceinline__ void walk_line() {
    const int launch = static_cast<int>(optixGetLaunchIndex().x);
    const int paths = params.lines.wave[W_STEP] - params.lines.wave[W_CAMERA];  // (the camera's lines have their events from the first hits)
    const int base = params.lines.wave[W_AT] + params.lines.wave[W_CAMERA];
    if (params.walk_run > 0) {
        // A thread that is done takes the next line of the list: the line keeps its slot (the list's place), only the thread that walks it is another.
        for (;;) {
            const int first = atomicAdd(params.pool.count + PP_WALK_TAKE, params.walk_run);
            if (first >= paths) {
                return;
            }
            for (int i = first; i < min(first + params.walk_run, paths); ++i) {
                walk_slot(base + i, params.pass_bound, PoolSink{});
            }
        }
    }
    if (launch >= paths) {
        return;
    }
    walk_slot(base + launch, params.pass_bound, PoolSink{});
}

// The paths of the thread's family given back to the pool (its bound is reached, or the slots are used up).
__device__ __forceinline__ void tail_give_back(TailThread& t, const Packet* first) {
    int spilled = 0;
    if (first != nullptr) {
        put_packet(params.pool, *first);
        ++spilled;
    }
    if (t.have_next) {
        put_packet(params.pool, t.next);
        t.have_next = false;
        ++spilled;
    }
    for (; t.depth > 0; ++spilled) {
        put_packet(params.pool, t.stack[--t.depth]);
    }
    if (spilled > 0) {
        atomicAdd(params.pool.count + PP_TAIL_SPILLED, spilled);
    }
}

}  // namespace

// The camera's line through each pixel: the closest piece it meets, once for the picture size (FirstHits).
extern "C" __global__ void __raygen__first_hits() {
    const int q = static_cast<int>(optixGetLaunchIndex().x);
    if (q >= params.first_hits.width * params.first_hits.height) {
        return;
    }
    const float* c = params.scene.camera;
    const Answer a = closest(make3(c[0], c[1], c[2]), camera_direction(params.scene, params.first_hits.width, params.first_hits.height, q), -1, 0.0f);
    params.first_hits.row[q] = a.hit ? a.row : -1;
    params.first_hits.distance[q] = a.t;
}

// The last lines (docs/design.md, the last lines): a thread takes a path of the pool and walks it to its end, then the first path its last event let go on, the others from its
// stack, and when its family is done the next path of the list the launch began with, until the list is empty, its bound of lines is reached or the slots are used up. Every
// line walked has its slot as in a step (the lines' arrays of the frame, taken by an atomic count) and its event is left there for the reading.
extern "C" __global__ void __raygen__tail() {
    PathPool pool = params.pool;
    const long long began = clock64();
#ifdef BCU_TAIL_COUNTERS
    if (params.tail_mode == 3 && (optixGetLaunchIndex().x & 31u) != 0u) {
        return;  // (one path a warp: the other lanes of the warp take nothing)
    }
#endif
    TailThread t;
    t.depth = 0;
    t.have_next = false;
#ifdef BCU_TAIL_COUNTERS
    t.rec = TailRecord{};
    t.cur_depth = 0;
    t.line_passes = 0;
#endif
    int walked = 0, deepest = 0;
    for (;;) {
        Packet p;
        if (t.have_next) {
            p = t.next;
            t.have_next = false;
#ifdef BCU_TAIL_COUNTERS
            t.cur_depth = t.next_depth;
            ++t.rec.next_taken;
#endif
        } else if (t.depth > 0) {
            p = t.stack[--t.depth];
#ifdef BCU_TAIL_COUNTERS
            t.cur_depth = t.stack_depth[t.depth];
            ++t.rec.stack_taken;
#endif
        } else {
            const int i = atomicSub(pool.count + PP_TAIL_TAKE, 1) - 1;
            if (i < 0) {
                break;
            }
            p = pool.packet[i];
#ifdef BCU_TAIL_COUNTERS
            t.cur_depth = 0;
            ++t.rec.list_taken;
#endif
        }
        // The slot of the line (the room was counted when the launch began); none left, or the bound reached: the path goes back to the pool.
        if (walked >= params.tail_events || atomicSub(pool.count + PP_TAIL_ROOM, 1) <= 0) {
            if (walked < params.tail_events) {
                atomicAdd(pool.count + PP_TAIL_ROOM, 1);
            }
            tail_give_back(t, &p);
            break;
        }
        const int q = atomicAdd(const_cast<int*>(params.lines.wave) + W_FILLED, 1);  // (the slots taken: the frame's own array, written by the kernels of the stages)
        start_line_from(params.lines, q, p);
        const TailSink sink{&t};
        walk_slot(q, params.tail_events, sink);
#ifdef BCU_TAIL_COUNTERS
        t.rec.passes += t.line_passes;
        t.rec.depth = max(t.rec.depth, t.cur_depth + t.line_passes + 1);
        tail_event(params.scene, params.lines, params.events, pool, params.split, params.queue_of, q, sink, params.tail_mode == 4);
#else
        tail_event(params.scene, params.lines, params.events, pool, params.split, params.queue_of, q, sink);
#endif
        ++walked;
        deepest = max(deepest, t.depth);
    }
#ifdef BCU_TAIL_COUNTERS
    if (walked > 0) {
        unsigned lane, sm;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        t.rec.lines = walked;
        t.rec.lane = static_cast<int>(lane);
        t.rec.sm = static_cast<int>(sm);
        t.rec.launch = static_cast<int>(optixGetLaunchIndex().x);
        t.rec.cycles[TS_TOTAL] = static_cast<unsigned long long>(clock64() - began);
        params.tail_record[optixGetLaunchIndex().x] = t.rec;
    }
#endif
    if (walked > 0) {
        atomicAdd(pool.count + PP_TAIL_PATHS, walked);
        atomicMax(pool.count + PP_TAIL_DEPTH, deepest);
        atomicMax(pool.count + PP_TAIL_MOST, walked);
        atomicMax(pool.count + PP_TAIL_LONGEST, static_cast<int>((clock64() - began) >> 10));
    }
}

extern "C" __global__ void __raygen__walk() {
#ifdef BCU_WALK_COUNTERS
    const long long begin = clock64();
    walk_line();
    LINE_COUNT(LR_CYCLES, static_cast<unsigned>(clock64() - begin));
    if (static_cast<int>(optixGetLaunchIndex().x) < params.lines.wave[W_STEP] - params.lines.wave[W_CAMERA]) {
        params.record[LR_COUNT * optixGetLaunchIndex().x + LR_MODE] = static_cast<unsigned>(LINE_LEAVE);
    }
#else
    walk_line();
#endif
}

// A piece of the skipped plane is not met (PieceTree::nearest skips the plane); a partly covering piece is met only where it covers the hit's point.
extern "C" __global__ void __anyhit__piece() {
    const int p = static_cast<int>(optixGetPrimitiveIndex());
    LINE_COUNT(LR_ANYHIT, 1);
    if (params.scene.gas_plane[p] == static_cast<int>(optixGetPayload_2())) {
        LINE_COUNT(LR_IGNORED, 1);
        optixIgnoreIntersection();
        return;
    }
    if (p >= params.scene.gas_partial_first) {
        LINE_COUNT(LR_PARTIAL, 1);
        const float3 point = optixGetWorldRayOrigin() + optixGetRayTmax() * optixGetWorldRayDirection();
        if (!piece_there(params.scene, params.scene.gas_row[p], point)) {
            optixIgnoreIntersection();
        }
    }
}

extern "C" __global__ void __closesthit__piece() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
}

extern "C" __global__ void __miss__none() {}
