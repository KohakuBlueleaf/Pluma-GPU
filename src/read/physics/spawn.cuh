// The paths an event lets go on (reader.cpp Reader::run, the lines of an event's layout): a child path of the same pixel, drawn from a line of the event with its
// weight, key, roulette and cuts, and put in the pool. A smooth glass or a mirror has nothing but such branches, so the walk takes the first child
// it keeps as the line's own and goes on in one launch, a bounded number of times (smooth_pass). Compiles for the device; no trace call is made here.
#pragma once
#include "src/read/physics/cell.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/path.cuh"
#include "src/read/physics/read.cuh"
#include "src/read/physics/response.cuh"
#include "src/read/physics/sharp.cuh"

namespace bcu {

    constexpr std::uint64_t BRANCH_DRAW = 0xb407dc984c63fba2ULL;

    BCU_FN float largest(float3 c) { return fmaxf(c.x, fmaxf(c.y, c.z)); }

    // What the spawning of one event keeps: the line it is on (a pool packet's state) and the cell's frame. The tables of the step (lines, events, pool, split requests)
    // are the launch's own, referred to (not copied into every lane's frame): they outlive the spawning.
    struct Spawning {
        const Lines& lines;
        const Events& ev;
        const PathPool& pool;
        Placement placement;
        int q, cell, piece, events_after, flags;
        float3 world, along;  // the event's world point and the line's world direction
        const SplitRequests& split;
    };

    // A child path before it is put in the pool: what a Packet holds of the line it starts.
    struct Child {
        float3 direction, weight;
        std::uint64_t key;
        int flags, pushes;
        float share, hit_share, gain;
    };

    // The weight of a sharp child survives with the probability of the roulette (goes_on.hpp branch_survival), 1 where it is not thinned.
    BCU_FN float branch_survival(float weight, float gain, float target, float cut) {
        if (!(weight > cut && weight * gain < target)) {
            return 1.0f;
        }
        constexpr int bits = 24;
        const float bins = static_cast<float>(1u << bits);
        return fmaxf(1.0f, ceilf((weight * gain / target) * bins)) / bins;
    }

    // The line `index` of the event as a child path of the same pixel: its weight is the line's times the factor (a lattice's count) times the path's, its key the
    // event's mixed with the index; the roulette thins a branch of an event with several. False where the child is cut or does not survive.
    __device__ inline bool make_child(const SceneView& scene, const Spawning& sp, int index, bool thin, bool straight, bool of_lattice, float factor, float3 direction_local,
                               float3 line_weight, float hit_share, Child* out) {
        const int q = sp.q;
        const float4 pw = sp.lines.weight[q];
        const float3 weight = make3(factor * pw.x * line_weight.x, factor * pw.y * line_weight.y, factor * pw.z * line_weight.z);
        if (!(largest(weight) > 0.0f) || largest(weight) <= scene.walk_cut_weight) {
            return false;
        }
        const std::uint64_t key = mix64(sp.ev.key[q] ^ (KEY_LINE * static_cast<std::uint64_t>(index + 1)));
        float share = sp.lines.share[q], gain = sp.lines.branch_gain[q];
        if (thin) {
            const float prob = branch_survival(largest(weight), gain, scene.branch_target, scene.walk_cut_weight);
            if (prob < 1.0f) {
                if (keyed_uniform(sp.lines.stream[q], line_sample(sp.lines, q), key, BRANCH_DRAW) >= prob) {
                    return false;
                }
                gain /= prob;
                share /= prob;
            }
        }
        out->direction = straight ? sp.along : to_world_direction(sp.placement, direction_local);
        out->weight = weight;
        out->key = key;
        out->flags = (straight ? sp.flags : (sp.flags & ~(PF_CONNECTED | PF_MAPPED_TAKEN))) | (of_lattice ? PF_LATTICE_SPENT : 0);
        out->pushes = sp.lines.pushes[q];
        out->share = share;
        out->hit_share = hit_share >= 0.0f ? hit_share : (straight ? sp.lines.hit_share[q] : 1.0f);
        out->gain = gain;
        return true;
    }

    // The line i of the event's layout when it is a branch whose direction does not depend on numbers (a mirror's, a glass's, the straight pass), as a child: `rank` is
    // its place among the event's branches, `branches` their number.
    __device__ inline bool branch_child(const SceneView& scene, const Spawning& sp, const SharpEvent& e, int i, int rank, int branches, Child* out) {
        BranchDraw d;
        return branch_draw(e, i, &d) && make_child(scene, sp, rank, branches > 1, i == e.m.layout.straight_index, false, 1.0f, d.direction, d.weight, -1.0f, out);
    }

    // The path a child is (the state the line it starts carries).
    __device__ inline Packet child_packet(const Spawning& sp, const Child& c) {
        const int q = sp.q;
        Packet child{};
        child.origin = make_float4(sp.world.x, sp.world.y, sp.world.z, 0.0f);
        child.direction = make_float4(c.direction.x, c.direction.y, c.direction.z, 0.0f);
        child.weight = make_float4(c.weight.x, c.weight.y, c.weight.z, 0.0f);
        child.key = c.key;
        child.stream = sp.lines.stream[q];
        child.pixel = sp.lines.pixel[q];
        child.start_cell = sp.cell;
        child.start_piece = sp.piece;
        child.steps = sp.ev.steps[q];
        child.events = sp.events_after;
        child.chain = sp.ev.chain[q];
        child.flags = c.flags;
        child.pushes = c.pushes;
        child.share = c.share;
        child.hit_share = c.hit_share;
        child.branch_gain = c.gain;
        child.rep = sp.lines.rep[q];
        return child;
    }

    // A path of the pool.
    // A path goes on the stack of its class: a reader's line (PF_READER) never owes a lattice (device/spawn.cuh lattice_owed), any other can. While the walk of the last lines runs every path
    // goes on the first stack.
    __device__ inline void put_packet(const PathPool& pool, const Packet& child) {
        const bool owes = (child.flags & PF_READER) == 0 && pool.count[PP_SINGLE] == 0;
        const int at = atomicAdd(pool.count + (owes ? PP_TOP1 : PP_TOP), 1);
        if (at < pool.capacity) {
            pool.packet[owes ? pool.capacity - 1 - at : at] = child;
        } else {
            atomicAdd(pool.count + PP_DROPPED, 1);
        }
    }

    __device__ inline void put_child(const Spawning& sp, const Child& c) { put_packet(sp.pool, child_packet(sp, c)); }

    // The slot q takes the path p to walk: the line starts where the packet says (the steps' start kernel and the walk of the last lines both begin a path here).
    __device__ inline void start_line_from(const Lines& lines, int q, const Packet& p) {
        lines.origin[q] = p.origin;
        lines.direction[q] = p.direction;
        lines.weight[q] = p.weight;
        lines.start_cell[q] = p.start_cell;
        lines.start_piece[q] = p.start_piece;
        lines.mode[q] = LINE_LEAVE;
        lines.steps[q] = p.steps;
        lines.chain[q] = p.chain;
        lines.key[q] = p.key;
        lines.stream[q] = p.stream;
        lines.pixel[q] = p.pixel;
        lines.share[q] = p.share;
        lines.events[q] = p.events;
        lines.flags[q] = p.flags;
        lines.rep[q] = p.rep;
        lines.pushes[q] = p.pushes;
        lines.hit_share[q] = p.hit_share;
        lines.branch_gain[q] = p.branch_gain;
        lines.extra[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Where the children of an event go: the pool (the steps), or the stack of a thread of the walk of the last lines (programs/walk.cu).
    struct PoolSink {
        static constexpr bool DEFERS_SHELL = true;  // a lattice line's first crossing is decided by the rule's own kernel after the launch (device/shell.cuh)
        __device__ inline void put(const Spawning& sp, const Child& c) const { put_child(sp, c); }
#ifdef BCU_TAIL_COUNTERS
        __device__ inline void note(int, long long) const {}
        __device__ inline void trace() const {}
        __device__ inline void at_pass(int) const {}
#endif
    };

    // The line `index` of the event as a child path (make_child), given to the sink.
    template <class Sink>
    __device__ inline void push_child_to(const Sink& sink, const SceneView& scene, const Spawning& sp, int index, bool thin, bool straight, bool of_lattice, float factor, float3 direction_local,
                                         float3 line_weight, float hit_share = -1.0f) {
        Child c;
        if (make_child(scene, sp, index, thin, straight, of_lattice, factor, direction_local, line_weight, hit_share, &c)) {
            sink.put(sp, c);
        }
    }

    // The line `index` of the event as a child path of the pool (make_child, put_child).
    __device__ inline void push_child(const SceneView& scene, const Spawning& sp, int index, bool thin, bool straight, bool of_lattice, float factor, float3 direction_local,
                               float3 line_weight, float hit_share = -1.0f) {
        push_child_to(PoolSink{}, scene, sp, index, thin, straight, of_lattice, factor, direction_local, line_weight, hit_share);
    }

    // The spawning of the event of the slot q, the line it is on and its frame.
    __device__ inline Spawning spawning_of(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, const SplitRequests& split, int q) {
        const int cell = ev.cell[q];
        const float4 w4 = ev.world[q], d4 = lines.direction[q];
        return Spawning{lines, ev, pool, load_placement(scene, cell), q, cell, ev.piece[q], lines.events[q] + 1, lines.flags[q], make3(w4.x, w4.y, w4.z), make3(d4.x, d4.y, d4.z), split};
    }

    // Whether the event of the slot q owes the lattice of its field law's lines (before its readiness is known): the pool keeps the places of its lines until then.
    __device__ inline bool lattice_owed(const SceneView& scene, const Lines& lines, const Events& ev, int q) {
        if (scene.reader_push <= 0 || (lines.flags[q] & PF_READER) != 0 || ev.kind[q] != KIND_EVENT) {
            return false;
        }
        const int cell = ev.cell[q];
        const int kind = sharp_kind(scene, scene.piece_mat[scene.piece_first[cell] + ev.piece[q]]);
        return (kind == SK_LAMBERT || kind == SK_ROUGH) && lines.events[q] + 1 < scene.max_events && ev.steps[q] < scene.max_steps_option;
    }

    // What both parts of an event's spawn start from: the line it is on, its surface, the lobes' mask (read from the event) and the law.
    struct SpawnEvent {
        Spawning sp;
        SharpEvent e;
        RoughPrepared law;
        int mask;
    };

    // The surface, the lobes' mask and the law of the event of the spawning `sp`, written where the caller says (a warp's shared memory, not a frame).
    __device__ inline void spawn_event_into(const SceneView& scene, const Spawning& sp, SharpEvent* out, RoughPrepared* law, int* mask, bool make_law = true) {
        const int q = sp.q;
        const float4 p4 = sp.ev.point[q];
        const float3 direction = to_local_direction(sp.placement, sp.along);
        const float3 base = event_base_colour(scene, sp.cell, sp.piece, sp.world);
        *out = sharp_event(scene, sp.cell, sp.piece, sp.ev.back[q] != 0, make3(p4.x, p4.y, p4.z), sp.world, direction, base, sp.ev.length[q]);
        *mask = (out->kind == SK_ROUGH || out->layout.coat) ? sp.ev.rough[q] : 0;
        if (make_law) {
            *law = rough_prepare(scene, out->m.metallic, out->m.roughness, out->m.base, out->m.law, -1.0f * out->m.along);
        }
    }

    __device__ inline SpawnEvent spawn_event(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, const SplitRequests& split, int q) {
        SpawnEvent s{spawning_of(scene, lines, ev, pool, split, q), {}, {}, 0};
        spawn_event_into(scene, s.sp, &s.e, &s.law, &s.mask);
        return s;
    }

    // Whether the event of the slot q gives nothing but branches and owes nothing besides: a smooth glass or a mirror that does not shine (no lamp connection, no
    // lattice, no row to read: the picture's value of the slot would be zero) and lets lines go on.
    __device__ inline bool smooth_event(const SceneView& scene, const Lines& lines, const Events& ev, int q) {
        if (ev.kind[q] != KIND_EVENT) {
            return false;
        }
        const int cell = ev.cell[q], material = scene.piece_mat[scene.piece_first[cell] + ev.piece[q]];
        const float* mf = scene.material_f + material_col::F * material + material_col::EMITTED;
        return smooth_material(scene, material) && !(mf[0] > 0.0f || mf[1] > 0.0f || mf[2] > 0.0f) && lines.events[q] + 1 < scene.max_events && ev.steps[q] < scene.max_steps_option;
    }

    // The branches of a smooth event as children in the order of their lines: `put` takes each. (The spawn of the step and the walk of the last lines both draw them here.)
    template <class F>
    __device__ inline void smooth_children(const SceneView& scene, const Spawning& sp, F&& put) {
        const SharpEvent e = sharp_event(scene, sp.cell, sp.piece, sp.ev.back[sp.q] != 0, make3(sp.ev.point[sp.q].x, sp.ev.point[sp.q].y, sp.ev.point[sp.q].z), sp.world,
                                         to_local_direction(sp.placement, sp.along), event_base_colour(scene, sp.cell, sp.piece, sp.world), sp.ev.length[sp.q]);
        const int n = e.m.layout.n;
        for (int i = 0; i < n; ++i) {
            Child c;
            if (branch_child(scene, sp, e, i, i, n, &c)) {
                put(c);
            }
        }
    }

    // The normals of the smooth event of the slot q, in the world: the side's and the law's (the counting build's record of the long lines).
    __device__ inline void smooth_normals(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, int q, float3* side, float3* law) {
        const SplitRequests none{};
        const Spawning sp = spawning_of(scene, lines, ev, pool, none, q);
        const SharpEvent e = sharp_event(scene, sp.cell, sp.piece, sp.ev.back[sp.q] != 0, make3(sp.ev.point[sp.q].x, sp.ev.point[sp.q].y, sp.ev.point[sp.q].z), sp.world,
                                         to_local_direction(sp.placement, sp.along), event_base_colour(scene, sp.cell, sp.piece, sp.world), sp.ev.length[sp.q]);
        *side = to_world_direction(sp.placement, e.m.side.m);
        *law = to_world_direction(sp.placement, e.m.law.m);
    }

    // The walk goes on past the event of the slot q when it is smooth: the first child it keeps is the line's own (the slot takes its state, as the
    // start of a path from the pool would), any other goes to the pool. False: the line ends here with this event (it is smooth and gives no child, or is not smooth).
    // `info` (where given): the children the event gave when the line went on, -1 where the event is not smooth, -2 where the step's passes were used up, -3 where it gave none.
    template <class Sink = PoolSink>
    __device__ inline bool smooth_pass(const SceneView& scene, const Lines& lines, const Events& ev, const PathPool& pool, int q, int* info = nullptr, const Sink& sink = Sink{}) {
        if (info != nullptr) {
            *info = -1;
        }
        if (!smooth_event(scene, lines, ev, q)) {
            return false;
        }
        if (info != nullptr) {
            *info = -2;
        }
        // The room: a pass puts one path at most (a glass's second branch, a mirror's none), and the step may take as many passes as take_kernel left places for (the places its
        // lines may give and owe are kept free): a line past the limit stays as the smooth event it is and is spawned as any other.
        if (atomicAdd(pool.count + PP_PASS_USED, 1) >= pool.count[PP_PASS_LIMIT]) {
            return false;
        }
        const SplitRequests none{};
        const Spawning sp = spawning_of(scene, lines, ev, pool, none, q);
        Child own{};
        bool have = false;
        int children = 0;
        smooth_children(scene, sp, [&](const Child& c) {
            ++children;
            if (!have) {
                own = c;
                have = true;
            } else {
                sink.put(sp, c);
            }
        });
        if (!have) {
            if (info != nullptr) {
                *info = -3;
            }
            return false;
        }
        if (info != nullptr) {
            *info = children;
        }
        lines.origin[q] = make_float4(sp.world.x, sp.world.y, sp.world.z, 0.0f);
        lines.direction[q] = make_float4(own.direction.x, own.direction.y, own.direction.z, 0.0f);
        lines.weight[q] = make_float4(own.weight.x, own.weight.y, own.weight.z, 0.0f);
        lines.start_cell[q] = sp.cell;
        lines.start_piece[q] = sp.piece;
        lines.steps[q] = ev.steps[q];
        lines.chain[q] = ev.chain[q];
        lines.key[q] = own.key;
        lines.share[q] = own.share;
        lines.events[q] = sp.events_after;
        lines.flags[q] = own.flags;
        lines.pushes[q] = own.pushes;
        lines.hit_share[q] = own.hit_share;
        lines.branch_gain[q] = own.gain;
        atomicAdd(pool.count + PP_PASSED, 1);
        return true;
    }

}  // namespace bcu
