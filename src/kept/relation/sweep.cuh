#pragma once
// The kept sweep: every live beam of a pass advances one cell visit a round, all
// rounds on the device. Beams carry their origin; each visit writes its triples,
// children and sums straight to that origin, in no fixed order. The interface
// below is shared by the generic kernels (sweep.cu) and the kind kernels.
#include "continuation.cuh"
#include "kept_survey.hpp"

namespace bolt::resident::sweep {
    // Routes are chosen on entry from the cell's structural flags; answer kinds
    // after the route's geometric query. Each kind owns one dense range a round.
    enum Kind {
        RouteOrdinary,   // geometric query of a plain cell
        RouteGlass,      // m.glass.ior > 0
        RouteMasked,     // m.mask.factor > 0
        RouteFog,        // v.fogs && v.fogs[cell].sigma > 0
        Pass,            // the beam leaves the cell by a face
        Ended,           // absorbed or one-sided end of the visit
        SurfaceUniform,  // patch.uniform && !patch.box
        SurfaceLaw,      // a directional law patch
        GlassEvent,      // an interface event in a glass cell
        Wrapped,         // any other visit: the full walker step
        Kinds
    };
    constexpr int routes = Pass;  // the kinds before Pass are routes

    // Beam flags. Home beams never enter the queue in this version: the roots
    // kernel traces them and releases the normalised departures.
    enum Flag : unsigned char { Leave = 1, Turned = 2, One = 4, Mixed = 8, Home = 16 };

    struct Range {
        int begin, end;
    };

    // Structure of arrays, indexed by the beam's slot in the round.
    struct Beams {
        Vec3 *d, *point;
        Colour* w;
        Vec2* st;
        std::uint64_t *key, *handle;
        Real* cut;
        int *cell, *face, *steps, *events, *shared, *in_face, *expected, *origin;
        unsigned char* flags;
        __device__ Packet get(int i) const {
            const auto f = flags[i];
            return {d[i],
                    point[i],
                    w[i],
                    st[i],
                    key[i],
                    handle[i],
                    cut[i],
                    cell[i],
                    face[i],
                    steps[i],
                    events[i],
                    bool(f & Leave),
                    bool(f & Turned),
                    bool(f & One),
                    bool(f & Mixed),
                    shared[i],
                    in_face[i]};
        }
        __device__ void put(int i, const Packet& p, int from, int check = -1, bool home = false) const {
            d[i] = p.d;
            point[i] = p.point;
            w[i] = p.w;
            st[i] = p.st;
            key[i] = p.key;
            handle[i] = p.handle;
            cut[i] = p.cut;
            cell[i] = p.cell;
            face[i] = p.face;
            steps[i] = p.steps;
            events[i] = p.events;
            shared[i] = p.shared;
            in_face[i] = p.in_face;
            expected[i] = check;
            origin[i] = from;
            flags[i] = (p.leave ? Leave : 0) | (p.turned ? Turned : 0) | (p.one ? One : 0) | (p.mixed ? Mixed : 0) |
                       (home ? Home : 0);
        }
    };

    // The route's geometric meeting, read by the kind kernels in place of the
    // answer slot. point is cell-local, as the answer returns it. patch and the
    // record lookup are found once by the route; record_piece < 0 when none.
    struct Meeting {
        int kind, bin, face, piece, side, patch, record_piece;
        Real distance;
        Vec2 st, record_st;
        Vec3 point, normal;
    };

    // Per origin of the pass. reason is the first failure (0 while alive); a
    // failed origin is redone on the host and all its output is dropped.
    struct OriginState {
        int reason, steps, dispatched, events, stops;
        Colour sample, absorbed, cut, unresolved, sink;
    };

    struct Chunk {
        int first, count, next;
    };

    // Device-held round state. n is the live count, next the count appended
    // for the following round; ranges index order[] for each kind.
    struct Round {
        static constexpr int bins = 1024;  // per kind: (cell, face) or (cell, piece) hash
        int parity, n, next, overflow, rounds, peak;
        int triples, chunks, events, stops, deferred;
        int resumed;  // tail slots restored directly to answer kinds this round
        unsigned long long fat_done, last_done;
        Range range[Kinds];
        int histogram[Kinds * bins];
    };

    // Passed by value to every kernel and identical in every round, so one
    // captured round body replays under the device loop.
    struct LawScratch;  // sweep_law.cuh: the law flat map's per-round records

    struct Sweep {
        View v;  // cells, geometry, map, cfg; v.shares is set in the final pass only
        Beams beams[2];
        Meeting* meet;  // by slot of the live buffer
        int* order;     // dense beam slots, grouped by kind and bin
        Round* round;
        OriginState* origins;
        int origin_count, capacity;
        bool trace_rounds = false;
        Entry* triples;   // tag group << 30 | receiver, in blocks linked by origin
        int triple_cap;
        Chunk* chunks;  // one block of an origin's triples: [first, first + count)
        int chunk_cap;
        int* head;  // per origin, its last block; -1 when none
        // Per live slot, the nearest piece of the cell's tree and its distance,
        // from a batched ray query before route_ordinary; null: the software tree.
        int* rt_piece = nullptr;
        Real* rt_t = nullptr;
        // Below this many live beams a round leaves the machine idle (live x 32
        // <= resident threads), and a warp takes each beam.
        int warp_below = 0;
        // The law flat map's records of the fat rounds (sweep_law.cuh).
        LawScratch* law = nullptr;
        // For a crossing the entry group occupies meet[i].record_piece until
        // the route replaces it with the resolved boundary piece.
        bool reuse_entry = false;
        bool pair_route = false;
        Event* events;  // pilot survey events
        int* event_origin;
        int event_cap;
        Stop* stops;  // mixed beams that leave a cell: the host continues them
        int* stop_origin;
        int stop_cap;
        __device__ const Beams& live() const { return beams[round->parity]; }
        __device__ const Beams& next() const { return beams[round->parity ^ 1]; }
    };

    // Launch shape of a kind kernel; a kind file may specialise it.
    template <Kind K> struct KindLaunch {
        static constexpr int block = 256;
        static constexpr int min_blocks = 1;
    };

    // The exclusive prefix of count over the active lanes, and the warp total.
    __device__ inline int warp_prefix(int count, int& total) {
        const unsigned mask = __activemask();
        const int lane = threadIdx.x & 31;
        int prefix = 0;
        total = 0;
        for (unsigned left = mask; left; left &= left - 1) {
            const int j = __ffs(left) - 1;
            const int x = __shfl_sync(mask, count, j);
            prefix += j < lane ? x : 0;
            total += x;
        }
        return prefix;
    }
    // One atomic per warp reserves count consecutive items for each lane.
    __device__ inline int warp_reserve(int* counter, int count) {
        const unsigned mask = __activemask();
        int total;
        const int prefix = warp_prefix(count, total);
        const int leader = __ffs(mask) - 1;
        int base = 0;
        if ((threadIdx.x & 31) == leader && total)
            base = atomicAdd(counter, total);
        return __shfl_sync(mask, base, leader) + prefix;
    }

    __device__ inline bool alive(const Sweep& s, int origin) {
        return !*(volatile int*)&s.origins[origin].reason;
    }
    __device__ inline void fail(const Sweep& s, int origin, int reason) {
        atomicCAS(&s.origins[origin].reason, 0, reason);
    }
    __device__ inline void add(Colour* target, Colour w) {
        atomicAdd(&target->x, w.x);
        atomicAdd(&target->y, w.y);
        atomicAdd(&target->z, w.z);
    }
    // Appends a child beam for the next round; overflow fails the origin.
    __device__ inline void push_child(const Sweep& s, const Packet& p, int origin) {
        const int slot = warp_reserve(&s.round->next, 1);
        if (slot >= s.capacity) {
            atomicExch(&s.round->overflow, 1);
            fail(s, origin, Space);
            return;
        }
        s.next().put(slot, p, origin);
    }
    // Reserves count consecutive triples of the origin and links them to it;
    // returns -1 (origin failed) on overflow.
    __device__ inline int reserve(const Sweep& s, int origin, int count) {
        const int first = warp_reserve(&s.round->triples, count);
        if (!count)
            return first;
        const int block = warp_reserve(&s.round->chunks, 1);
        if (first + count > s.triple_cap || block >= s.chunk_cap) {
            atomicExch(&s.round->overflow, 1);
            fail(s, origin, Space);
            return -1;
        }
        s.chunks[block] = {first, count, atomicExch(&s.head[origin], block)};
        return first;
    }
    __device__ inline void put_triple(const Sweep& s, int at, int origin, int group, int receiver, Colour w) {
        s.triples[at] = {unsigned(receiver) | unsigned(group) << 30, w};
    }
    // One triple. receiver must be below 2^30, as Walker::add requires.
    __device__ inline bool emit(const Sweep& s, int origin, int group, int receiver, Colour w) {
        if (unsigned(receiver) >= (1u << 30)) {
            fail(s, origin, Space);
            return false;
        }
        const int at = reserve(s, origin, 1);
        if (at < 0)
            return false;
        put_triple(s, at, origin, group, receiver, w);
        return true;
    }
    // A pilot survey event of the origin (v.shares == nullptr).
    __device__ inline bool event(const Sweep& s, int origin, const Event& e) {
        const int at = warp_reserve(&s.round->events, 1);
        if (at >= s.event_cap) {
            fail(s, origin, EventLimit);
            return false;
        }
        s.events[at] = e;
        s.event_origin[at] = origin;
        atomicAdd(&s.origins[origin].events, 1);
        return true;
    }
    __device__ inline bool stop(const Sweep& s, int origin, const Stop& x) {
        const int at = warp_reserve(&s.round->stops, 1);
        if (at >= s.stop_cap) {
            fail(s, origin, Space);
            return false;
        }
        s.stops[at] = x;
        s.stop_origin[at] = origin;
        atomicAdd(&s.origins[origin].stops, 1);
        return true;
    }

    // Kind kernel contract (template <Kind K> __global__ void
    // __launch_bounds__(KindLaunch<K>::block, KindLaunch<K>::min_blocks) kind(Sweep s)):
    //  - launched with a fixed grid of any size; grid-stride over s.round->range[K]:
    //    slot i = s.order[j]; Packet p = s.live().get(i); const Meeting& m = s.meet[i];
    //    origin o = s.live().origin[i];
    //  - skips beams whose origin is not alive; touches no other origin's state;
    //  - no per-lane stack or recursion, no answer slot in global memory, and no
    //    host-visible parameter that changes between rounds;
    //  - dispatches only on the cell's structural flags and the answer kind.
}  // namespace bolt::resident::sweep
