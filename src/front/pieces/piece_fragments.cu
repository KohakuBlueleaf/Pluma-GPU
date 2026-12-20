// Each item's share of its part's open support, divided by contact class and cut by the faces' lines: convex fragments,
// no item waiting for another.
#include "../device_memory.hpp"
#include "piece_geometry.cuh"

namespace bolt::device_pieces {

    namespace {

        __device__ void emit(const PieceArrays& a, int item, int label, unsigned bits, int seq, const V2* p, int n) {
            const int k = atomicAdd(a.made, 1), at = atomicAdd(&a.count->corners, n);
            if (k >= a.fragment_room || at + n > a.corner_room) {
                refuse(a, k >= a.fragment_room ? FULL_FRAGMENTS : FULL_CORNERS);
                return;
            }
            for (int i = 0; i < n; ++i) {
                a.corners[at + i] = p[i];
            }
            V2 lo, hi;
            bounds(p, n, lo, hi);
            a.fragments[k] = {item, label, seq, n, at, -1, bits, 0, lo, hi};
        }
        // The fragment as its part's class's: its area and box.
        __device__ void add_to_class(const PieceArrays& a, int part, int label, const V2* p, int n, Real area) {
            const int k = 4 * part + label;
            atomicAdd(a.class_area + k, area);
            V2 lo, hi;
            bounds(p, n, lo, hi);
            atomicMin(a.class_box + 4 * k, ordered(lo.x));
            atomicMin(a.class_box + 4 * k + 1, ordered(lo.y));
            atomicMax(a.class_box + 4 * k + 2, ordered(hi.x));
            atomicMax(a.class_box + 4 * k + 3, ordered(hi.y));
        }

        // Gives `take` each polygon of the share of item t (the part's region within it), its place in the slot and
        // its area.
        template <class Take> __device__ void each_share(const PieceArrays& a, const Item& item, Take take) {
            V2 lo, hi, one[ROOM], two[ROOM];
            bounds(item.v, item.n, lo, hi);
            const int from = a.slot_first[item.slot], end = region_end(a, item.slot);
            for (int k = from; k < end; ++k) {
                const int r = source_at(a, k);
                if (!overlap(lo, hi, a.lo[r], a.hi[r])) {
                    continue;
                }
                int n = a.sources[r].count;
                const V2* p = inside(a, a.placed + a.sources[r].vertex, &n, item.v, item.n, one, two);
                const Real area = signed_area(p, n);
                if (area > 0) {
                    take(p, n, k - from, area);
                }
            }
        }
        // Pair k of an item and a source of its grid cell, where their boxes meet: each polygon the share and the
        // source have in common given to `take`, with the share's place and area.
        template <class Take> __device__ void each_common(const PieceArrays& a, int t, int k, Take take) {
            const Item& item = a.items[t];
            const int q = source_at(a, region_end(a, item.slot) + k - a.meeting_first[t]);
            V2 lo, hi;
            bounds(item.v, item.n, lo, hi);
            if (!overlap(lo, hi, a.lo[q], a.hi[q])) {
                return;
            }
            each_share(a, item, [&](const V2* share, int n, int place, Real area) {
                V2 one[ROOM], two[ROOM];
                const V2* poly = a.placed + a.sources[q].vertex;
                const V2* in = inside(a, share, &n, poly, a.sources[q].count, one, two);
                const Real common = signed_area(in, n);
                if (common > a.convex_touch_overlap * least(area, magnitude(signed_area(poly, a.sources[q].count)))) {
                    take(in, n, place, common, a.sources[q].kind);
                }
            });
        }

        __global__ void cover_areas_kernel(PieceArrays a) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k < a.meeting_count) {
                const int t = holder(a.meeting_first, a.item_count, k);
                each_common(a, t, k, [&](const V2*, int, int, Real area, int kind) {
                    atomicAdd(a.covered + 3 * t + kind - BLOCKED, area);
                });
            }
        }
        // The items divided are numbered by their place in the work list, kept in `divided` (-1: not divided).
        __global__ void list_covers_kernel(PieceArrays a) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k >= a.meeting_count) {
                return;
            }
            const int t = holder(a.meeting_first, a.item_count, k);
            if (a.divided[t] < 0) {
                return;
            }
            const int shares = region_end(a, a.items[t].slot) - a.slot_first[a.items[t].slot];
            each_common(a, t, k, [&](const V2* p, int n, int place, Real, int kind) {
                const int seq = (k - a.meeting_first[t]) * shares + place;
                if (seq >= (1 << SEQ_BITS)) {
                    refuse(a, REFUSED_KEY);
                }
                emit(a, a.divided[t], kind - BLOCKED, 0, seq, p, n);
            });
        }

        // An item whose share lies within one contact class and outside the blocked set is written as it is; one none
        // of whose share is open is left out; the rest are listed.
        __global__ void cover_kernel(PieceArrays a) {
            const int rank = blockIdx.x * THREADS + threadIdx.x;
            if (rank >= a.item_count || rank >= a.count->items) {
                return;
            }
            const int t = a.work[rank];
            const Item& item = a.items[t];
            a.divided[t] = -1;
            const Real* covered = a.covered + 3 * t;
            Real open = 0;
            const bool met = covered[0] > 0 || covered[1] > 0 || covered[2] > 0;
            if (met) {
                each_share(a, item, [&](const V2*, int, int, Real area) { open += area; });
            }
            // Less than a piece may be.
            const Real none = item.floor / a.parts[item.part].scale_a;
            if (covered[0] > none && covered[0] >= open - none) {
                return;
            }
            int label = 0;
            bool whole = covered[0] <= none;
            for (int side = 0; side < 2; ++side) {
                const Real in = covered[side + 1];
                if (in > none) {
                    whole = whole && in >= open - none;
                    label |= 1 << side;
                }
            }
            if (!whole) {
                a.divided[t] = rank;
                return;
            }
            each_share(a, item, [&](const V2* p, int n, int place, Real area) {
                add_to_class(a, item.part, label, p, n, area);
                emit(a, rank, label, 0, place, p, n);
            });
        }

        // The sorted covers of the item cover i is of.
        __device__ void item_covers(const PieceArrays& a, int i, int* first, int* end) {
            constexpr int ITEM_SHIFT = SEQ_BITS + CUT_BITS + LABEL_BITS;
            const unsigned long long item = a.cover_keys[i] >> ITEM_SHIFT;
            for (int side = 0; side < 2; ++side) {
                int lo = side == 0 ? 0 : i + 1, hi = side == 0 ? i : a.cover_count;
                while (lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    const unsigned long long at = a.cover_keys[mid] >> ITEM_SHIFT;
                    if (side == 0 ? at >= item : at > item) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                *(side == 0 ? first : end) = lo;
            }
        }
        // An edge is shared with another cover: the two edges one, run the other way.
        __global__ void mark_shared_kernel(PieceArrays a) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= a.cover_count) {
                return;
            }
            Fragment& f = a.covers[a.cover_order[i]];
            if (f.n == 0) {
                return;
            }
            int first = 0, end = 0;
            item_covers(a, i, &first, &end);
            const V2* p = a.corners + f.at;
            unsigned shared = 0;
            for (int k = first; k < end; ++k) {
                const Fragment& g = a.covers[a.cover_order[k]];
                if (k == i || g.n == 0 || !overlap(f.lo, f.hi, g.lo, g.hi)) {
                    continue;
                }
                const V2* q = a.corners + g.at;
                for (int e = 0; e < f.n * g.n; ++e) {
                    const int m = e / g.n;
                    const V2 u = p[m], v = p[m + 1 == f.n ? 0 : m + 1], d = v - u;
                    const V2 w0 = q[e % g.n] - v, w1 = q[e % g.n + 1 == g.n ? 0 : e % g.n + 1] - u;
                    const Real near = a.component_edge * a.component_edge * dot(d, d);
                    shared |= dot(w0, w0) <= near && dot(w1, w1) <= near ? 1u << m : 0u;
                }
            }
            f.bits = shared;
        }

        // The first cover of each item lists the item's tiles, each with every polygon of the region that may meet it.
        __global__ void list_tiles_kernel(PieceArrays a) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= a.cover_count) {
                return;
            }
            constexpr int ITEM_SHIFT = SEQ_BITS + CUT_BITS + LABEL_BITS;
            const unsigned long long item = a.cover_keys[i] >> ITEM_SHIFT;
            if (i > 0 && a.cover_keys[i - 1] >> ITEM_SHIFT == item) {
                return;
            }
            int lo = 0, first = 0;
            item_covers(a, i, &first, &lo);
            int covers = 0;
            for (int k = i; k < lo; ++k) {
                covers += a.covers[a.cover_order[k]].n > 0 ? 1 : 0;
            }
            int wide = 1;
            while (wide < TILES_WIDE && TILE_COVERS * (wide + 1) * (wide + 1) <= covers) {
                ++wide;
            }
            const Item& of = a.items[a.work[item]];
            V2 least_corner, most_corner;
            bounds(of.v, of.n, least_corner, most_corner);
            for (int k = a.slot_first[of.slot], stop = region_end(a, of.slot); k < stop; ++k) {
                const int r = source_at(a, k);
                if (!overlap(least_corner, most_corner, a.lo[r], a.hi[r])) {
                    continue;
                }
                const int at = atomicAdd(&a.count->tiles, wide * wide);
                if (at + wide * wide > a.tile_room) {
                    refuse(a, FULL_TILES);
                    return;
                }
                for (int t = 0; t < wide * wide; ++t) {
                    a.tiles[at + t] = {static_cast<int>(item), i, lo, wide, t % wide, t / wide, r};
                }
            }
        }
        // The polygon's part within a tile of the item's box.
        __device__ int tiled(const PieceArrays& a, const Item& item, const Tile& t, V2* p, int n, V2* spare) {
            if (t.wide == 1) {
                return n;
            }
            V2 lo, hi;
            bounds(item.v, item.n, lo, hi);
            const V2 step = (Real(1) / static_cast<Real>(t.wide)) * (hi - lo);
            bool over = false;
            for (int side = 0; side < 4 && n > 0; ++side) {
                const int line = side < 2 ? t.u + side : t.v + side - 2;
                if (line == 0 || line == t.wide) {
                    continue;
                }
                const Real turn = side % 2 == 0 ? Real(1) : Real(-1), at = static_cast<Real>(line);
                const HalfPlane h = side < 2 ? HalfPlane{{turn, 0}, {lo.x + at * step.x, lo.y}}
                                             : HalfPlane{{0, turn}, {lo.x, lo.y + at * step.y}};
                n = clip(p, n, h, false, spare, ROOM, a.polygon_vertex_merge, &over);
                for (int k = 0; k < n; ++k) {
                    p[k] = spare[k];
                }
            }
            if (over) {
                refuse(a, REFUSED_ROOM);
            }
            return n;
        }

        // Whether p lies beyond edge i of q but for a strip so wide.
        __device__ __forceinline__ bool beyond(const V2* p, int np, const V2* q, int nq, int i, Real strip) {
            const V2 u = q[i], d = q[i + 1 == nq ? 0 : i + 1] - u;
            const Real most_inside = strip * sqrtf(dot(d, d));
            for (int k = 0; k < np; ++k) {
                if (cross(d, p[k] - u) > most_inside) {
                    return false;
                }
            }
            return true;
        }
        // A fragment's place within its item, by the mean of its corners.
        __device__ int place_in(const Item& item, const V2* p, int n) {
            V2 lo, hi, at{0, 0};
            bounds(item.v, item.n, lo, hi);
            for (int i = 0; i < n; ++i) {
                at = at + p[i];
            }
            constexpr int SIDE = 1 << (SEQ_BITS / 2);
            const Real x = (at.x / static_cast<Real>(n) - lo.x) / (hi.x - lo.x),
                       y = (at.y / static_cast<Real>(n) - lo.y) / (hi.y - lo.y);
            return most_of(0, least_of(SIDE - 1, static_cast<int>(y * SIDE))) * SIDE +
                   most_of(0, least_of(SIDE - 1, static_cast<int>(x * SIDE)));
        }

        // Each tile's share divided by the covers it meets, one after another (minus_convex): what is inside a blocked
        // one left out, what is inside a footprint marked with its side. A warp holds its fragments together; a lane
        // has one in hand, at one of the steps below, and the warp makes the step most of its lanes are at.
        enum Step { NONE, START, SEEK, APART, COMMON, CUT, WRITE, STEPS };
        // The fragments of a warp waiting for a lane, and the places free.
        struct Pool {
            unsigned char ready[POOL], spare[POOL];
        };
        __global__ void split_kernel(PieceArrays a, int first_lanes) {
            __shared__ Pool pools[THREADS / 32];
            Pool& pool = pools[threadIdx.x / 32];
            const int lane = threadIdx.x % 32;
            const unsigned before = (1U << lane) - 1;
            Held* held = a.held + static_cast<std::size_t>(POOL) * (blockIdx.x * (THREADS / 32) + threadIdx.x / 32);
            for (int k = lane; k < POOL; k += 32) {
                pool.spare[k] = static_cast<unsigned char>(k);
            }
            __syncwarp();
            int ready = 0, spare = POOL, step = NONE, mine = 0, edge = 0, count = 0;
            int lanes = first_lanes;
            bool all = false, fresh = false, over = false;
            Real area = 0, strip = 0;
            V2 lo{0, 0}, hi{0, 0}, one[ROOM], two[ROOM];
            for (;;) {
                // The step to make.
                const unsigned none = __ballot_sync(~0U, step == NONE);
                const int takes = ready > 0 ? least_of(ready, __popc(none)) : all ? 0 : least_of(lanes, __popc(none));
                int now = NONE, most_lanes = 0;
                if (takes < 16) {
                    for (int k = START; k < STEPS; ++k) {
                        int at = __popc(__ballot_sync(~0U, step == k));
                        at = k == CUT ? least_of(at, spare) : at;
                        if (at > most_lanes) {
                            most_lanes = at;
                            now = k;
                        }
                    }
                }
                if (now == NONE || takes > most_lanes) {
                    if (takes == 0) {
                        if (none != ~0U) {
                            refuse(a, REFUSED_STACK);
                        }
                        break;
                    }
                    const int k = __popc(none & before);
                    const bool takes_one = step == NONE && k < takes;
                    if (ready > 0) {
                        if (takes_one) {
                            mine = pool.ready[ready - 1 - k];
                            fresh = false;
                            step = START;
                        }
                        ready -= takes;
                    } else {
                        int at = lane == 0 ? atomicAdd(&a.count->taken, takes) : 0;
                        at = __shfl_sync(~0U, at, 0);
                        const int got = most_of(0, least_of(takes, a.tile_count - at));
                        if (takes_one && k < got) {
                            mine = pool.spare[spare - 1 - k];
                            held[mine].tile = at + k;
                            fresh = true;
                            step = START;
                        }
                        spare -= got;
                        all = at + takes >= a.tile_count;
                        lanes = 32;
                    }
                    __syncwarp();
                    continue;
                }
                bool gone = false, adds = false;
                int out = 0;
                const unsigned at_it = __ballot_sync(~0U, step == now);
                const bool makes = step == now && (now != CUT || __popc(at_it & before) < spare);
                if (makes) {
                    Held& h = held[mine];
                    const Tile& t = a.tiles[h.tile];
                    switch (now) {
                        case START: {
                            // The region's polygon within the item and the tile, or a fragment as it is.
                            if (fresh) {
                                const Item& item = a.items[a.work[t.item]];
                                int n = a.sources[t.source].count;
                                const V2* p =
                                    inside(a, a.placed + a.sources[t.source].vertex, &n, item.v, item.n, one, two);
                                for (int i = 0; i < n; ++i) {
                                    h.v[i] = p[i];
                                }
                                h.n = n > 0 ? tiled(a, item, t, h.v, n, one) : 0;
                                h.next = t.first;
                                h.label = 0;
                                fresh = false;
                            }
                            area = signed_area(h.v, h.n);
                            gone = !(area > 0);
                            if (!gone) {
                                bounds(h.v, h.n, lo, hi);
                                step = SEEK;
                            }
                            break;
                        }
                        case SEEK:
                            // The next cover whose box meets the fragment's.
                            for (int k = 0; k < 8 && step == SEEK; ++k) {
                                if (h.next >= t.end) {
                                    step = WRITE;
                                    break;
                                }
                                const Fragment& q = a.covers[a.cover_order[h.next]];
                                if (q.n == 0 || (q.label >= 1 && ((h.label >> (q.label - 1)) & 1)) ||
                                    !overlap(lo, hi, q.lo, q.hi)) {
                                    ++h.next;
                                    continue;
                                }
                                // Less in common than a touch where one lies beyond an edge of the other but for a
                                // strip.
                                strip = a.convex_touch_overlap *
                                        least(area, magnitude(signed_area(a.corners + q.at, q.n))) /
                                        (hi.x - lo.x + hi.y - lo.y);
                                edge = 0;
                                step = APART;
                            }
                            break;
                        case APART: {
                            const Fragment& q = a.covers[a.cover_order[h.next]];
                            const V2* poly = a.corners + q.at;
                            const int nq = q.n;
                            for (int k = 0; k < 3 && step == APART; ++k, ++edge) {
                                if (edge < nq ? beyond(h.v, h.n, poly, nq, edge, strip)
                                              : beyond(poly, nq, h.v, h.n, edge - nq, strip)) {
                                    ++h.next;
                                    step = SEEK;
                                } else if (edge + 1 == nq + h.n) {
                                    step = COMMON;
                                }
                            }
                            if (step == COMMON) {
                                edge = 0;
                                count = h.n;
                                for (int i = 0; i < h.n; ++i) {
                                    one[i] = h.v[i];
                                }
                            }
                            break;
                        }
                        case COMMON: {
                            // What the two have in common, an edge at a time.
                            const Fragment& q = a.covers[a.cover_order[h.next]];
                            const V2* poly = a.corners + q.at;
                            count = clip(one, count, left_of(poly[edge], poly[edge + 1 == q.n ? 0 : edge + 1]), false,
                                         two, ROOM, a.polygon_vertex_merge, &over);
                            for (int i = 0; i < count; ++i) {
                                one[i] = two[i];
                            }
                            if (count == 0) {
                                ++h.next;
                                step = SEEK;
                            } else if (++edge == q.n) {
                                if (signed_area(one, count) >
                                    a.convex_touch_overlap * least(area, magnitude(signed_area(poly, q.n)))) {
                                    h.edges = q.n == 32 ? ~0U : (1U << q.n) - 1;
                                    step = CUT;
                                } else {
                                    ++h.next;
                                    step = SEEK;
                                }
                            }
                            break;
                        }
                        case CUT: {
                            // Cut by one more of the cover's edges: those shared with another cover first, as their
                            // lines part the covers and the outline's run through them.
                            const Fragment& q = a.covers[a.cover_order[h.next]];
                            const V2* poly = a.corners + q.at;
                            const int e = __ffs((h.edges & q.bits) != 0 ? h.edges & q.bits : h.edges) - 1;
                            const HalfPlane side = left_of(poly[e], poly[e + 1 == q.n ? 0 : e + 1]);
                            out = clip(h.v, h.n, side, true, one, ROOM, a.polygon_vertex_merge, &over);
                            h.n = clip(h.v, h.n, side, false, two, ROOM, a.polygon_vertex_merge, &over);
                            for (int i = 0; i < h.n; ++i) {
                                h.v[i] = two[i];
                            }
                            h.edges &= ~(1U << e);
                            adds = signed_area(one, out) > 0;
                            if (h.edges == 0 || h.n == 0) {
                                // What is left is inside the polygon.
                                gone = q.label < 1 || h.n == 0;
                                if (!gone) {
                                    h.label |= 1 << (q.label - 1);
                                    step = START;
                                }
                            }
                            break;
                        }
                        default: {
                            const Item& item = a.items[a.work[t.item]];
                            add_to_class(a, item.part, h.label, h.v, h.n, area);
                            emit(a, t.item, h.label, 0, place_in(item, h.v, h.n), h.v, h.n);
                            gone = true;
                        }
                    }
                }
                if (now == CUT) {
                    const unsigned added = __ballot_sync(~0U, adds);
                    if (adds) {
                        const int k = __popc(added & before), to = pool.spare[spare - 1 - k];
                        const Held& h = held[mine];
                        Held& o = held[to];
                        o.n = out;
                        // A fragment that met its cover's end has not gone on to the next one yet.
                        o.next = h.next + 1;
                        o.label =
                            step == START ? h.label & ~(1 << (a.covers[a.cover_order[h.next]].label - 1)) : h.label;
                        o.tile = h.tile;
                        for (int i = 0; i < out; ++i) {
                            o.v[i] = one[i];
                        }
                        pool.ready[ready + k] = static_cast<unsigned char>(to);
                    }
                    if (makes && step == START) {
                        ++held[mine].next;
                    }
                    ready += __popc(added);
                    spare -= __popc(added);
                    __syncwarp();
                }
                const unsigned left = __ballot_sync(~0U, gone);
                if (gone) {
                    pool.spare[spare + __popc(left & before)] = static_cast<unsigned char>(mine);
                    step = NONE;
                }
                spare += __popc(left);
                __syncwarp();
            }
            if (over) {
                refuse(a, REFUSED_ROOM);
            }
        }

        // The length of the segment ab inside a convex polygon (Cyrus-Beck).
        __device__ Real length_inside(V2 a, V2 b, const V2* p, int n) {
            Real t0 = 0, t1 = 1;
            const V2 d = b - a;
            for (int i = 0; i < n; ++i) {
                const V2 v = p[i], w = p[i + 1 == n ? 0 : i + 1];
                const V2 m{-(w.y - v.y), w.x - v.x};
                const Real nd = dot(m, d), na = dot(m, a - v);
                if (nd == 0) {
                    if (na < 0) {
                        return 0;
                    }
                    continue;
                }
                const Real t = -na / nd;
                if (nd > 0) {
                    t0 = most(t0, t);
                } else {
                    t1 = least(t1, t);
                }
            }
            return most(0, t1 - t0) * sqrtf(dot(d, d));
        }
        // carried_cut: a line of face `from` in face `to`'s (s, t).
        __device__ CutLine carried_line(const CutLine& l, const PlaneFace& from, const PlaneFace& to) {
            const V2 t{-l.n.y, l.n.x};
            const V2 p1 = coords(to, point(from, l.q)), p2 = coords(to, point(from, l.q + t)),
                     in = coords(to, point(from, l.q + l.n));
            V2 n{-(p2.y - p1.y), p2.x - p1.x};
            if (dot(n, in - p1) < 0) {
                n = Real(-1) * n;
            }
            return {(1 / sqrtf(dot(n, n))) * n, p1, coords(to, point(from, l.a)), coords(to, point(from, l.b))};
        }

        // The lines of the item's faces that meet its grid cells, each in face a's (s, t) and with its number given to
        // `take`, while it returns true.
        template <class Take> __device__ void meeting_lines(const PieceArrays& a, const Item& item, Take take) {
            const PartIn& p = a.parts[item.part];
            const PlaneFace& fa = a.faces[p.a];
            const int own = fa.cuts, all = own + (p.b >= 0 ? a.faces[p.b].cuts : 0);
            if (all == 0) {
                return;
            }
            V2 square[4], other[4], lo, hi;
            grid_square(fa, item.iu, item.iv, square);
            const Real reach = a.cut_meets_leaf * most(square[2].x - square[0].x, square[2].y - square[0].y);
            Real other_reach = 0;
            if (p.b >= 0) {
                carried_square(a.faces[p.b], fa, item.ou, item.ov, other);
                bounds(other, 4, lo, hi);
                other_reach = a.cut_meets_leaf * most(hi.x - lo.x, hi.y - lo.y);
            }
            int seen = 0;
            for (int l = 0; l < all; ++l) {
                const CutLine line =
                    l < own ? a.cuts[fa.cut + l] : carried_line(a.cuts[a.faces[p.b].cut + l - own], a.faces[p.b], fa);
                if ((l < own ? length_inside(line.a, line.b, square, 4) > reach
                             : length_inside(line.a, line.b, other, 4) > other_reach) &&
                    !take(line, seen++)) {
                    return;
                }
            }
        }
        __global__ void list_cuts_kernel(PieceArrays a, int count) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t >= count) {
                return;
            }
            meeting_lines(a, a.items[a.work[a.fragments[t].item]], [&](const CutLine&, int) {
                a.cut_list[atomicAdd(&a.count->cut, 1)] = t;
                return false;
            });
        }

        // A thread a fragment some line meets: cut by each in turn, one side in its place, the others added.
        __global__ void cut_kernel(PieceArrays a, int count) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t >= count) {
                return;
            }
            Fragment& f = a.fragments[a.cut_list[t]];
            Held* held = a.held + static_cast<std::size_t>(STACK) * t;
            V2 one[ROOM], plus[ROOM];
            int top = 1;
            held[0].n = f.n;
            held[0].label = 0;
            for (int i = 0; i < f.n; ++i) {
                held[0].v[i] = a.corners[f.at + i];
            }
            bool over = false;
            // Every line in turn cuts all that is held.
            meeting_lines(a, a.items[a.work[f.item]], [&](const CutLine& line, int seen) {
                if (seen >= CUT_BITS) {
                    refuse(a, REFUSED_KEY);
                    top = 0;
                    return false;
                }
                const HalfPlane h{line.n, line.q};
                for (int k = top - 1; k >= 0; --k) {
                    Held& c = held[k];
                    const int m = clip(c.v, c.n, h, true, one, ROOM, a.polygon_vertex_merge, &over);
                    if (!(signed_area(one, m) > 0)) {
                        continue;
                    }
                    const int n = clip(c.v, c.n, h, false, plus, ROOM, a.polygon_vertex_merge, &over);
                    const bool both = signed_area(plus, n) > 0;
                    if (both && top == STACK) {
                        refuse(a, REFUSED_STACK);
                        top = 0;
                        return false;
                    }
                    Held& o = both ? held[top++] : c;
                    o.label = c.label | (1 << seen);
                    o.n = m;
                    for (int i = 0; i < m; ++i) {
                        o.v[i] = one[i];
                    }
                    if (both) {
                        c.n = n;
                        for (int i = 0; i < n; ++i) {
                            c.v[i] = plus[i];
                        }
                    }
                }
                return true;
            });
            if (top == 0) {
                return;
            }
            if (over) {
                refuse(a, REFUSED_ROOM);
                return;
            }
            f.bits = static_cast<unsigned>(held[0].label);
            if (top == 1) {
                return;
            }
            if (held[0].n <= f.n) {
                f.n = held[0].n;
                for (int i = 0; i < f.n; ++i) {
                    a.corners[f.at + i] = held[0].v[i];
                }
                bounds(held[0].v, f.n, f.lo, f.hi);
            } else {
                emit(a, f.item, f.label, f.bits, f.seq, held[0].v, held[0].n);
                f.n = 0;
            }
            for (int k = 1; k < top; ++k) {
                emit(a, f.item, f.label, static_cast<unsigned>(held[k].label), f.seq, held[k].v, held[k].n);
            }
        }

        __device__ __forceinline__ unsigned long long key_of(const Fragment& f) {
            return (static_cast<unsigned long long>(f.item) << (SEQ_BITS + CUT_BITS + LABEL_BITS)) |
                   (static_cast<unsigned long long>(f.label) << (SEQ_BITS + CUT_BITS)) |
                   (static_cast<unsigned long long>(f.bits) << SEQ_BITS) | static_cast<unsigned long long>(f.seq);
        }
        __global__ void cover_keys_kernel(const Fragment* fragments, int count, unsigned long long* keys, int* ids) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t < count) {
                keys[t] = key_of(fragments[t]);
                ids[t] = t;
            }
        }

        // A part's classes too small to exist leave their fragments out; a part left with one class is one class.
        __global__ void keys_kernel(PieceArrays a, int count, unsigned long long* keys, int* ids) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t >= count) {
                return;
            }
            Fragment& f = a.fragments[t];
            const Real* area = a.class_area + 4 * a.items[a.work[f.item]].part;
            const Real least_area = a.piece_sliver * (area[0] + area[1] + area[2] + area[3]);
            int kept = 0;
            for (int k = 0; k < 4; ++k) {
                kept += area[k] > least_area ? 1 : 0;
            }
            ids[t] = t;
            if (kept < 2) {
                f.label = 0;
            } else if (!(area[f.label] > least_area)) {
                f.n = 0;
            }
            keys[t] = f.n == 0 ? ~0ULL : key_of(f);
        }

    }  // namespace

    int warps_for(int count, int each) {
        int device = 0, sms = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        constexpr int A_BLOCK = THREADS / 32, WARPS = 32;  // an SM's
        const int wanted = (count + each - 1) / each, held = sms * WARPS;
        return ((wanted < held ? wanted : held) + A_BLOCK - 1) / A_BLOCK * A_BLOCK;
    }
    void cover_areas(const PieceArrays& a, cudaStream_t s) {
        cover_areas_kernel<<<blocks(a.meeting_count), THREADS, 0, s>>>(a);
    }
    void list_covers(const PieceArrays& a, cudaStream_t s) {
        list_covers_kernel<<<blocks(a.meeting_count), THREADS, 0, s>>>(a);
    }
    void cover_keys(const PieceArrays& a, int count, unsigned long long* keys, int* ids, cudaStream_t s) {
        cover_keys_kernel<<<blocks(count), THREADS, 0, s>>>(a.covers, count, keys, ids);
    }
    void cover_items(const PieceArrays& a, cudaStream_t s) {
        cover_kernel<<<blocks(a.item_count), THREADS, 0, s>>>(a);
    }
    void mark_shared(const PieceArrays& a, cudaStream_t s) {
        mark_shared_kernel<<<blocks(a.cover_count), THREADS, 0, s>>>(a);
    }
    void list_tiles(const PieceArrays& a, cudaStream_t s) {
        list_tiles_kernel<<<blocks(a.cover_count), THREADS, 0, s>>>(a);
    }
    void split_items(const PieceArrays& a, cudaStream_t s) {
        const int warps = warps_for(a.tile_count, TILES_A_WARP);
        cudaMemsetAsync(&a.count->taken, 0, sizeof(int), s);
        split_kernel<<<blocks(32LL * warps), THREADS, 0, s>>>(a, least_of(32, (a.tile_count + warps - 1) / warps));
    }
    void list_cuts(const PieceArrays& a, int count, cudaStream_t s) {
        list_cuts_kernel<<<blocks(count), THREADS, 0, s>>>(a, count);
    }
    void cut_fragments(const PieceArrays& a, int count, cudaStream_t s) {
        cut_kernel<<<blocks(count), THREADS, 0, s>>>(a, count);
    }
    void fragment_keys(const PieceArrays& a, int count, unsigned long long* keys, int* ids, cudaStream_t s) {
        keys_kernel<<<blocks(count), THREADS, 0, s>>>(a, count, keys, ids);
    }

}  // namespace bolt::device_pieces
