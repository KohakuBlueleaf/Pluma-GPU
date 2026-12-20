// The fragments of one item, one contact class and one side of the lines (a group) joined where two share a whole
// edge and their union is convex, then divided into connected components. The pairs of fragments near one another are
// listed once, of all the groups together; every step goes over that list, whichever group a pair is of.
#include "../device_memory.hpp"
#include "piece_geometry.cuh"

namespace bolt::device_pieces {

    namespace {

        __device__ __forceinline__ bool within(V2 p, V2 lo, V2 hi, Real near) {
            return p.x >= lo.x - near && p.x <= hi.x + near && p.y >= lo.y - near && p.y <= hi.y + near;
        }
        __device__ __forceinline__ Real join_near(const PieceArrays& a, V2 alo, V2 ahi, V2 blo, V2 bhi) {
            return a.canonical_vertex_merge *
                   most(most(ahi.x - alo.x, ahi.y - alo.y), most(bhi.x - blo.x, bhi.y - blo.y));
        }
        // Whether one box comes before another: by its corners' numbers.
        __device__ bool before(const Fragment& f, const Fragment& g) {
            const V2 flo = f.lo, fhi = f.hi, glo = g.lo, ghi = g.hi;
            return flo.x != glo.x   ? flo.x < glo.x
                   : flo.y != glo.y ? flo.y < glo.y
                   : fhi.x != ghi.x ? fhi.x < ghi.x
                                    : fhi.y < ghi.y;
        }

        // Each place's group (its first place) and the places of the group before it; the fragments of one key in order
        // by their boxes.
        __global__ void place_groups_kernel(PieceArrays a, Joins g, const unsigned long long* keys, const int* order) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= g.count) {
                return;
            }
            g.into[i] = i;
            g.waits[i] = 1;
            g.pick[0][i] = g.pick[1][i] = ~0ULL;
            g.rows[i] = 0;
            g.group[i] = i;
            if (keys[i] == ~0ULL) {
                g.order[i] = order[i];
                return;
            }
            const unsigned long long group = keys[i] >> SEQ_BITS;
            int lo = 0, hi = i;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (keys[mid] >> SEQ_BITS < group) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            g.group[i] = lo;
            g.rows[i] = i - lo;
            int first = i, at = 0;
            while (first > lo && keys[first - 1] == keys[i]) {
                --first;
            }
            const Fragment& f = a.fragments[order[i]];
            for (int k = first; k < g.count && keys[k] == keys[i]; ++k) {
                const Fragment& o = a.fragments[order[k]];
                at += before(o, f) || (k < i && !before(f, o)) ? 1 : 0;
            }
            g.order[first + at] = order[i];
        }

        // The pairs of each group whose boxes meet: each thread goes over so many of all the groups' pairs.
        constexpr int PAIRS_A_THREAD = 8;
        __global__ void near_pairs_kernel(PieceArrays a, Joins g, int pairs) {
            const int lane = threadIdx.x % 32;
            int t = (blockIdx.x * THREADS + threadIdx.x) * PAIRS_A_THREAD, i = 0, j = 0;
            const bool has = t < pairs;
            V2 lo{0, 0}, hi{0, 0};
            if (has) {
                // Place j's pairs: with each place of its group before it.
                j = holder(g.first, g.count, t);
            }
            int loaded = -1;
            for (int step = 0; step < PAIRS_A_THREAD; ++step, ++t) {
                bool near = false;
                if (t < pairs) {
                    while (g.first[j + 1] <= t) {
                        ++j;
                    }
                    if (loaded != j) {
                        const Fragment& f = a.fragments[g.order[j]];
                        lo = f.lo;
                        hi = f.hi;
                        loaded = j;
                    }
                    i = g.group[j] + t - g.first[j];
                    const Fragment& f = a.fragments[g.order[i]];
                    const V2 flo = f.lo, fhi = f.hi;
                    const Real strip =
                        a.component_edge * most(most(hi.x - lo.x, hi.y - lo.y), most(fhi.x - flo.x, fhi.y - flo.y));
                    const V2 apart{strip, strip};
                    near = overlap(flo - apart, fhi + apart, lo, hi);
                }
                const unsigned mask = __ballot_sync(~0U, near);
                int at = lane == 0 && mask != 0 ? atomicAdd(&a.count->pairs, __popc(mask)) : 0;
                at = __shfl_sync(~0U, at, 0) + __popc(mask & ((1U << lane) - 1));
                if (near && at < g.pair_room) {
                    g.pairs[at] = {i, j};
                } else if (near) {
                    refuse(a, FULL_PAIRS);
                }
            }
        }

        __device__ __forceinline__ int root_of(const int* up, int k) {
            for (;;) {
                const int next = static_cast<const volatile int*>(up)[k];
                if (next == k) {
                    return k;
                }
                k = next;
            }
        }

        // merge_convex's join of two polygons along edge i of f and j of g: its corners in `out`, 0 where their union
        // is not convex or has another area.
        __device__ int joined(const PieceArrays& a, const Fragment& f, const Fragment& g, int i, int j, V2* out) {
            const V2 alo = f.lo, ahi = f.hi, blo = g.lo, bhi = g.hi;
            const int np = f.n, nq = g.n;
            const V2 *p = a.corners + f.at, *q = a.corners + g.at;
            const Real tol = a.canonical_collinear *
                             most(most(ahi.x, bhi.x) - least(alo.x, blo.x), most(ahi.y, bhi.y) - least(alo.y, blo.y));
            int n = 0;
            for (int k = 1; k <= np; ++k) {
                out[n++] = p[i + k < np ? i + k : i + k - np];
            }
            for (int k = 2; k < nq; ++k) {
                out[n++] = q[j + k < nq ? j + k : j + k - nq];
            }
            // The corners on a line with their neighbours left out.
            for (int k = 0; k < n && n >= 3;) {
                const V2 u = out[k == 0 ? n - 1 : k - 1], d = out[k + 1 == n ? 0 : k + 1] - u;
                const Real len = sqrtf(dot(d, d));
                const Real side = len > 0 ? cross(d, out[k] - u) / len : tol + 1;
                if (side > tol) {
                    return 0;
                }
                if (side >= -tol) {
                    for (int l = k + 1; l < n; ++l) {
                        out[l - 1] = out[l];
                    }
                    --n;
                    k = 0;
                } else {
                    ++k;
                }
            }
            if (n < 3) {
                return 0;
            }
            const Real ap = magnitude(signed_area(p, np)), aq = magnitude(signed_area(q, nq));
            return magnitude(magnitude(signed_area(out, n)) - (ap + aq)) <= a.piece_sliver * least(ap, aq) ? n : 0;
        }

        // A pair's rank among those that want one of its fragments: shuffled, so that a chain is joined in many places
        // at once; then its places (the second from the first) and its edges.
        constexpr int PLACE_BITS = 28, APART_BITS = SEQ_BITS, EDGE_BITS = 8;
        __device__ __forceinline__ unsigned long long rank_of(int x, int y, int group, int edges) {
            unsigned h =
                static_cast<unsigned>(x - group) * 0x9E3779B1U ^ static_cast<unsigned>(y - group) * 0x85EBCA77U;
            h ^= h >> 15;
            h *= 0x2C1B3C6DU;
            h ^= h >> 12;
            return static_cast<unsigned long long>(h >> 20) << (PLACE_BITS + APART_BITS + EDGE_BITS) |
                   static_cast<unsigned long long>(x) << (APART_BITS + EDGE_BITS) |
                   static_cast<unsigned long long>(y - x) << EDGE_BITS | static_cast<unsigned long long>(edges);
        }

        // The pairs a warp goes over, and the lanes that must want a longer step for it to be made while others have
        // work without it.
        constexpr int PAIRS_A_WARP = 128, TOGETHER = 16, BUILD_TOGETHER = 12;
        // The lane's next pair of its warp's, -1 where there is none; every lane calls it.
        __device__ __forceinline__ int next_pair(unsigned idle, int* given, int end) {
            const int lane = threadIdx.x % 32, at = *given + __popc(idle & ((1U << lane) - 1));
            *given += __popc(idle);
            return (idle >> lane & 1) != 0 && at < end ? at : -1;
        }

        // A round's look: of the pairs of which one was joined or left waiting by the last round, those that can be
        // joined, each told to both its fragments, which keep the first in rank.
        __global__ void find_joins_kernel(PieceArrays a, Joins g, int pairs, int round) {
            if (a.count->round < round) {
                return;
            }
            const int warp = blockIdx.x * (THREADS / 32) + threadIdx.x / 32;
            int given = warp * PAIRS_A_WARP;
            const int end = least_of(pairs, given + PAIRS_A_WARP);
            enum State { IDLE, LOOK, BUILD };
            int state = IDLE, x = 0, y = 0, i = 0, j = 0, np = 0, nq = 0;
            const V2 *p = nullptr, *q = nullptr;
            V2 blo{0, 0}, bhi{0, 0}, out[JOIN_ROOM + 2];
            Real near = 0;
            bool found = false;
            for (;;) {
                const unsigned idle = __ballot_sync(~0U, state == IDLE);
                if (idle == ~0U && given >= end) {
                    break;
                }
                if (__popc(idle) >= TOGETHER && given < end) {
                    const int t = next_pair(idle, &given, end);
                    if (t >= 0) {
                        x = root_of(g.into, g.pairs[t].a);
                        y = root_of(g.into, g.pairs[t].b);
                        if (x != y && (g.waits[x] != 0 || g.waits[y] != 0)) {
                            if (x > y) {
                                const int k = x;
                                x = y;
                                y = k;
                            }
                            const Fragment &f = a.fragments[g.order[x]], &o = a.fragments[g.order[y]];
                            const V2 alo = f.lo, ahi = f.hi;
                            blo = o.lo;
                            bhi = o.hi;
                            np = f.n;
                            nq = o.n;
                            if (overlap(alo, ahi, blo, bhi) && np + nq - 2 <= JOIN_ROOM) {
                                p = a.corners + f.at;
                                q = a.corners + o.at;
                                near = join_near(a, alo, ahi, blo, bhi);
                                i = j = 0;
                                state = LOOK;
                            }
                        }
                    }
                }
                // Most pairs are passed over: more are taken until half the lanes have one.
                if (given < end && __popc(__ballot_sync(~0U, state == IDLE)) >= TOGETHER) {
                    continue;
                }
                for (int step = 0; step < 8; ++step) {
                    if (state != LOOK) {
                        continue;
                    }
                    if (i == np) {
                        state = IDLE;
                        continue;
                    }
                    const V2 u = p[i], v = p[i + 1 == np ? 0 : i + 1];
                    // An edge with an end outside the other's box is none of its edges.
                    if (j == 0 && !(within(u, blo, bhi, near) && within(v, blo, bhi, near))) {
                        ++i;
                        continue;
                    }
                    const V2 d1 = q[j + 1 == nq ? 0 : j + 1] - u, d2 = q[j] - v;
                    if (dot(d1, d1) <= near * near && dot(d2, d2) <= near * near) {
                        state = BUILD;
                    } else if (++j == nq) {
                        j = 0;
                        ++i;
                    }
                }
                const unsigned build = __ballot_sync(~0U, state == BUILD), look = __ballot_sync(~0U, state == LOOK);
                // A join waits for others while some lane looks or the idle ones are about to take a pair.
                const bool more = look != 0 || (given < end && 32 - __popc(build) >= TOGETHER);
                if ((__popc(build) >= BUILD_TOGETHER || !more) && state == BUILD) {
                    if (joined(a, a.fragments[g.order[x]], a.fragments[g.order[y]], i, j, out) > 0) {
                        const unsigned long long rank = rank_of(x, y, g.group[x], i * nq + j);
                        atomicMin(g.pick[round % 2] + x, rank);
                        atomicMin(g.pick[round % 2] + y, rank);
                        found = true;
                        state = IDLE;
                    } else {
                        state = LOOK;
                        if (++j == nq) {
                            j = 0;
                            ++i;
                        }
                    }
                }
            }
            if (found) {
                a.count->round = round + 1;
            }
        }

        // The round's joins: every pair that is the first in rank for both its fragments, made by a warp for the places
        // it goes over, 32 at a time.
        constexpr int PLACES_A_THREAD = 8;
        __global__ void make_joins_kernel(PieceArrays a, Joins g, int round) {
            __shared__ int places[THREADS / 32][32 * PLACES_A_THREAD];
            if (a.count->round < round + 1) {
                return;
            }
            const int lane = threadIdx.x % 32;
            int* mine = places[threadIdx.x / 32];
            const unsigned long long* pick = g.pick[round % 2];
            int joins = 0;
            for (int k = 0; k < PLACES_A_THREAD; ++k) {
                const int i = (blockIdx.x * (THREADS / 32) + threadIdx.x / 32) * 32 * PLACES_A_THREAD + 32 * k + lane;
                bool second = false;
                if (i < g.count) {
                    const unsigned long long best = pick[i];
                    g.pick[(round + 1) % 2][i] = ~0ULL;
                    g.waits[i] = best != ~0ULL ? 1 : 0;
                    if (best != ~0ULL) {
                        const int x = static_cast<int>(best >> (APART_BITS + EDGE_BITS)) & ((1 << PLACE_BITS) - 1);
                        second = x != i && pick[x] == best;
                    }
                }
                const unsigned mask = __ballot_sync(~0U, second);
                if (second) {
                    mine[joins + __popc(mask & ((1U << lane) - 1))] = i;
                }
                joins += __popc(mask);
            }
            __syncwarp();
            V2 out[JOIN_ROOM + 2];
            for (int k = lane; k < joins; k += 32) {
                const int y = mine[k];
                const unsigned long long best = pick[y];
                const int x = static_cast<int>(best >> (APART_BITS + EDGE_BITS)) & ((1 << PLACE_BITS) - 1),
                          edges = static_cast<int>(best & ((1 << EDGE_BITS) - 1));
                Fragment &f = a.fragments[g.order[x]], &o = a.fragments[g.order[y]];
                const int n = joined(a, f, o, edges / o.n, edges % o.n, out), to = atomicAdd(&a.count->corners, n);
                if (to + n > a.corner_room) {
                    refuse(a, FULL_CORNERS);
                } else {
                    for (int l = 0; l < n; ++l) {
                        a.corners[to + l] = out[l];
                    }
                    f.at = to;
                    f.n = n;
                    bounds(out, n, f.lo, f.hi);
                }
                o.n = 0;
                g.into[y] = x;
            }
        }

        // The boxes of the groups, each fragment left a component of its own.
        __global__ void group_boxes_kernel(PieceArrays a, Joins g) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= g.count) {
                return;
            }
            g.waits[i] = i;
            const Fragment& f = a.fragments[g.order[i]];
            if (f.n == 0) {
                return;
            }
            unsigned* box = g.boxes + 4 * static_cast<std::size_t>(g.group[i]);
            const V2 lo = f.lo, hi = f.hi;
            atomicMax(box, ~ordered(lo.x));
            atomicMax(box + 1, ~ordered(lo.y));
            atomicMax(box + 2, ordered(hi.x));
            atomicMax(box + 3, ordered(hi.y));
        }
        __device__ __forceinline__ Real number_of(unsigned bits) {
            return __uint_as_float((bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits);
        }
        __device__ __forceinline__ V2 group_size(const Joins& g, int i) {
            const unsigned* box = g.boxes + 4 * static_cast<std::size_t>(g.group[i]);
            return {number_of(box[2]) - number_of(~box[0]), number_of(box[3]) - number_of(~box[1])};
        }

        // components' rule: an edge of each on one line, overlapping along it by a positive length. The roots of each
        // pair that touches made one, the lower.
        __global__ void touch_kernel(PieceArrays a, Joins g, int pairs) {
            int given = (blockIdx.x * (THREADS / 32) + threadIdx.x / 32) * PAIRS_A_WARP;
            const int end = least_of(pairs, given + PAIRS_A_WARP);
            int x = 0, y = 0, i = 0, j = 0, np = 0, nq = 0;
            bool busy = false, lined = false;
            const V2 *p = nullptr, *q = nullptr;
            V2 blo{0, 0}, bhi{0, 0}, p1{0, 0}, u{0, 0};
            Real tol = 0, len = 0;
            for (;;) {
                const unsigned idle = __ballot_sync(~0U, !busy);
                if (idle == ~0U && given >= end) {
                    return;
                }
                if (__popc(idle) >= TOGETHER && given < end) {
                    const int t = next_pair(idle, &given, end);
                    if (t >= 0) {
                        x = root_of(g.into, g.pairs[t].a);
                        y = root_of(g.into, g.pairs[t].b);
                        if (x != y && root_of(g.waits, x) != root_of(g.waits, y)) {
                            const Fragment &f = a.fragments[g.order[x]], &o = a.fragments[g.order[y]];
                            const V2 size = group_size(g, x);
                            tol = a.component_edge * most(size.x, size.y);
                            const V2 apart{tol, tol};
                            blo = o.lo;
                            bhi = o.hi;
                            if (overlap(f.lo - apart, f.hi + apart, blo, bhi)) {
                                p = a.corners + f.at;
                                q = a.corners + o.at;
                                np = f.n;
                                nq = o.n;
                                i = 0;
                                lined = false;
                                busy = true;
                            }
                        }
                    }
                }
                // Most pairs are passed over: more are taken until half the lanes have one.
                if (given < end && __popc(__ballot_sync(~0U, !busy)) >= TOGETHER) {
                    continue;
                }
                for (int step = 0; step < 8; ++step) {
                    if (!busy) {
                        continue;
                    }
                    if (i == np) {
                        busy = false;
                    } else if (!lined) {
                        p1 = p[i];
                        const V2 p2 = p[i + 1 == np ? 0 : i + 1], d = p2 - p1, apart{tol, tol};
                        len = sqrtf(dot(d, d));
                        if (len <= tol || !overlap(V2{least(p1.x, p2.x), least(p1.y, p2.y)} - apart,
                                                   V2{most(p1.x, p2.x), most(p1.y, p2.y)} + apart, blo, bhi)) {
                            ++i;
                        } else {
                            u = (1 / len) * d;
                            lined = true;
                            j = 0;
                        }
                    } else {
                        const V2 q1 = q[j] - p1, q2 = q[j + 1 == nq ? 0 : j + 1] - p1;
                        const Real a0 = dot(u, q1), a1 = dot(u, q2);
                        if (magnitude(cross(u, q1)) <= tol && magnitude(cross(u, q2)) <= tol &&
                            least(len, most(a0, a1)) - most(0, least(a0, a1)) > tol) {
                            // One of the two roots put under the other, unless it is no root any more.
                            for (;;) {
                                const int one = root_of(g.waits, x), two = root_of(g.waits, y);
                                const int above = most_of(one, two), below = least_of(one, two);
                                if (one == two || atomicCAS(g.waits + above, above, below) == above) {
                                    break;
                                }
                            }
                            busy = false;
                        } else if (++j == nq) {
                            lined = false;
                            ++i;
                        }
                    }
                }
            }
        }

        // The components' areas summed as whole numbers of a small part of the group's box, so that the sum is the same
        // in any order.
        constexpr int AREA_BITS = 40;
        __device__ __forceinline__ Real area_unit(const Joins& g, int i) {
            const V2 size = group_size(g, i);
            return size.x * size.y / static_cast<Real>(1LL << AREA_BITS);
        }
        __global__ void sum_areas_kernel(PieceArrays a, Joins g) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= g.count) {
                return;
            }
            const Fragment& f = a.fragments[g.order[i]];
            const Real unit = area_unit(g, i);
            if (f.n > 0 && unit > 0) {
                atomicAdd(g.pick[0] + root_of(g.waits, i),
                          static_cast<unsigned long long>(magnitude(signed_area(a.corners + f.at, f.n)) / unit));
            }
        }
        __global__ void name_roots_kernel(PieceArrays a, Joins g) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= g.count) {
                return;
            }
            Fragment& f = a.fragments[g.order[i]];
            if (f.n == 0) {
                return;
            }
            const int root = root_of(g.waits, i);
            f.root = g.order[root];
            if (root == i) {
                f.area = static_cast<Real>(g.pick[0][i]) * area_unit(g, i);
            }
        }

    }  // namespace

    void place_groups(const PieceArrays& a, const Joins& g, const unsigned long long* keys, const int* order,
                      cudaStream_t s) {
        place_groups_kernel<<<blocks(g.count), THREADS, 0, s>>>(a, g, keys, order);
    }
    void near_pairs(const PieceArrays& a, const Joins& g, int pairs, cudaStream_t s) {
        near_pairs_kernel<<<blocks((static_cast<long long>(pairs) + PAIRS_A_THREAD - 1) / PAIRS_A_THREAD), THREADS, 0,
                            s>>>(a, g, pairs);
    }
    void join_round(const PieceArrays& a, const Joins& g, int pairs, int round, cudaStream_t s) {
        find_joins_kernel<<<blocks((static_cast<long long>(pairs) + PAIRS_A_WARP - 1) / PAIRS_A_WARP * 32), THREADS, 0,
                            s>>>(a, g, pairs, round);
        make_joins_kernel<<<blocks((g.count + PLACES_A_THREAD - 1) / PLACES_A_THREAD), THREADS, 0, s>>>(a, g, round);
    }
    void find_components(const PieceArrays& a, const Joins& g, int pairs, cudaStream_t s) {
        const std::size_t n = static_cast<std::size_t>(g.count);
        cudaMemsetAsync(g.boxes, 0, 4 * n * sizeof(unsigned), s);
        cudaMemsetAsync(g.pick[0], 0, n * sizeof(unsigned long long), s);
        group_boxes_kernel<<<blocks(g.count), THREADS, 0, s>>>(a, g);
        if (pairs > 0) {
            touch_kernel<<<blocks((static_cast<long long>(pairs) + PAIRS_A_WARP - 1) / PAIRS_A_WARP * 32), THREADS, 0,
                           s>>>(a, g, pairs);
        }
        sum_areas_kernel<<<blocks(g.count), THREADS, 0, s>>>(a, g);
        name_roots_kernel<<<blocks(g.count), THREADS, 0, s>>>(a, g);
    }

}  // namespace bolt::device_pieces
