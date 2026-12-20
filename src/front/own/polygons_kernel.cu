// The kernels of the sections' polygons (section_polygons.hpp): geometry's trapezoids and intersect
// (geometry/polygon.cpp), each a thread an item of one flat list (an end, a segment over a slab, two trapezoids).
#include "../device_steps.cuh"
#include "../polygon_clip.cuh"
#include "section_polygons.hpp"

namespace bolt::device_section {

    namespace {

        using namespace device_table;
        using device_steps::BLOCK;
        using device_steps::blocks;
        using device_steps::item;
        using device_steps::list_of;
        using Key = unsigned long long;

        constexpr int ROOM = 32;

        // A number's bits turned so that unsigned order is the numbers' order (both zeros are one), and back.
        __device__ __forceinline__ unsigned ordered(Real v) {
            const unsigned bits = v == 0 ? 0u : __float_as_uint(v);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }
        __device__ __forceinline__ Real number(Key key) {
            const unsigned bits = static_cast<unsigned>(key);
            return __uint_as_float((bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits);
        }
        __device__ __forceinline__ Key key_of(int list, Real x) {
            return static_cast<Key>(list) << 32 | ordered(x);
        }
        __device__ __forceinline__ int group(Key key) {
            return static_cast<int>(key >> 32);
        }
        // The first of n sorted keys not below `key`.
        __device__ __forceinline__ int lower(const Key* keys, int n, Key key) {
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (keys[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        __global__ void end_key_kernel(PolygonArrays a, Key* keys, int* ids) {
            const int i = item();
            if (i >= 2 * a.in.count) {
                return;
            }
            const SegmentFlat& g = a.in.at[i / 2];
            // An upright segment bounds no slab: its ends go last.
            keys[i] = g.a.x == g.b.x ? key_of(2 * a.in.jobs, 0) : key_of(a.in.list[i / 2], i % 2 == 0 ? g.a.x : g.b.x);
            ids[i] = i;
        }
        __global__ void mark_end_kernel(PolygonArrays a, int* marks) {
            const int i = item();
            if (i < 2 * a.in.count) {
                marks[i] = i == 0 || a.end_keys[i] != a.end_keys[i - 1] ? 1 : 0;
            }
        }
        __global__ void take_end_kernel(PolygonArrays a, Key* ends) {
            const int i = item();
            if (i < 2 * a.in.count && a.place[i + 1] != a.place[i]) {
                ends[a.place[i]] = a.end_keys[i];
            }
        }

        __global__ void count_cut_kernel(PolygonArrays a, int* counts) {
            const int i = item();
            if (i >= a.in.count) {
                return;
            }
            const SegmentFlat& g = a.in.at[i];
            const int list = a.in.list[i], n = 2 * a.in.count;
            counts[i] = 0;
            if (g.a.x != g.b.x) {
                a.slab[i] = a.place[lower(a.end_keys, n, key_of(list, least(g.a.x, g.b.x)))];
                counts[i] = a.place[lower(a.end_keys, n, key_of(list, most(g.a.x, g.b.x)))] - a.slab[i];
            }
        }
        // The ordinate of a segment at abscissa x: its end point exactly where it ends there, else interpolated
        // from its left end.
        __device__ Real height(const SegmentFlat& g, Real x) {
            if (x == g.a.x) {
                return g.a.y;
            }
            if (x == g.b.x) {
                return g.b.y;
            }
            const V2 l = g.a.x < g.b.x ? g.a : g.b, r = g.a.x < g.b.x ? g.b : g.a;
            return l.y + (x - l.x) / (r.x - l.x) * (r.y - l.y);
        }
        __global__ void write_cut_kernel(PolygonArrays a, Key* keys, int* ids) {
            const int t = item();
            if (t >= a.cut_count) {
                return;
            }
            const int i = list_of(a.cut_first, a.in.count, t), slab = a.slab[i] + t - a.cut_first[i];
            const SegmentFlat& g = a.in.at[i];
            const Real y0 = height(g, number(a.ends[slab])), y1 = height(g, number(a.ends[slab + 1]));
            a.cuts[t] = {y0, y1, g.b.x > g.a.x ? 1 : -1};
            keys[t] = key_of(slab, Real(0.5f) * (y0 + y1));
            ids[t] = t;
        }
        __global__ void turn_kernel(PolygonArrays a, int* turns) {
            const int i = item();
            if (i < a.cut_count) {
                turns[i] = a.cuts[a.order[i]].turn;
            }
        }

        // The trapezoid between cut i and the next above it in its slab, if it is inside and has an area.
        __device__ bool trapezoid(const PolygonArrays& a, int i, Trapezoid* out) {
            const int slab = group(a.cut_keys[i]);
            if (i + 1 >= a.cut_count || group(a.cut_keys[i + 1]) != slab) {
                return false;
            }
            const int first = lower(a.cut_keys, a.cut_count, static_cast<Key>(slab) << 32);
            if (a.winding[i + 1] == a.winding[first]) {
                return false;
            }
            const SlabCut lo = a.cuts[a.order[i]], hi = a.cuts[a.order[i + 1]];
            out->x0 = number(a.ends[slab]);
            out->x1 = number(a.ends[slab + 1]);
            out->list = group(a.ends[slab]);
            int n = 0;
            out->v[n++] = {out->x0, lo.y0};
            out->v[n++] = {out->x1, lo.y1};
            if (hi.y1 != lo.y1) {
                out->v[n++] = {out->x1, hi.y1};
            }
            if (hi.y0 != lo.y0) {
                out->v[n++] = {out->x0, hi.y0};
            }
            out->corners = n;
            return signed_area(out->v, n) > 0;
        }
        __global__ void mark_trapezoid_kernel(PolygonArrays a, int* kept) {
            const int i = item();
            if (i < a.cut_count) {
                Trapezoid t;
                kept[i] = trapezoid(a, i, &t) ? 1 : 0;
            }
        }
        __global__ void write_trapezoid_kernel(PolygonArrays a) {
            const int i = item();
            if (i < a.cut_count && a.kept_at[i + 1] != a.kept_at[i]) {
                trapezoid(a, i, a.trapezoids + a.kept_at[i]);
            }
        }
        __global__ void list_kernel(PolygonArrays a) {
            const int l = item();
            if (l <= 2 * a.in.jobs) {
                const int slab = a.place[lower(a.end_keys, 2 * a.in.count, static_cast<Key>(l) << 32)];
                a.list_first[l] = a.kept_at[lower(a.cut_keys, a.cut_count, static_cast<Key>(slab) << 32)];
            }
        }

        // A list's trapezoids go by slab, so those that reach x0 .. x1 lie together.
        __global__ void count_pair_kernel(PolygonArrays a, int* counts) {
            const int t = item();
            if (t >= a.cut_count) {
                return;
            }
            counts[t] = 0;
            if (t >= a.kept_at[a.cut_count] || a.trapezoids[t].list % 2 != 0) {
                return;
            }
            const Trapezoid& p = a.trapezoids[t];
            const int end = a.list_first[p.list + 2];
            int lo = a.list_first[p.list + 1], hi = end;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (a.trapezoids[mid].x1 < p.x0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            a.from[t] = lo;
            hi = end;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (a.trapezoids[mid].x0 <= p.x1) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            counts[t] = lo - a.from[t];
        }

        // p inside the convex q where their boxes meet and share an area, in the rooms given (geometry's
        // intersect): where it is, its corners in *n.
        __device__ const V2* shared(const V2* p, int* n, const V2* q, int nq, Real merge, V2* one, V2* two,
                                    bool* over) {
            V2 alo, ahi, blo, bhi;
            bounds(p, *n, alo, ahi);
            bounds(q, nq, blo, bhi);
            if (!(alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y)) {
                *n = 0;
                return p;
            }
            for (int i = 0; i < nq && *n > 0; ++i) {
                V2* to = i % 2 == 0 ? one : two;
                *n = clip(p, *n, left_of(q[i], q[i + 1 == nq ? 0 : i + 1]), false, to, ROOM, merge, over);
                p = to;
            }
            if (*n > 0 && signed_area(p, *n) <= 0) {
                *n = 0;
            }
            return p;
        }
        // What pair t's trapezoids share inside their face.
        __device__ const V2* polygon_of(const PolygonArrays& a, int t, int* n, V2 (*room)[ROOM], bool* over) {
            const int up = list_of(a.pair_first, a.cut_count, t);
            const Trapezoid &p = a.trapezoids[up], &q = a.trapezoids[a.from[up] + t - a.pair_first[up]];
            *n = p.corners;
            const V2* both = shared(p.v, n, q.v, q.corners, a.vertex_merge, room[0], room[1], over);
            if (*n == 0) {
                return both;
            }
            const int face = a.outline.face[p.list / 2], first = a.outline.first[face];
            return shared(both, n, a.outline.corners + first, a.outline.first[face + 1] - first, a.vertex_merge,
                          room[2], room[3], over);
        }
        __global__ void count_corner_kernel(PolygonArrays a, int pairs, int* corners, int* some, int* full) {
            const int t = item();
            if (t >= pairs) {
                return;
            }
            V2 room[4][ROOM];
            bool over = false;
            int n = 0;
            polygon_of(a, t, &n, room, &over);
            corners[t] = n;
            some[t] = n > 0 ? 1 : 0;
            if (over) {
                atomicOr(full, 1);
            }
        }
        __global__ void write_polygon_kernel(PolygonArrays a, int pairs, const int* corner_at, const int* polygon_at,
                                             V2* corners, int* corner_first) {
            const int t = item();
            if (t >= pairs || polygon_at[t + 1] == polygon_at[t]) {
                return;
            }
            V2 room[4][ROOM];
            bool over = false;
            int n = 0;
            const V2* p = polygon_of(a, t, &n, room, &over);
            corner_first[polygon_at[t]] = corner_at[t];
            for (int i = 0; i < n; ++i) {
                corners[corner_at[t] + i] = p[i];
            }
        }
        __global__ void job_kernel(PolygonArrays a, const int* polygon_at, int* job_first) {
            const int j = item();
            if (j <= a.in.jobs) {
                job_first[j] = polygon_at[a.pair_first[a.list_first[2 * j]]];
            }
        }

    }  // namespace

    void end_keys(const PolygonArrays& a, unsigned long long* keys, int* ids, cudaStream_t s) {
        end_key_kernel<<<blocks(2 * a.in.count), BLOCK, 0, s>>>(a, keys, ids);
    }
    void mark_ends(const PolygonArrays& a, int* first_of_kind, cudaStream_t s) {
        mark_end_kernel<<<blocks(2 * a.in.count), BLOCK, 0, s>>>(a, first_of_kind);
    }
    void take_ends(const PolygonArrays& a, unsigned long long* ends, cudaStream_t s) {
        take_end_kernel<<<blocks(2 * a.in.count), BLOCK, 0, s>>>(a, ends);
    }
    void count_cuts(const PolygonArrays& a, int* counts, cudaStream_t s) {
        count_cut_kernel<<<blocks(a.in.count), BLOCK, 0, s>>>(a, counts);
    }
    void write_cuts(const PolygonArrays& a, unsigned long long* keys, int* ids, cudaStream_t s) {
        write_cut_kernel<<<blocks(a.cut_count), BLOCK, 0, s>>>(a, keys, ids);
    }
    void take_turns(const PolygonArrays& a, int* turns, cudaStream_t s) {
        turn_kernel<<<blocks(a.cut_count), BLOCK, 0, s>>>(a, turns);
    }
    void mark_trapezoids(const PolygonArrays& a, int* kept, cudaStream_t s) {
        mark_trapezoid_kernel<<<blocks(a.cut_count), BLOCK, 0, s>>>(a, kept);
    }
    void write_trapezoids(const PolygonArrays& a, cudaStream_t s) {
        write_trapezoid_kernel<<<blocks(a.cut_count), BLOCK, 0, s>>>(a);
        list_kernel<<<blocks(2 * a.in.jobs + 1), BLOCK, 0, s>>>(a);
    }
    void count_pairs(const PolygonArrays& a, int* counts, cudaStream_t s) {
        count_pair_kernel<<<blocks(a.cut_count), BLOCK, 0, s>>>(a, counts);
    }
    void count_corners(const PolygonArrays& a, int pairs, int* corners, int* some, int* full, cudaStream_t s) {
        count_corner_kernel<<<blocks(pairs), BLOCK, 0, s>>>(a, pairs, corners, some, full);
    }
    void write_polygons(const PolygonArrays& a, int pairs, const int* corner_at, const int* polygon_at, V2* corners,
                        int* corner_first, int* job_first, cudaStream_t s) {
        write_polygon_kernel<<<blocks(pairs), BLOCK, 0, s>>>(a, pairs, corner_at, polygon_at, corners, corner_first);
        job_kernel<<<blocks(a.in.jobs + 1), BLOCK, 0, s>>>(a, polygon_at, job_first);
    }

}  // namespace bolt::device_section
