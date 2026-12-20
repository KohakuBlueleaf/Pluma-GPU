// The neighbours' kernels: each a thread an item of one flat list (a corner, a piece, a pair of pieces, an edge of a
// pair, two edges). The tests are the host's (backend/interface/neighbours.cpp).
#include "../device_steps.cuh"
#include "../pieces/piece_geometry.cuh"
#include "neighbour_arrays.hpp"

namespace bolt::device_near {

    namespace {

        using namespace device_table;
        using device_pieces::ordered;
        using device_steps::BLOCK;
        using device_steps::blocks;
        using device_steps::item;
        using device_steps::list_of;

        struct Box {
            V2 lo, hi;
        };
        __device__ __forceinline__ Real number(unsigned bits) {
            return __uint_as_float((bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits);
        }
        __device__ __forceinline__ Box box_of(const NearArrays& a, int p) {
            const unsigned* b = a.box + 4 * p;
            return {{number(b[0]), number(b[1])}, {number(b[2]), number(b[3])}};
        }
        __device__ __forceinline__ Real tolerance(const NearArrays& a, const Box& x, const Box& y) {
            return a.edge * most(most(x.hi.x - x.lo.x, x.hi.y - x.lo.y), most(y.hi.x - y.lo.x, y.hi.y - y.lo.y));
        }
        __device__ __forceinline__ bool apart(const Box& x, const Box& y, Real tol) {
            return x.lo.x > y.hi.x + tol || y.lo.x > x.hi.x + tol || x.lo.y > y.hi.y + tol || y.lo.y > x.hi.y + tol;
        }
        // The edge from corner c to the next of its polygon.
        __device__ __forceinline__ void edge_of(const NearArrays& a, int c, V2* p, V2* q) {
            const int polygon = a.corner_polygon[c];
            *p = a.in.corners[c];
            *q = a.in.corners[c + 1 < a.in.corner_first[polygon + 1] ? c + 1 : a.in.corner_first[polygon]];
        }

        __global__ void start_kernel(NearArrays a) {
            const int p = item();
            if (p <= a.piece_count) {
                a.piece_corner[p] = a.in.corner_first[a.in.polygon_first[p]];
            }
        }
        __global__ void corner_kernel(NearArrays a, int polygon_count) {
            const int c = item();
            if (c >= a.corner_count) {
                return;
            }
            const int p = list_of(a.piece_corner, a.piece_count, c);
            a.corner_piece[c] = p;
            a.corner_polygon[c] = list_of(a.in.corner_first, polygon_count, c);
            const V2 v = a.in.corners[c];
            atomicMin(a.box + 4 * p, ordered(v.x));
            atomicMin(a.box + 4 * p + 1, ordered(v.y));
            atomicMax(a.box + 4 * p + 2, ordered(v.x));
            atomicMax(a.box + 4 * p + 3, ordered(v.y));
        }

        __global__ void bin_kernel(NearArrays a, unsigned long long* keys, int* ids, int* counts) {
            const int p = item();
            if (p >= a.piece_count) {
                return;
            }
            const NearFace& f = a.faces[a.in.face[p]];
            const int bin = f.bins + a.in.iu[p] + f.nu * a.in.iv[p];
            keys[p] = static_cast<unsigned long long>(bin);
            ids[p] = p;
            atomicAdd(counts + bin, 1);
        }

        __global__ void row_kernel(NearArrays a, Spans rows) {
            const int i = item();
            if (i >= 3 * a.piece_count) {
                return;
            }
            const int p = i / 3;
            const NearFace& f = a.faces[a.in.face[p]];
            const int iu = a.in.iu[p], iv = a.in.iv[p] + i % 3 - 1;
            rows.from[i] = rows.count[i] = 0;
            if (iv >= 0 && iv < f.nv) {
                const int row = f.bins + f.nu * iv;
                rows.from[i] = a.bin_start[row + (iu > 0 ? iu - 1 : 0)];
                rows.count[i] = a.bin_start[row + (iu + 2 < f.nu ? iu + 2 : f.nu)] - rows.from[i];
            }
        }
        __global__ void box_kernel(NearArrays a, Spans rows, int tests, Two* pairs, char* flags) {
            const int t = item();
            if (t >= tests) {
                return;
            }
            const int i = list_of(rows.first, 3 * a.piece_count, t), p = i / 3;
            const int q = a.order[rows.from[i] + t - rows.first[i]];
            pairs[t] = {p, q};
            const Box x = box_of(a, p), y = box_of(a, q);
            flags[t] = p != q && !apart(x, y, tolerance(a, x, y));
        }

        __global__ void edge_count_kernel(NearArrays a, const Two* pairs, int count, int* edges) {
            const int k = item();
            if (k < count) {
                edges[k] = a.piece_corner[pairs[k].a + 1] - a.piece_corner[pairs[k].a];
            }
        }
        __global__ void edge_kernel(NearArrays a, const Two* pairs, int count, const int* first, int tests, Two* edges,
                                    char* flags) {
            const int t = item();
            if (t >= tests) {
                return;
            }
            const int k = list_of(first, count, t);
            const int c = a.piece_corner[pairs[k].a] + t - first[k];
            const Box x = box_of(a, pairs[k].a), y = box_of(a, pairs[k].b);
            const Real tol = tolerance(a, x, y);
            V2 p, q;
            edge_of(a, c, &p, &q);
            const V2 e = q - p;
            // An edge farther than 2 tol from b's box shares nothing with any edge of b.
            const Box along = {{least(p.x, q.x), least(p.y, q.y)}, {most(p.x, q.x), most(p.y, q.y)}};
            edges[t] = {k, c};
            flags[t] = sqrtf(dot(e, e)) > tol && !apart(along, y, Real(2) * tol);
        }

        __global__ void other_count_kernel(NearArrays a, const Two* pairs, const Two* edges, int count, int* others) {
            const int k = item();
            if (k < count) {
                const int b = pairs[edges[k].a].b;
                others[k] = a.piece_corner[b + 1] - a.piece_corner[b];
            }
        }
        __global__ void share_kernel(NearArrays a, const Two* pairs, const Two* edges, int count, const int* first,
                                     int tests, unsigned long long* shared) {
            const int t = item();
            if (t >= tests) {
                return;
            }
            const int k = list_of(first, count, t), pair = edges[k].a;
            const int pa = pairs[pair].a, pb = pairs[pair].b;
            const Real tol = tolerance(a, box_of(a, pa), box_of(a, pb));
            V2 p1, p2, q1, q2;
            edge_of(a, edges[k].b, &p1, &p2);
            edge_of(a, a.piece_corner[pb] + t - first[k], &q1, &q2);
            const V2 e = p2 - p1;
            const Real len = sqrtf(dot(e, e));
            const V2 u = (Real(1) / len) * e;
            if (magnitude(cross(u, q1 - p1)) > tol || magnitude(cross(u, q2 - p1)) > tol) {
                return;
            }
            const Real a0 = dot(u, q1 - p1), a1 = dot(u, q2 - p1);
            const Real lo = most(Real(0), least(a0, a1)), hi = least(len, most(a0, a1));
            if (hi - lo > tol) {
                const NearFace& f = a.faces[a.in.face[pa]];
                const V2 d = (hi - lo) * u;
                const Real in_world = length(d.x * f.eu + d.y * f.ev);
                atomicAdd(shared + pair, static_cast<unsigned long long>(ldexpf(in_world / f.unit, SHARE_BITS)) + 1);
            }
        }

        __global__ void sharing_kernel(const unsigned long long* shared, int count, char* flags) {
            const int k = item();
            if (k < count) {
                flags[k] = shared[k] > 0;
            }
        }
        __global__ void key_kernel(NearArrays a, const Two* pairs, const unsigned long long* shared, const int* kept,
                                   int count, int piece_bits, unsigned long long* keys, int* lengths) {
            const int k = item();
            if (k >= count) {
                return;
            }
            const Two p = pairs[kept[k]];
            const unsigned long long other = a.in.part[p.a] != a.in.part[p.b];
            keys[k] = (((static_cast<unsigned long long>(p.a) << 1) | other) << piece_bits) |
                      static_cast<unsigned long long>(p.b);
            const Real part = ldexpf(static_cast<Real>(shared[kept[k]]), -SHARE_BITS);
            lengths[k] = __float_as_int(part * a.faces[a.in.face[p.a]].unit);
        }

    }  // namespace

    void place_corners(const NearArrays& a, int polygon_count, cudaStream_t s) {
        start_kernel<<<blocks(a.piece_count + 1), BLOCK, 0, s>>>(a);
        corner_kernel<<<blocks(a.corner_count), BLOCK, 0, s>>>(a, polygon_count);
    }
    void find_bins(const NearArrays& a, unsigned long long* keys, int* ids, int* counts, cudaStream_t s) {
        bin_kernel<<<blocks(a.piece_count), BLOCK, 0, s>>>(a, keys, ids, counts);
    }
    void find_rows(const NearArrays& a, const Spans& rows, cudaStream_t s) {
        row_kernel<<<blocks(3 * a.piece_count), BLOCK, 0, s>>>(a, rows);
    }
    void test_boxes(const NearArrays& a, const Spans& rows, int tests, Two* pairs, char* flags, cudaStream_t s) {
        box_kernel<<<blocks(tests), BLOCK, 0, s>>>(a, rows, tests, pairs, flags);
    }
    void count_edges(const NearArrays& a, const Two* pairs, int count, int* edges, cudaStream_t s) {
        edge_count_kernel<<<blocks(count), BLOCK, 0, s>>>(a, pairs, count, edges);
    }
    void test_edges(const NearArrays& a, const Two* pairs, int count, const int* first, int tests, Two* edges,
                    char* flags, cudaStream_t s) {
        edge_kernel<<<blocks(tests), BLOCK, 0, s>>>(a, pairs, count, first, tests, edges, flags);
    }
    void count_others(const NearArrays& a, const Two* pairs, const Two* edges, int count, int* others, cudaStream_t s) {
        other_count_kernel<<<blocks(count), BLOCK, 0, s>>>(a, pairs, edges, count, others);
    }
    void share_edges(const NearArrays& a, const Two* pairs, const Two* edges, int count, const int* first, int tests,
                     unsigned long long* shared, cudaStream_t s) {
        share_kernel<<<blocks(tests), BLOCK, 0, s>>>(a, pairs, edges, count, first, tests, shared);
    }
    void mark_sharing(const unsigned long long* shared, int count, char* flags, cudaStream_t s) {
        sharing_kernel<<<blocks(count), BLOCK, 0, s>>>(shared, count, flags);
    }
    void key_pairs(const NearArrays& a, const Two* pairs, const unsigned long long* shared, const int* kept, int count,
                   int piece_bits, unsigned long long* keys, int* lengths, cudaStream_t s) {
        key_kernel<<<blocks(count), BLOCK, 0, s>>>(a, pairs, shared, kept, count, piece_bits, keys, lengths);
    }

}  // namespace bolt::device_near
