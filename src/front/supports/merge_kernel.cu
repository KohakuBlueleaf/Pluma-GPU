// The contact classes' polygons joined (backend/interface, merge_convex) on the device, in rounds: the shared
// edges listed, each pair joined and tried, then every pair that both its polygons pick joined at once. The host
// joins one pair at a time, so the polygons it ends with may differ; their area does not.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "merge_arrays.hpp"
#include <cub/cub.cuh>

namespace bolt::device_merge {

    namespace {

        using namespace device_table;

        __device__ bool overlap(V2 alo, V2 ahi, V2 blo, V2 bhi) {
            return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y;
        }

        // The sort's key: the set above, below it the bits of a place along (1, the golden ratio's conjugate), an
        // irrational slope, so that the edges of a grid do not share places; turned so that unsigned order is the
        // numbers' order.
        __device__ unsigned long long place_key(int set, Real place) {
            unsigned bits = __float_as_uint(place);
            bits = (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
            return (static_cast<unsigned long long>(set) << 32) | bits;
        }
        __device__ Real place_of(unsigned long long key) {
            const unsigned bits = static_cast<unsigned>(key);
            return __uint_as_float((bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits);
        }

        __global__ void edge_keys_kernel(MergeArrays m, unsigned long long* keys, int* corners) {
            const int a = blockIdx.x * THREADS + threadIdx.x;
            if (a >= m.polygon_count) {
                return;
            }
            const int n = m.size[a];
            const V2* p = m.v + m.first[a];
            for (int i = 0; i < n; ++i) {
                const V2 mid = Real(0.5f) * (p[i] + p[(i + 1) % n]);
                const int c = m.first[a] + i;
                keys[c] = place_key(m.set[a], mid.x + Real(0.6180339887f) * mid.y);
                corners[c] = c;
                m.owner[c] = a;
            }
        }

        // The shared whole edges of the sorted edge k with those of later polygons, each given to `take`.
        template <class Take>
        __device__ void shared_edges(const MergeArrays& m, const unsigned long long* keys, const int* corners, int k,
                                     Take take) {
            const int c = corners[k];
            const int a = m.owner[c];
            const int np = m.size[a], i = c - m.first[a];
            const V2* p = m.v + m.first[a];
            const V2 pa = p[i], pb = p[(i + 1) % np];
            V2 alo, ahi;
            bool boxed = false;
            const Real here = place_of(keys[k]), window = m.window[a];
            for (int way = -1; way <= 1; way += 2) {
                for (int l = k + way; l >= 0 && l < m.corner_count; l += way) {
                    if ((keys[l] >> 32) != (keys[k] >> 32) || magnitude(place_of(keys[l]) - here) > window) {
                        break;
                    }
                    const int d = corners[l];
                    const int b = m.owner[d];
                    if (b <= a || (!m.active[a] && !m.active[b])) {
                        continue;
                    }
                    const int nq = m.size[b], j = d - m.first[b];
                    const V2* q = m.v + m.first[b];
                    const V2 qb = q[j], qa = q[(j + 1) % nq];
                    const V2 d1 = qa - pa, d2 = qb - pb;
                    // The exact test is made with the two polygons' size: a first look with the window.
                    if (magnitude(d1.x) > window || magnitude(d1.y) > window) {
                        continue;
                    }
                    if (!boxed) {
                        bounds(p, np, alo, ahi);
                        boxed = true;
                    }
                    V2 blo, bhi;
                    bounds(q, nq, blo, bhi);
                    if (!overlap(alo, ahi, blo, bhi)) {
                        continue;
                    }
                    const Real tol =
                        m.vertex_merge * most(most(ahi.x - alo.x, ahi.y - alo.y), most(bhi.x - blo.x, bhi.y - blo.y));
                    if (dot(d1, d1) <= tol * tol && dot(d2, d2) <= tol * tol) {
                        take(SharedEdge{a, b, i, j});
                    }
                }
            }
        }

        __global__ void count_edges_kernel(MergeArrays m, const unsigned long long* keys, const int* corners,
                                           int* counts) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k >= m.corner_count) {
                return;
            }
            int count = 0;
            shared_edges(m, keys, corners, k, [&](const SharedEdge&) { ++count; });
            counts[k] = count;
        }
        __global__ void write_edges_kernel(MergeArrays m, const unsigned long long* keys, const int* corners,
                                           const int* at, SharedEdge* edges) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k >= m.corner_count || at[k] == at[k + 1]) {
                return;
            }
            int to = at[k];
            shared_edges(m, keys, corners, k, [&](const SharedEdge& e) { edges[to++] = e; });
        }

        __global__ void join_rooms_kernel(MergeArrays m, const SharedEdge* edges, int count, int* rooms) {
            const int e = blockIdx.x * THREADS + threadIdx.x;
            if (e < count) {
                rooms[e] = m.size[edges[e].a] + m.size[edges[e].b] - 2;
            }
        }

        // The union of the two as one polygon in `out`, the corners on a line with their neighbours left out;
        // 0 where it is not convex or would not keep the two's area.
        __global__ void join_kernel(MergeArrays m, const SharedEdge* edges, int count, const int* at, V2* scratch,
                                    int* joined) {
            const int e = blockIdx.x * THREADS + threadIdx.x;
            if (e >= count) {
                return;
            }
            joined[e] = 0;
            const SharedEdge s = edges[e];
            const int np = m.size[s.a], nq = m.size[s.b];
            const V2* p = m.v + m.first[s.a];
            const V2* q = m.v + m.first[s.b];
            V2* out = scratch + at[e];
            int n = 0;
            for (int k = 1; k <= np; ++k) {
                out[n++] = p[(s.i + k) % np];
            }
            for (int k = 2; k < nq; ++k) {
                out[n++] = q[(s.j + k) % nq];
            }
            V2 alo, ahi, blo, bhi;
            bounds(p, np, alo, ahi);
            bounds(q, nq, blo, bhi);
            const Real tol =
                m.collinear * most(most(ahi.x, bhi.x) - least(alo.x, blo.x), most(ahi.y, bhi.y) - least(alo.y, blo.y));
            bool changed = true;
            while (changed && n >= 3) {
                changed = false;
                for (int k = 0; k < n; ++k) {
                    const V2 a = out[(k + n - 1) % n], b = out[k], c = out[(k + 1) % n];
                    const V2 d = c - a;
                    const Real len = sqrtf(dot(d, d));
                    if (!(len > 0)) {
                        return;
                    }
                    const Real side = cross(d, b - a) / len;
                    if (side > tol) {
                        return;
                    }
                    if (side >= -tol) {
                        for (int l = k + 1; l < n; ++l) {
                            out[l - 1] = out[l];
                        }
                        --n;
                        changed = true;
                        break;
                    }
                }
            }
            if (n < 3) {
                return;
            }
            const Real ap = magnitude(signed_area(p, np)), aq = magnitude(signed_area(q, nq));
            if (magnitude(magnitude(signed_area(out, n)) - (ap + aq)) > m.sliver * least(ap, aq)) {
                return;
            }
            joined[e] = n;
        }

        // The order in which edges are preferred: the pair's numbers mixed, so that a chain of polygons joins
        // many pairs a round and not one; the edge's place breaks ties.
        __device__ unsigned long long key_of(const SharedEdge& s, int e) {
            unsigned h = static_cast<unsigned>(s.a) * 0x9E3779B1u ^ static_cast<unsigned>(s.b) * 0x85EBCA77u;
            h ^= h >> 15;
            h *= 0x2C1B3C6Du;
            h ^= h >> 13;
            return (static_cast<unsigned long long>(h) << 32) | static_cast<unsigned>(e);
        }

        __global__ void pick_kernel(int* active, const SharedEdge* edges, int count, const int* joined,
                                    unsigned long long* best) {
            const int e = blockIdx.x * THREADS + threadIdx.x;
            if (e >= count || joined[e] == 0) {
                return;
            }
            const unsigned long long key = key_of(edges[e], e);
            atomicMin(best + edges[e].a, key);
            atomicMin(best + edges[e].b, key);
            active[edges[e].a] = 1;
            active[edges[e].b] = 1;
        }
        __global__ void take_kernel(const SharedEdge* edges, int count, const int* joined,
                                    const unsigned long long* best, int* take, int* taken) {
            const int e = blockIdx.x * THREADS + threadIdx.x;
            if (e >= count || joined[e] == 0) {
                return;
            }
            const SharedEdge s = edges[e];
            const unsigned long long key = key_of(s, e);
            if (best[s.a] == key && best[s.b] == key) {
                take[s.a] = e;
                take[s.b] = -2;
                atomicAdd(taken, 1);
            }
        }

        __global__ void new_sizes_kernel(MergeArrays m, const int* take, const int* joined, int* sizes) {
            const int a = blockIdx.x * THREADS + threadIdx.x;
            if (a < m.polygon_count) {
                sizes[a] = take[a] >= 0 ? joined[take[a]] : take[a] == -2 ? 0 : m.size[a];
            }
        }
        __global__ void write_polygons_kernel(MergeArrays m, const int* take, const int* at, const V2* scratch,
                                              const int* new_first, const int* sizes, V2* out) {
            const int a = blockIdx.x * THREADS + threadIdx.x;
            if (a >= m.polygon_count) {
                return;
            }
            const V2* from = take[a] >= 0 ? scratch + at[take[a]] : m.v + m.first[a];
            for (int k = 0; k < sizes[a]; ++k) {
                out[new_first[a] + k] = from[k];
            }
        }

        int blocks(int n) {
            return (n + THREADS - 1) / THREADS;
        }

    }  // namespace

    void sort_edges(const MergeArrays& m, unsigned long long* keys, unsigned long long* sorted_keys, int* corners,
                    int* sorted_corners, cudaStream_t s) {
        edge_keys_kernel<<<blocks(m.polygon_count), THREADS, 0, s>>>(m, keys, corners);
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, corners, sorted_corners,
                                                           m.corner_count, 0, 64, s),
                           "the edges' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted_keys, corners,
                                                           sorted_corners, m.corner_count, 0, 64, s),
                           "the edges' sort");
    }
    void count_edges(const MergeArrays& m, const unsigned long long* keys, const int* corners, int* counts,
                     cudaStream_t s) {
        count_edges_kernel<<<blocks(m.corner_count), THREADS, 0, s>>>(m, keys, corners, counts);
    }
    void write_edges(const MergeArrays& m, const unsigned long long* keys, const int* corners, const int* at,
                     SharedEdge* edges, cudaStream_t s) {
        write_edges_kernel<<<blocks(m.corner_count), THREADS, 0, s>>>(m, keys, corners, at, edges);
    }
    void join_rooms(const MergeArrays& m, const SharedEdge* edges, int count, int* rooms, cudaStream_t s) {
        join_rooms_kernel<<<blocks(count), THREADS, 0, s>>>(m, edges, count, rooms);
    }
    void join_edges(const MergeArrays& m, const SharedEdge* edges, int count, const int* at, V2* scratch, int* joined,
                    cudaStream_t s) {
        join_kernel<<<blocks(count), THREADS, 0, s>>>(m, edges, count, at, scratch, joined);
    }
    void match_edges(const MergeArrays& m, const SharedEdge* edges, int count, const int* joined,
                     unsigned long long* best, int* take, int* taken, cudaStream_t s) {
        // All bits set: no edge picked; take of all bits set is -1.
        cudaMemsetAsync(best, 0xFF, static_cast<std::size_t>(m.polygon_count) * sizeof(*best), s);
        cudaMemsetAsync(take, 0xFF, static_cast<std::size_t>(m.polygon_count) * sizeof(*take), s);
        cudaMemsetAsync(taken, 0, sizeof(*taken), s);
        cudaMemsetAsync(m.active, 0, static_cast<std::size_t>(m.polygon_count) * sizeof(*m.active), s);
        pick_kernel<<<blocks(count), THREADS, 0, s>>>(m.active, edges, count, joined, best);
        take_kernel<<<blocks(count), THREADS, 0, s>>>(edges, count, joined, best, take, taken);
    }
    void new_sizes(const MergeArrays& m, const int* take, const int* joined, int* sizes, cudaStream_t s) {
        new_sizes_kernel<<<blocks(m.polygon_count), THREADS, 0, s>>>(m, take, joined, sizes);
    }
    void write_polygons(const MergeArrays& m, const int* take, const int* at, const V2* scratch, const int* new_first,
                        const int* sizes, V2* out, cudaStream_t s) {
        write_polygons_kernel<<<blocks(m.polygon_count), THREADS, 0, s>>>(m, take, at, scratch, new_first, sizes, out);
    }

}  // namespace bolt::device_merge
