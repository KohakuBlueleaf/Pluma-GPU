// The meshes' facts and their sections by the faces' planes (geometry, mesh_index and slice_mesh) on the device: the
// triangles sorted by mesh, then one thread a pair of a face and a triangle of a mesh it may cut.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "section_arrays.hpp"
#include <climits>
#include <cub/cub.cuh>

namespace bolt::device_section {

    using device_own::TriangleMarks;

    namespace {

        using namespace device_table;

        __device__ unsigned ordered(Real v) {
            const unsigned bits = __float_as_uint(v);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }

        __global__ void mesh_keys_kernel(int n, const TriangleMarks* marks, unsigned* keys, int* ids) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i < n) {
                keys[i] = marks[i].mesh < 0 ? 0u : static_cast<unsigned>(marks[i].mesh) + 1u;
                ids[i] = i;
            }
        }

        // A warp whose triangles are of one mesh (most: a mesh's lie together in the scene) makes its box among its
        // threads, and one of them sends it; the threads of another warp send their own.
        __global__ void mesh_boxes_kernel(int n, const TriangleMarks* marks, const int* transmits, const V3* corners,
                                          unsigned* lo, unsigned* hi, int* glass) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            const int m = i < n ? marks[i].mesh : -1;
            unsigned low[3] = {~0u, ~0u, ~0u}, high[3] = {0, 0, 0};
            int through = INT_MAX;
            if (m >= 0) {
                for (int k = 0; k < 3; ++k) {
                    const V3 p = corners[3 * i + k];
                    const unsigned at[3] = {ordered(p.x), ordered(p.y), ordered(p.z)};
                    for (int c = 0; c < 3; ++c) {
                        low[c] = min(low[c], at[c]);
                        high[c] = max(high[c], at[c]);
                    }
                }
                through = transmits[marks[i].material] != 0 ? i : INT_MAX;
            }
            int one = 0;
            __match_all_sync(0xFFFFFFFFu, m, &one);
            if (one != 0) {
                for (int step = 16; step > 0; step /= 2) {
                    for (int c = 0; c < 3; ++c) {
                        low[c] = min(low[c], __shfl_xor_sync(0xFFFFFFFFu, low[c], step));
                        high[c] = max(high[c], __shfl_xor_sync(0xFFFFFFFFu, high[c], step));
                    }
                    through = min(through, __shfl_xor_sync(0xFFFFFFFFu, through, step));
                }
            }
            if (m < 0 || (one != 0 && threadIdx.x % 32 != 0)) {
                return;
            }
            for (int c = 0; c < 3; ++c) {
                atomicMin(lo + 3 * m + c, low[c]);
                atomicMax(hi + 3 * m + c, high[c]);
            }
            if (through != INT_MAX) {
                atomicMin(glass + m, through);
            }
        }

        __global__ void mesh_starts_kernel(int n, int count, const unsigned* sorted_keys, int* start) {
            const int key = blockIdx.x * THREADS + threadIdx.x;
            if (key >= count) {
                return;
            }
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (sorted_keys[mid] < static_cast<unsigned>(key)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            start[key] = lo;
        }

        __device__ bool before(V3 a, V3 b) {
            if (a.x != b.x) {
                return a.x < b.x;
            }
            if (a.y != b.y) {
                return a.y < b.y;
            }
            return a.z < b.z;
        }
        __device__ __forceinline__ Real distance(const PlaneFlat& p, V3 n, V3 x) {
            const Real d = dot(x - p.origin, n);
            return magnitude(d) <= p.tolerance ? Real(0) : d;
        }
        __device__ __forceinline__ V2 in_plane(const PlaneFlat& p, V3 x) {
            const V3 r = x - p.origin;
            return {dot(r, p.eu) / dot(p.eu, p.eu), dot(r, p.ev) / dot(p.ev, p.ev)};
        }
        // The crossing of an edge, from its end points in one fixed order (slice_mesh).
        __device__ V2 crossing(const PlaneFlat& p, V3 n, V3 a, V3 b) {
            if (before(b, a)) {
                const V3 t = a;
                a = b;
                b = t;
            }
            const Real da = distance(p, n, a), db = distance(p, n, b);
            const Real t = da / (da - db);
            return in_plane(p, a + t * (b - a));
        }

        // The segment of triangle `t` at side +1 or -1 of the plane, if it has one.
        __device__ bool segment(const PlaneFlat& p, const V3* t, int side, SegmentFlat* out) {
            const V3 c = cross(p.eu, p.ev);
            const V3 n = (1 / length(c)) * c;
            bool low[3];
            int below = 0;
            for (int i = 0; i < 3; ++i) {
                const Real d = distance(p, n, t[i]);
                low[i] = side > 0 ? d <= 0 : d < 0;
                below += low[i] ? 1 : 0;
            }
            if (below == 0 || below == 3) {
                return false;
            }
            V2 ends[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3;
                if (low[i] != low[j]) {
                    ends[k++] = crossing(p, n, t[i], t[j]);
                }
            }
            if (ends[0].x == ends[1].x && ends[0].y == ends[1].y) {
                return false;
            }
            const V3 outward = cross(t[1] - t[0], t[2] - t[0]);
            const V3 along = cross(n, outward);
            const V3 one = p.origin + ends[1].x * p.eu + ends[1].y * p.ev;
            const V3 zero = p.origin + ends[0].x * p.eu + ends[0].y * p.ev;
            if (dot(one - zero, along) < 0) {
                const V2 first = ends[0];
                ends[0] = ends[1];
                ends[1] = first;
            }
            *out = {ends[0], ends[1]};
            return true;
        }

        // The job of pair t and the triangle's corners.
        __device__ int job_of(const long long* ends, int job_count, int t) {
            int lo = 0, hi = job_count - 1;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (ends[mid] > t) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            return lo;
        }
        __device__ const V3* triangle_of(const JobFlat* jobs, const long long* ends, const V3* corners,
                                         const int* order, int j, int t) {
            const int n = t - static_cast<int>(j > 0 ? ends[j - 1] : 0);
            return corners + 3 * order[jobs[j].first + n];
        }

        __global__ void count_segments_kernel(const PlaneFlat* planes, const JobFlat* jobs, int job_count,
                                              const long long* ends, const V3* corners, const int* order, int pairs,
                                              int* up, int* down) {
            const long long at = static_cast<long long>(blockIdx.x) * THREADS + threadIdx.x;
            if (at >= pairs) {
                return;
            }
            const int t = static_cast<int>(at), j = job_of(ends, job_count, t);
            const V3* tri = triangle_of(jobs, ends, corners, order, j, t);
            SegmentFlat s;
            up[t] = segment(planes[jobs[j].plane], tri, 1, &s) ? 1 : 0;
            down[t] = segment(planes[jobs[j].plane], tri, -1, &s) ? 1 : 0;
        }

        __global__ void write_segments_kernel(const PlaneFlat* planes, const JobFlat* jobs, int job_count,
                                              const long long* ends, const V3* corners, const int* order, int pairs,
                                              const int* up_at, const int* down_at, SegmentFlat* up, SegmentFlat* down,
                                              int* up_list, int* down_list) {
            const long long at = static_cast<long long>(blockIdx.x) * THREADS + threadIdx.x;
            if (at >= pairs) {
                return;
            }
            const int t = static_cast<int>(at);
            const bool above = up_at[t + 1] != up_at[t], below = down_at[t + 1] != down_at[t];
            if (!above && !below) {
                return;
            }
            const int j = job_of(ends, job_count, t);
            const V3* tri = triangle_of(jobs, ends, corners, order, j, t);
            if (above) {
                segment(planes[jobs[j].plane], tri, 1, up + up_at[t]);
                up_list[up_at[t]] = 2 * j;
            }
            if (below) {
                segment(planes[jobs[j].plane], tri, -1, down + down_at[t]);
                down_list[down_at[t]] = 2 * j + 1;
            }
        }

        int blocks(long long n) {
            return static_cast<int>((n + THREADS - 1) / THREADS);
        }

    }  // namespace

    void mesh_facts(int n, int meshes, const TriangleMarks* marks, const int* transmits, const V3* corners,
                    unsigned* keys, unsigned* sorted_keys, int* ids, int* order, int* start, unsigned* lo, unsigned* hi,
                    int* glass, cudaStream_t s) {
        mesh_keys_kernel<<<blocks(n), THREADS, 0, s>>>(n, marks, keys, ids);
        int bits = 1;
        while (bits < 32 && (1u << bits) <= static_cast<unsigned>(meshes)) {
            ++bits;
        }
        std::size_t bytes = 0;
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, ids, order, n, 0, bits, s),
            "the meshes' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted_keys, ids, order, n, 0, bits, s),
            "the meshes' sort");
        const std::size_t corner = 3 * static_cast<std::size_t>(meshes) * sizeof(unsigned);
        cudaMemsetAsync(lo, 0xFF, corner, s);
        cudaMemsetAsync(hi, 0, corner, s);
        // 0x7F bytes: past any triangle's number.
        cudaMemsetAsync(glass, 0x7F, static_cast<std::size_t>(meshes) * sizeof(int), s);
        mesh_boxes_kernel<<<blocks(n), THREADS, 0, s>>>(n, marks, transmits, corners, lo, hi, glass);
        mesh_starts_kernel<<<blocks(meshes + 2), THREADS, 0, s>>>(n, meshes + 2, sorted_keys, start);
    }
    void count_segments(const PlaneFlat* planes, const JobFlat* jobs, int job_count, const long long* ends,
                        const V3* corners, const int* order, int pairs, int* up, int* down, cudaStream_t s) {
        count_segments_kernel<<<blocks(pairs), THREADS, 0, s>>>(planes, jobs, job_count, ends, corners, order, pairs,
                                                                up, down);
    }
    void write_segments(const PlaneFlat* planes, const JobFlat* jobs, int job_count, const long long* ends,
                        const V3* corners, const int* order, int pairs, const int* up_at, const int* down_at,
                        SegmentFlat* up, SegmentFlat* down, int* up_list, int* down_list, cudaStream_t s) {
        write_segments_kernel<<<blocks(pairs), THREADS, 0, s>>>(planes, jobs, job_count, ends, corners, order, pairs,
                                                                up_at, down_at, up, down, up_list, down_list);
    }
}  // namespace bolt::device_section
