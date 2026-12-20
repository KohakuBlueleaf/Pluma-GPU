// The search for a surface given twice on the device: the triangles sorted by plane and place, each one's window of
// candidates counted, and the pairs of all windows shared out evenly over the threads.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "../polygon_clip.cuh"
#include "twice_arrays.hpp"
#include <cub/cub.cuh>

namespace bolt::device_twice {

    namespace {

        using namespace device_table;

        // A number's bits turned so that unsigned order is the numbers' order.
        __device__ unsigned ordered(Real v) {
            const unsigned bits = __float_as_uint(v);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }
        __device__ Real number(unsigned bits) {
            return __uint_as_float((bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits);
        }
        __device__ __forceinline__ Real along(V3 v, int axis) {
            return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
        }
        // The longest side of plane g's box.
        __device__ int axis_of(const TwiceArrays& a, int g) {
            int axis = 0;
            Real longest = 0;
            for (int k = 0; k < 3; ++k) {
                const Real side = number(a.plane_hi[3 * g + k]) - number(a.plane_lo[3 * g + k]);
                if (k == 0 || side > longest) {
                    longest = side;
                    axis = k;
                }
            }
            return axis;
        }

        __global__ void boxes_kernel(TwiceArrays a) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= a.count) {
                return;
            }
            const Triangle3 t = a.triangles[i];
            const V3 lo{least(t.p[0].x, least(t.p[1].x, t.p[2].x)) - a.grown,
                        least(t.p[0].y, least(t.p[1].y, t.p[2].y)) - a.grown,
                        least(t.p[0].z, least(t.p[1].z, t.p[2].z)) - a.grown};
            const V3 hi{most(t.p[0].x, most(t.p[1].x, t.p[2].x)) + a.grown,
                        most(t.p[0].y, most(t.p[1].y, t.p[2].y)) + a.grown,
                        most(t.p[0].z, most(t.p[1].z, t.p[2].z)) + a.grown};
            a.lo[i] = lo;
            a.hi[i] = hi;
            const int g = a.plane[i];
            for (int k = 0; k < 3; ++k) {
                atomicMin(a.plane_lo + 3 * g + k, ordered(along(lo, k)));
                atomicMax(a.plane_hi + 3 * g + k, ordered(along(hi, k)));
            }
        }

        __global__ void keys_kernel(TwiceArrays a, unsigned long long* keys, int* ids) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i < a.count) {
                const int g = a.plane[i];
                keys[i] = (static_cast<unsigned long long>(g) << 32) | ordered(along(a.lo[i], axis_of(a, g)));
                ids[i] = i;
            }
        }

        __global__ void windows_kernel(TwiceArrays a, const unsigned long long* keys, const int* ids,
                                       long long* counts) {
            const int at = blockIdx.x * THREADS + threadIdx.x;
            if (at >= a.count) {
                return;
            }
            const int i = ids[at], g = a.plane[i];
            const unsigned long long end =
                (static_cast<unsigned long long>(g) << 32) | ordered(along(a.hi[i], axis_of(a, g)));
            // The first place after `at` whose key passes the box's end.
            int lo = at + 1, hi = a.count;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (keys[mid] <= end) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            counts[at] = lo - at - 1;
        }

        // The triangle in the plane coordinates of the frame (o, t1, t2), counter-clockwise.
        __device__ void flattened(const Triangle3& t, V3 o, V3 t1, V3 t2, V2* out) {
            for (int k = 0; k < 3; ++k) {
                const V3 d = t.p[k] - o;
                out[k] = {dot(d, t1), dot(d, t2)};
            }
            if (signed_area(out, 3) < 0) {
                const V2 first = out[0];
                out[0] = out[2];
                out[2] = first;
            }
        }
        __device__ V3 unit(V3 v) {
            return (1 / length(v)) * v;
        }

        // refuse_invalid's overlap of triangles i < j of one plane.
        __device__ bool twice(const TwiceArrays& a, int i, int j) {
            const Triangle3 ta = a.triangles[i], tb = a.triangles[j];
            const V3 ma = unit(cross(ta.p[1] - ta.p[0], ta.p[2] - ta.p[0]));
            const V3 mb = unit(cross(tb.p[1] - tb.p[0], tb.p[2] - tb.p[0]));
            if (dot(mb, ma) <= 0) {
                return false;  // facing the other way: each just behind its plane
            }
            const V3 t1 = unit(ta.p[1] - ta.p[0]), t2 = cross(ma, t1);
            V2 pa[3], pb[3];
            flattened(ta, ta.p[0], t1, t2, pa);
            flattened(tb, ta.p[0], t1, t2, pb);
            const Real area_a = magnitude(signed_area(pa, 3)), area_b = magnitude(signed_area(pb, 3));
            constexpr int ROOM = 12;
            V2 one[ROOM], two[ROOM];
            V2* from = one;
            V2* to = two;
            int n = 3;
            for (int k = 0; k < 3; ++k) {
                from[k] = pa[k];
            }
            bool over = false;
            for (int k = 0; k < 3 && n > 0; ++k) {
                n = clip(from, n, left_of(pb[k], pb[(k + 1) % 3]), false, to, ROOM, a.vertex_merge, &over);
                V2* swap = from;
                from = to;
                to = swap;
            }
            const Real common = signed_area(from, n);
            return common > 0 && common > a.overlap * least(area_a, area_b);
        }

        __global__ void pairs_kernel(TwiceArrays a, const int* ids, const long long* first, long long total,
                                     int* found) {
            const long long t = static_cast<long long>(blockIdx.x) * THREADS + threadIdx.x;
            long long k = t * PAIRS_A_THREAD;
            if (k >= total || *found != 0) {
                return;
            }
            // The sorted triangle whose window holds pair k: the last with first[at] <= k.
            int lo = 0, hi = a.count;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                if (first[mid] <= k) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            int at = lo;
            const long long stop = k + PAIRS_A_THREAD < total ? k + PAIRS_A_THREAD : total;
            for (; k < stop; ++k) {
                while (k >= first[at + 1]) {
                    ++at;
                }
                const int i = ids[at], j = ids[at + 1 + static_cast<int>(k - first[at])];
                const V3 alo = a.lo[i], ahi = a.hi[i], blo = a.lo[j], bhi = a.hi[j];
                if (blo.x > ahi.x || alo.x > bhi.x || blo.y > ahi.y || alo.y > bhi.y || blo.z > ahi.z ||
                    alo.z > bhi.z) {
                    continue;
                }
                if (twice(a, i < j ? i : j, i < j ? j : i)) {
                    atomicExch(found, 1);
                    return;
                }
            }
        }

        int blocks(long long n) {
            return static_cast<int>((n + THREADS - 1) / THREADS);
        }

    }  // namespace

    void boxes(const TwiceArrays& a, cudaStream_t s) {
        const std::size_t bytes = 3 * static_cast<std::size_t>(a.planes) * sizeof(unsigned);
        cudaMemsetAsync(a.plane_lo, 0xFF, bytes, s);
        cudaMemsetAsync(a.plane_hi, 0, bytes, s);
        boxes_kernel<<<blocks(a.count), THREADS, 0, s>>>(a);
    }
    void sort_triangles(const TwiceArrays& a, unsigned long long* keys, unsigned long long* sorted_keys, int* ids,
                        int* sorted_ids, cudaStream_t s) {
        keys_kernel<<<blocks(a.count), THREADS, 0, s>>>(a, keys, ids);
        int bits = 32;
        while (bits < 64 && (1ULL << (bits - 32)) < static_cast<unsigned long long>(a.planes)) {
            ++bits;
        }
        std::size_t bytes = 0;
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, ids, sorted_ids, a.count, 0, bits, s),
            "the triangles' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted_keys, ids, sorted_ids,
                                                           a.count, 0, bits, s),
                           "the triangles' sort");
    }
    void windows(const TwiceArrays& a, const unsigned long long* keys, const int* ids, long long* counts,
                 cudaStream_t s) {
        windows_kernel<<<blocks(a.count), THREADS, 0, s>>>(a, keys, ids, counts);
    }
    void running_long_sums(long long* counts, long long* first, int n, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, first, n, s), "the windows' room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceScan::ExclusiveSum(scratch.data, bytes, counts, first, n, s), "the windows");
    }
    void pairs(const TwiceArrays& a, const int* ids, const long long* first, long long total, int* found,
               cudaStream_t s) {
        const long long threads = (total + PAIRS_A_THREAD - 1) / PAIRS_A_THREAD;
        pairs_kernel<<<blocks(threads), THREADS, 0, s>>>(a, ids, first, total, found);
    }

}  // namespace bolt::device_twice
