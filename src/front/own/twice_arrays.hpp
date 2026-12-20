// The flat arrays of the search for a surface given twice on the device (private to frontend/triangles/optix): read
// by the host side (twice_host.cpp) and the kernels (twice_kernel.cu).
#pragma once
#include "../empty/table_arrays.hpp"

namespace bolt::device_twice {

    using device_walk::V3;

    struct Triangle3 {
        V3 p[3];
    };
    // Pairs a thread of pairs_kernel takes.
    constexpr int PAIRS_A_THREAD = 64;
    struct TwiceArrays {
        const Triangle3* triangles;
        const int* plane;
        int count, planes;
        // How far a triangle's box is grown; the members of numerics() of these names.
        Real grown, overlap, vertex_merge;
        // Each triangle's grown box, and each plane's (three ordered numbers a corner).
        V3 *lo, *hi;
        unsigned *plane_lo, *plane_hi;
    };

    // The boxes of the triangles and of the planes.
    void boxes(const TwiceArrays& a, cudaStream_t s);
    // The triangles in the order of their plane and, within it, of their box's start along the plane's longest side.
    void sort_triangles(const TwiceArrays& a, unsigned long long* keys, unsigned long long* sorted_keys, int* ids,
                        int* sorted_ids, cudaStream_t s);
    // How many of the later ones of its plane start before each sorted triangle's box ends.
    void windows(const TwiceArrays& a, const unsigned long long* keys, const int* ids, long long* counts,
                 cudaStream_t s);
    void running_long_sums(long long* counts, long long* first, int n, cudaStream_t s);
    // Every pair of every window; `found` set where one is a surface given twice.
    void pairs(const TwiceArrays& a, const int* ids, const long long* first, long long total, int* found,
               cudaStream_t s);

}  // namespace bolt::device_twice
