// The flat arrays of the meshes' facts and sections on the device (private to frontend/triangles/optix): read by the
// host side (section_host.cpp) and the kernels (section_kernel.cu).
#pragma once
#include "../empty/table_arrays.hpp"
#include "kept_arrays.hpp"

namespace bolt::device_section {

    using device_walk::V2;
    using device_walk::V3;

    // A face's plane: origin and axes, and the distance within which a point is on it.
    struct PlaneFlat {
        V3 origin, eu, ev;
        Real tolerance;
    };
    // A plane and a mesh it may cut: the mesh's triangles are order[first .. first + count).
    struct JobFlat {
        int plane, first, count;
    };
    struct SegmentFlat {
        V2 a, b;
    };

    // The triangles in the order of their mesh (those of none first), mesh m from start[m + 1] to start[m + 2];
    // each mesh's box (three ordered numbers a corner) and first transmitting triangle.
    void mesh_facts(int n, int meshes, const device_own::TriangleMarks* marks, const int* transmits, const V3* corners,
                    unsigned* keys, unsigned* sorted_keys, int* ids, int* order, int* start, unsigned* lo, unsigned* hi,
                    int* glass, cudaStream_t s);
    // Pair t is a triangle of the job j with ends[j - 1] <= t < ends[j]. `up` and `down`: 1 where it crosses the
    // plane at +0, at -0.
    void count_segments(const PlaneFlat* planes, const JobFlat* jobs, int job_count, const long long* ends,
                        const V3* corners, const int* order, int pairs, int* up, int* down, cudaStream_t s);
    // The segments, and of each its list: 2 j of job j at +0, 2 j + 1 at -0.
    void write_segments(const PlaneFlat* planes, const JobFlat* jobs, int job_count, const long long* ends,
                        const V3* corners, const int* order, int pairs, const int* up_at, const int* down_at,
                        SegmentFlat* up, SegmentFlat* down, int* up_list, int* down_list, cudaStream_t s);

}  // namespace bolt::device_section
