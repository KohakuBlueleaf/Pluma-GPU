// The sections' segments made into convex polygons on the device (private to frontend/triangles/optix): its arrays,
// read by the host side (polygons_host.cpp) and the kernels (polygons_kernel.cu).
#pragma once
#include "bolt/frontend/triangles/blocked.hpp"
#include "section_arrays.hpp"

namespace bolt::device_section {

    // The segments of every list: list 2 j is job j's at +0 of its plane, list 2 j + 1 at -0.
    struct Segments {
        const SegmentFlat* at;
        const int* list;
        int count, jobs;
    };
    // By job the face it is of; by face the corners of its polygon in (s, t), counter-clockwise.
    struct Outlines {
        const int* face;
        const int* first;
        const V2* corners;
    };
    // What one segment is over one slab, a strip between two abscissae next to each other of a list's ends.
    struct SlabCut {
        Real y0, y1;
        int turn;
    };
    struct Trapezoid {
        V2 v[4];
        int corners, list;
        Real x0, x1;
    };
    struct PolygonArrays {
        Segments in;
        Outlines outline;
        Real vertex_merge;
        // The segments' ends sorted by list and abscissa; place[i]: the different ones before end i; those.
        const unsigned long long* end_keys;
        const int* place;
        const unsigned long long* ends;
        // By segment its first slab and the first of its cuts.
        int* slab;
        const int* cut_first;
        SlabCut* cuts;
        // The cuts sorted by slab and height; the sums of their turns; the trapezoid over cut i, kept where
        // kept_at[i + 1] > kept_at[i]; the kept ones in order.
        const unsigned long long* cut_keys;
        const int* order;
        const int* winding;
        const int* kept_at;
        Trapezoid* trapezoids;
        int cut_count;
        // By list its first trapezoid; by trapezoid of a list at +0 the first of those at -0 it may meet, and the
        // first of its pairs.
        int* list_first;
        int* from;
        const int* pair_first;
    };

    void end_keys(const PolygonArrays& a, unsigned long long* keys, int* ids, cudaStream_t s);
    void mark_ends(const PolygonArrays& a, int* first_of_kind, cudaStream_t s);
    void take_ends(const PolygonArrays& a, unsigned long long* ends, cudaStream_t s);
    void count_cuts(const PolygonArrays& a, int* counts, cudaStream_t s);
    void write_cuts(const PolygonArrays& a, unsigned long long* keys, int* ids, cudaStream_t s);
    void take_turns(const PolygonArrays& a, int* turns, cudaStream_t s);
    void mark_trapezoids(const PolygonArrays& a, int* kept, cudaStream_t s);
    void write_trapezoids(const PolygonArrays& a, cudaStream_t s);
    void count_pairs(const PolygonArrays& a, int* counts, cudaStream_t s);
    // By pair the corners of what its two trapezoids share inside the face (0: nothing) and 1 where they do; *full
    // set where a polygon outgrows its room.
    void count_corners(const PolygonArrays& a, int pairs, int* corners, int* some, int* full, cudaStream_t s);
    void write_polygons(const PolygonArrays& a, int pairs, const int* corner_at, const int* polygon_at, V2* corners,
                        int* corner_first, int* job_first, cudaStream_t s);

    // made.polygon_first, corner_first and corners from the segments; false (nothing to read) where a polygon
    // outgrows its room or the pairs are too many to number.
    bool section_polygons(const Segments& segments, const std::vector<SectionFace>& faces,
                          const std::vector<JobFlat>& jobs, MadeSections& made, cudaStream_t s);

}  // namespace bolt::device_section
