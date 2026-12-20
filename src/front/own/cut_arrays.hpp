// The flat arrays of the triangles' cut on the device (private to frontend/triangles/optix): plain structures read by
// the host side (cut_host.cpp) and the kernels (cut_kernel.cu).
#pragma once
#include "../empty/table_arrays.hpp"

namespace bolt::device_own {

    using device_walk::V3;

    // The most faces of a region: a triangle cut by each has three corners more.
    constexpr int FACES_ROOM = 24;

    struct FlatTriangle {
        V3 p[3];
        int two_sided;
    };
    struct FlatFace {
        V3 normal, point, base, along, outward;
        Real sign, turn, half;
    };
    struct FlatRegion {
        int face, faces, thin;
    };
    // As CutPiece (ownership.hpp).
    struct FlatPiece {
        V3 p[3];
        Real area;
        int triangle, region, face, flipped;
    };
    struct CutArrays {
        // The scene's triangles (DeviceTriangles): three corners each, and whether two-sided.
        const V3* corners;
        const int* two_sided;
        const FlatRegion* regions;
        const FlatFace* faces;
        int triangle_count, region_count;
        Real tolerance, sliver, unowned;
    };

    // The pieces of each triangle counted, the areas it keeps, drops and leaves to no cell; bit 1 of `refused` set
    // where the host must say why, bit 2 where no cell owns more of a triangle than the share `unowned`.
    void count_pieces(const CutArrays& cut, int* counts, Real* owned, Real* dropped, Real* gaps, int* refused,
                      cudaStream_t s);
    // *sum: the sum of n areas.
    void sum_areas(const Real* areas, int n, Real* sum, cudaStream_t s);
    // The pieces, those of triangle i from first[i].
    void write_pieces(const CutArrays& cut, const int* first, FlatPiece* pieces, cudaStream_t s);

}  // namespace bolt::device_own
