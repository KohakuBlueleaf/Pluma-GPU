// The flat arrays of the cells' pieces made and kept on the device (private to frontend/triangles/optix): read by the
// host side (kept_host.cpp) and the kernels (kept_kernel.cu).
#pragma once
#include "cut_arrays.hpp"

namespace bolt::device_own {

    using device_walk::V2;

    // A face's two coordinates: of a box about its centre along two of its axes with their half extents, else from the
    // face's origin along its edges.
    struct FaceAxes {
        V3 base, u, v;
        Real hu, hv;
        int box;
    };
    // A piece the host reads, as Ownership holds it (ownership.hpp, Piece), and its place in its cell.
    struct FlatSome {
        V3 p[3];
        V3 t1, t2, m;
        V2 st[3];
        Real area;
        int triangle, region, place, face, two_sided;
    };
    // By triangle: its material, its mesh, its Parent (-1: none is read), and the hash of what its pieces take of it.
    struct TriangleMarks {
        int material, mesh, parent;
        unsigned long long hash;
    };
    // By material: the walk's piece flags it gives, whether the host reads its pieces, its hash.
    struct MaterialMarks {
        int flags, read;
        unsigned long long hash;
    };
    struct KeptArrays {
        // The cut's pieces, the cells' order of them and each cell's first; the scene's triangles.
        const FlatPiece* cut;
        const int* order;
        const int* start;
        const V3* corners;
        const int* two_sided;
        const TriangleMarks* marks;
        const MaterialMarks* materials;
        const V3* origins;  // by region
        const FlatRegion* regions;
        const FaceAxes* faces;
        int total, material_count;
        unsigned long long seed;
        // Written: the walk's pieces, three corners each (not numbers for one in a face), their triangles and areas;
        // whether the host reads it; by cell the sum of the other pieces' hashes, by cell and material its use.
        device_walk::Piece* pieces;
        V3* vertices;
        int* triangles;
        Real* areas;
        unsigned char* read;
        unsigned long long* sums;
        int* used;
    };

    // order: the pieces by region, a region's in their own order; start[r] the first of region r, start[regions] all.
    void order_by_region(const FlatPiece* pieces, int total, int regions, unsigned* keys, unsigned* sorted_keys,
                         int* ids, int* order, int* start, cudaStream_t s);
    // Every piece written (one thread a piece); then list[0 .. *count) the pieces the host reads, in order.
    void keep_pieces(const KeptArrays& a, int* list, int* count, cudaStream_t s);
    // The `count` pieces of the list: their faces' coordinates written, and themselves as the host reads them.
    void keep_some(const KeptArrays& a, const int* list, int count, FlatSome* some, cudaStream_t s);
    // The pieces' plane numbers from their triangles'.
    void write_planes(const int* plane, const int* triangles, int total, device_walk::Piece* pieces, cudaStream_t s);
    // number[k]: the plane number of triangle of[k].
    void take_planes(const int* plane, const int* of, int count, int* number, cudaStream_t s);
    // The flag BACK_ACROSS set on the pieces listed.
    void mark_across(const int* list, int count, device_walk::Piece* pieces, cudaStream_t s);

}  // namespace bolt::device_own
