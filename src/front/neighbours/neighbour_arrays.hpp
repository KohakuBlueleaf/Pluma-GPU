// The flat arrays of the pieces' neighbours on the device (private to frontend/triangles/optix/neighbours): plain
// structures read by the host side (neighbours_host.cpp) and the kernels (neighbours.cu). A bin is a grid cell of a
// face; the pieces of bin b are order[bin_start[b] .. bin_start[b + 1]).
#pragma once
#include "../device_steps.hpp"
#include "../pieces/piece_arrays.hpp"

namespace bolt::device_near {

    using device_steps::Two;
    using device_walk::V2;
    using device_walk::V3;

    // A face: its plane, its grid, its first bin and a length none of its edges reaches.
    struct NearFace {
        V3 origin, eu, ev;
        Real unit;
        int nu, nv, bins;
    };
    struct NearArrays {
        device_pieces::PieceOut in;
        const NearFace* faces;
        int piece_count, corner_count;
        // Each piece's first corner (one more at the end), and by corner its piece and polygon.
        int* piece_corner;
        int* corner_piece;
        int* corner_polygon;
        // By piece, the box of its corners as ordered bits: lo, then hi.
        unsigned* box;
        const int* bin_start;
        const int* order;
        Real edge;  // numerics' neighbour_edge
    };
    // The parts of a list an item stands for: from `from` on.
    struct Spans {
        int *from, *count, *first;
    };

    void place_corners(const NearArrays& a, int polygon_count, cudaStream_t s);
    // Each piece's bin as its key, and the bins' pieces counted.
    void find_bins(const NearArrays& a, unsigned long long* keys, int* ids, int* counts, cudaStream_t s);
    // A piece's three rows of three bins around its own, each one stretch of `order`.
    void find_rows(const NearArrays& a, const Spans& rows, cudaStream_t s);
    // A thread a piece and one of those bins' pieces: the pair, chosen where their boxes meet.
    void test_boxes(const NearArrays& a, const Spans& rows, int tests, Two* pairs, char* flags, cudaStream_t s);
    // The corners of piece a of each pair; a thread a pair and edge of a: chosen where it meets b's box.
    void count_edges(const NearArrays& a, const Two* pairs, int count, int* edges, cudaStream_t s);
    void test_edges(const NearArrays& a, const Two* pairs, int count, const int* first, int tests, Two* edges,
                    char* flags, cudaStream_t s);
    // The corners of piece b of each of those; a thread an edge of a and one of b: what they share added to its pair,
    // in 2^-SHARE_BITS of the face's unit (integers: no order of the sum shows).
    constexpr int SHARE_BITS = 40;
    void count_others(const NearArrays& a, const Two* pairs, const Two* edges, int count, int* others, cudaStream_t s);
    void share_edges(const NearArrays& a, const Two* pairs, const Two* edges, int count, const int* first, int tests,
                     unsigned long long* shared, cudaStream_t s);
    // The pairs that share some, and their keys (a, whether of another part, b) and lengths.
    void mark_sharing(const unsigned long long* shared, int count, char* flags, cudaStream_t s);
    void key_pairs(const NearArrays& a, const Two* pairs, const unsigned long long* shared, const int* kept, int count,
                   int piece_bits, unsigned long long* keys, int* lengths, cudaStream_t s);

}  // namespace bolt::device_near
