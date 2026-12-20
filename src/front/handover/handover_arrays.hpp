// The flat arrays of the hand-over on the device (private to frontend/triangles/optix/handover): plain structures read
// by the host side (handover_host.cpp) and the kernels (handover_kernel.cu).
#pragma once
#include "../device_steps.hpp"
#include "../pieces/piece_arrays.hpp"

namespace bolt::device_hand {

    using device_walk::V3;

    struct Axes {
        V3 t1, t2, m;
    };
    // A pair of frames a part sends light through, one way: the sending face's and the receiving face's, their K, its
    // first bin (a bin a sending and receiving square) and its first row (a row a sending square).
    struct Pattern {
        Axes from, to;
        int send, receive, bins, rows, points;
    };
    // A part: the face of its side a, and the patterns of its two sides (-1: exposed).
    struct HandPart {
        int face_a, pattern[2];
    };
    struct HandArrays {
        device_pieces::PieceOut in;
        int piece_count;
        const HandPart* parts;
        const Pattern* patterns;
        const int* face_squares;  // by face, its cell's K^2
        // Each pattern's first lattice point (one more at the end), and by pattern what its rows hold: the share of
        // each bin in quarters of a lattice point, the bins that hold some, each row's first of those.
        const int* point_first;
        int pattern_count, point_count, bin_count, row_count, lattice;
        int* quarters;
        int* held;
        int held_count;
        int* row_first;
        // By piece: its first entry, and its first value (one more at the end of both).
        int* entry_first;
        int* value_first;
        Real square_boundary;  // numerics' of this name
    };

    // A thread a lattice point of a sending square: its share to the receiving squares that hold its direction.
    void share_points(const HandArrays& a, cudaStream_t s);
    void mark_bins(const HandArrays& a, char* flags, cudaStream_t s);
    void find_rows(const HandArrays& a, cudaStream_t s);
    void count_values(const HandArrays& a, int* entries, int* values, cudaStream_t s);
    // A thread a value: a piece's out-entry to its twin's in-entry, in the order of the columns, then the rows.
    void write_values(const HandArrays& a, int count, int* rows, int* cols, Real* vals, cudaStream_t s);

}  // namespace bolt::device_hand
