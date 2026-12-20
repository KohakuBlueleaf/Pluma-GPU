// The starting lines drawn on the device (private to frontend/triangles/optix): field_start_lines' lines, drawn by
// one thread an in-entry from the cells' plans (LinePlan: by entry piece its stream's base, strata and fan), by
// the same arithmetic in the same order, into the run's array of lines (walk_arrays.hpp, StartLine).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    // A face of a cell as its starting lines read it (unified/geometry.hpp, FaceGeometry): its plane's origin and
    // axes (point) and its frame (frame: the axes' unit vectors and the normal).
    struct LineFace {
        V3 origin, eu, ev;
        V3 t1, t2, m;
    };

    // A stratum and a fan triangle of a piece's positions (build_field.cpp, Stratum and FanTriangle).
    struct LineStratum {
        V2 a, b, c;
        int x, y, k;
        Real each;
        int s, of;
    };
    struct LineFan {
        V2 a, b, c;
        Real before, area;
    };

    // An entry piece of the run: its stream's base, its cell's K, its face (the cell's own number, and its LineFace
    // run-wide), its first in-entry (run-wide), its strata and fan triangles (run-wide), and its first thread.
    struct LinePiece {
        std::uint64_t base;
        int K, face, line_face, in_first;
        int strata_first, strata_count, fan_first, fan_count;
        int thread_first;
    };

    // What the drawing reads: the pieces (`pieces` of them; thread t draws for the piece whose thread_first is the
    // last at or before t, square t - thread_first), their strata, fans and faces, l_d; and where it writes:
    // in-entry e's lines from line_start[e].
    struct LineDraw {
        const LinePiece* pieces;
        int piece_count, threads, l_d;
        const LineStratum* strata;
        const LineFan* fan;
        const LineFace* faces;
        const int* line_start;
        StartLine* lines;
    };

    // Draws every in-entry's starting lines on `stream`.
    void draw_start_lines(const LineDraw& d, cudaStream_t stream);

    // An entry piece as its plan reads it (of the scene, walk_inputs.cpp): its cell and its number there, its face
    // (the cell's own number, and its LineFace run-wide), its grid cell (iu, iv) and its rank among the pieces of that
    // grid cell in the entries' order, its cell's K, its first in-entry (run-wide) and its first drawing thread.
    struct PlanPiece {
        int cell, piece, face, line_face, iu, iv, rank, K, in_first, thread_first;
    };

    // The most strata of a piece: it lies in its grid cell, A <= A_cell, so the rounded counts of piece_strata are at
    // most k = max(1, round(l_p sqrt(1 / 2))), and the strata 2 k^2 (two halves of k^2, or 2 k^2 along the fan).
    std::size_t most_strata(int l_p);

    // What the plans made in all, and whether one is past its room (`over`: the plans then have no strata and no
    // lines, and the host goes again with the room they take).
    struct PlanTotals {
        int strata, fan, lines, over;
    };

    // The starting lines' plans made on the device (build_field.cpp's piece_strata, grid_cell_area
    // and piece_stream, each piece by a thread): what they read (the pieces, their cells and faces, the counts); the
    // rooms of the strata, fan triangles and lines; by piece where its strata and fan triangles start, by in-entry
    // where its lines do (one more each), the totals; the pieces, strata and fans made.
    struct LinePlan {
        const PlanPiece* pieces;
        int piece_count, entries;
        const Cell* cells;
        const LineFace* faces;
        int l_p, l_d;
        std::uint64_t stream;
        Real sliver;
        long long strata_room, fan_room, lines_room;
        int *strata_first, *fan_first, *line_start;
        PlanTotals* totals;
        LinePiece* line_pieces;
        LineStratum* strata;
        LineFan* fan;
    };

    // Plans every entry piece's starting lines on `stream`, with `scratch` (plan_scratch_bytes of it) for the sums:
    // the counts, their running sums, the totals held to the rooms, then the plans written.
    std::size_t plan_scratch_bytes(int pieces, int entries);
    void plan_start_lines(const LinePlan& d, void* scratch, std::size_t bytes, cudaStream_t stream);

}  // namespace bolt::device_walk
