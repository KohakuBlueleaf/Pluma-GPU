// The flat arrays of the field parts made on the device from the walks (private to frontend/triangles/optix): what
// build_field_part does after the walks (unified/build_field.cpp: the lines' outcome tables, the beams' counts and
// statistics, the hand-on lists), every cell of a run at once, read by post_host.cpp and post_kernel.cu alike.
#pragma once
#include <cstddef>
#include <cstdint>

#include "../walk/walk_arrays.hpp"

namespace bolt::device_walk {

    // The most outcome classes of a line (2 + a cell's faces) the device's tables hold.
    constexpr int MAX_CLASSES = 32;
    // The sums of an own beam: its 16 sub-cells, its sum and its square.
    constexpr int OWN_SUMS = 18;

    // A cell of the run: where its pieces, out-entries and keys start run-wide, its slots (faces + 1) and classes.
    struct PostCell {
        int piece_first, out_first, pooled_first, own_first;
        int slots, classes;
    };

    // A piece of the run: its medians and the shares of its four position quarters (SubCells), its area, face and
    // cell, its first in-entry (run-wide), the grid its lines start in (side, where its cuts lie: side - 1 in s,
    // then side - 1 in t) and where its table lies.
    struct PostPiece {
        V2 median;
        Real quarter[4];
        Real area;
        int face, cell, in_first;
        int start_side, start_cut, table_first;
    };

    // What the post writes of an in-entry: the column's error, the spread of its piece's outcome table and its
    // noise, the fine content's share, noise and holes, the start grid's side and the hand-on list's length.
    struct EntryProduct {
        V3 column_se;
        Real spread, spread_noise, fine, fine_noise, holes;
        int side, hands;
    };

    // The product as the host holds it (unified/build_field.hpp): an exit as BuiltExit lies (post_host.cpp checks the
    // two layouts against each other) and a beam's statistics as BeamStat.
    struct ProductExit {
        int out, face;
        V2 st;
        V3 direction, weight;
        Real start;
        std::uint64_t key;
        bool field_law;
    };
    struct ProductBeam {
        Real n_eff, spread;
    };

    // The product of a run by in-entry, by beam and by cell, run-wide, in the host's types: what the host copies into
    // each cell's BuiltFieldPart.
    struct Product {
        ProductExit* exits;
        ProductBeam* beam;
        int* beam_side;
        V3 *absorbed, *cut, *lost, *unresolved, *column_se;
        int* rays;
        long long* answers;
        Real *spread, *spread_noise, *fine, *fine_noise, *holes;
        int* side;
        // By cell: its lines, answers, events and line draws.
        unsigned long long* totals;
    };
    constexpr int CELL_TOTALS = 4;

    struct Post {
        // The walks (walk_arrays.hpp, Run): the cells, the in-entries' cells, the lines, their counts, the ledgers,
        // the exits made unordered (each knowing its place in its in-entry). The host knows rooms, not counts: the
        // lines are line_start[entries] of at most line_room, the exits *made_count of at most made_room.
        const Cell* cells;
        const int* cell_of_entry;
        int entries;
        long long line_room;
        const StartLine* lines;
        const int* line_start;
        const int* exits_after;
        const V3* landed_after;
        const int* passes_after;
        const int* blocks_after;
        const Ledger* ledgers;
        const Exit* made;
        const unsigned long long* made_count;
        long long made_room;
        // The run's cells and pieces (their medians and quarters made on the device, post_pieces), by in-entry and by
        // out-entry (run-wide) its piece (run-wide) and square, the start grids' cuts (start_cut_count, made on the
        // device), and the hand-on factor's setting (HandOn).
        const PostCell* post_cells;
        int cell_count;
        const PostPiece* pieces;
        int piece_count;
        const int *in_piece, *in_square, *out_piece, *out_square;
        const Real* start_cuts;
        int start_cut_count;
        int hand_on;
        // The exits by in-entry in each one's own order (exit_start: entries + 1, the last their number, read on the
        // device), as places in `made`.
        int* exit_start;
        int* order;
        // The outcome tables (4 side^2 rows x classes a piece) and the fine content's counts (lines, crossed, met,
        // either: 4 a piece).
        Real* tables;
        unsigned int* fine;
        // By in-entry its product and its hand-on list (hand_start: entries + 1).
        EntryProduct* entry;
        int* hand_start;
        int* hand_out;
        Real* hand_value;
        // The pooled beams by (piece, in-face): pass 1's sums, the grid's side, where each one's cuts and cells lie
        // (pooled_count + 1, the last their totals); in the grids' room (grid_room cuts and as many cells, set aside
        // before their sides are known; `outgrown` set when the totals pass it, and the grids left unmade): the cuts,
        // the cells' measure, the counts by cell, the sum and the square.
        int pooled_count;
        Real *pooled_sum, *pooled_square;
        int* side;
        long long *cut_first, *bin_first;
        long long grid_room;
        int* outgrown;
        Real *cuts, *measure;
        Real *bins, *bin_sum, *bin_square;
        // The own beams by (out-entry, in-face): whether it has field-law exits (own_count + 1, the last 0), its place
        // among those that have (own_slot: own_has exclusively summed), and OWN_SUMS sums by place.
        int own_count;
        int* own_has;
        int* own_slot;
        Real* own;
        // The product.
        Product product;
    };

    // The exits by in-entry (exit_start, order) from the walks' unordered ones; `scratch` is `scratch_bytes` of the
    // device's memory for the scans (post_scan_bytes: of `count` + 1 numbers at most).
    std::size_t post_scan_bytes(int count);
    void post_sort(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream);
    // Pass 1 and what needs no pooled grid: the lines' tables and the in-entries' products, the hand-on lists'
    // lengths, the pooled sums and the grids' sides, the own beams that have field-law exits and their places.
    void post_before_grids(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream);
    // The pieces' medians and quarters' shares into `pieces` and the start grids' cuts into `cuts` (SubCells).
    void post_pieces(const Post& post, PostPiece* pieces, Real* cuts, void* stream);
    // The room of the scans of post_grid_places for `count` pooled beams.
    std::size_t pooled_scan_bytes(int count);
    // Once the grids' sides are known: where each pooled grid's cuts and cells lie (cut_first, bin_first), and whether
    // they outgrow grid_room (outgrown).
    void post_grid_places(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream);
    // The pooled grids' cuts and cells' measures (SubCells::grid) where cut_first and bin_first place them (none when
    // outgrown; pass 2 and the beams' statistics then do nothing either).
    void post_grids(const Post& post, void* stream);
    // Once the pooled grids, the own sums and the hand-on lists have their room on the device: the hand-on lists, pass
    // 2 and the beams' statistics, the product.
    void post_after_grids(const Post& post, void* stream);

}  // namespace bolt::device_walk
