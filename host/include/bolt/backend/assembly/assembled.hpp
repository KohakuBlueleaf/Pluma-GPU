// The assembled scene (docs/implementation.md 3, 3.2, 4, 5.1): what the back end's first
// stage returns and every later stage (the lamp side, the solve, the read) is given. It
// is made from the cells' placements and geometry alone; no scene, no triangle, no
// material, no kind of cell is behind it.
//
// Four things, in one numbering of entries:
//   - each cell's ENTRIES (the type's CellEntries: its final pieces a face, grouped, in
//     its own numbering, with each piece's neighbours), which the cell's `express`
//     callback and the framework's builder are given;
//   - the GLOBAL NUMBERING of entries, the one the solve's vectors and tables use, and
//     the maps between it and each cell's own;
//   - the HAND-OVER across the shared parts (3.2): in-entry <- out-entry of the touching
//     cell, in the global numbering;
//   - the EMPTY SPACE'S TABLE (4): in-entry <- out-entry through free passage, and the
//     sink, in the global numbering.
// The faces' own data (parts, open supports, pieces with their polygons, leaves, cut
// lines) stay in `faces`, for the stages that locate a point (find_entry) or walk a
// part.
#pragma once

#include <vector>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/unified/entries.hpp"

namespace bolt {

    // The global numbering of the scene's entries and of its unknowns.
    //
    // The ENTRY numbering is the interface's: the pieces of all cells in the order the
    // assembly made them, and for each piece its in-entries (the K x K squares of the
    // cell, in the order of the squares) and then its out-entries (entry =
    // piece_entry_start[piece] + side K^2 + square). A cell's own
    // numbering (CellEntries: in-entries and out-entries numbered apart, each from 0 in
    // the order of the cell's groups) maps to it by in_global and out_global.
    //
    // The UNKNOWN numbering is the entries first (an unknown a global entry, the same
    // number) and then each cell's private unknowns (FieldPart::sets), which exist only
    // once the cell's field part has been expressed on its entries: `private_first` is
    // filled by number_private_unknowns (assemble.hpp) after that, and is empty before.
    struct EntryNumbering {
        // The number of entries (in and out together).
        int entry_count = 0;
        // By cell (the order of the cells given): the global entry of each of its
        // in-entries and of each of its out-entries, in the cell's own numbering. A cell
        // with no region has none.
        std::vector<std::vector<int>> in_global, out_global;
        // By global entry: its cell, its side (SIDE_IN or SIDE_OUT) and its number in
        // that side's own numbering of the cell.
        std::vector<int> cell_of, local_of;
        std::vector<char> side_of;
        // By cell and by private set (in the order of FieldPart::sets): the first global
        // unknown of the set, its unknowns following; and the number of unknowns in all.
        // Empty and entry_count until number_private_unknowns has run.
        std::vector<std::vector<int>> private_first;
        int unknown_count = 0;
    };

    struct AssembledScene {
        // By cell (the order of the cells given): the entries the cell gets back. A cell
        // with no region (the empty space) has none.
        std::vector<CellEntries> cell_entries;
        EntryNumbering numbering;
        // The faces' data (the interface's): regions as placed in the world, parts, open
        // supports, pieces, leaves, cut lines, in the interface's cell numbering.
        Interface faces;
        // By cell given: its number in `faces` (-1 for a cell with no region); and the
        // reverse, by cell of `faces`.
        std::vector<int> face_cell_of, cell_of_face_cell;
        // The hand-over across the shared parts, rows in-entries and columns out-entries
        // in the global numbering (HAND): flux of the out-entry that goes to the
        // in-entry; an m x m lattice of midpoints in each square makes the direction
        // part (3.2).
        Triplets handover;
        int handover_m = 0;
        // The empty space's table in the global numbering (section 4): G[in-entry <-
        // out-entry] and sink[out-entry], sum G + sink + lost = 1 for every out-entry on
        // an exposed part; computed by nodes in every square (the bound c) and an s x s rule
        // of sub-directions (EmptyTable::c and ::s).
        EmptyTable table;
        // Optional copy of the original global ordering, before cell-local renumbering.
        std::vector<std::vector<Neighbour>> correction_neighbours;

        // The measure nu = area x pi / K^2 of a global entry (BIN).
        Real measure(int entry) const { return faces.measure(entry); }
    };

}  // namespace bolt
