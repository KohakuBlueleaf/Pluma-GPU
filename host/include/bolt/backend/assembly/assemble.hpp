// The faces' assembly (docs/implementation.md 3, 5.1): from the unified cells' placements
// and geometry alone, the AssembledScene. The back end's first stage; it reads nothing of
// a cell but its placement, its region and bins, its K, its blocked sets and its footprints.
#pragma once

#include <functional>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The assembled scene of `cells`. Uses of each cell: `placement`, `geometry` (its
    // faces with their own origin, axes, hand, polygon, grid counts or leaves, blocked
    // set and footprint, and its K). A cell with no region (geometry.has_region() false: the empty
    // space) takes no part in the faces and gets no entries (a shared part has the same pieces on
    // both sides, section 3, and the position hand-over across it is the identity). `handover_m`
    // is the lattice of the
    // direction part of the hand-over, `table_s` the empty space's table's s x s rule of sub-directions;
    // counts given by the run, with no default. `table_c` is the table's tolerance c (relative to
    // the receiving piece, empty_table): its default is named, not hidden.
    constexpr Real EMPTY_TABLE_C_DEFAULT = 0.5;
    // `table` makes the empty space's table of the interface with (s, c) in empty_table's place: the same table made
    // elsewhere (on a device); none given, or with retain_cover, empty_table makes it.
    using EmptyTableMaker = std::function<EmptyTable(const Interface&, int, Real)>;
    // The pieces' neighbours of one part and across parts (piece_neighbours, piece_neighbours_across); `near` makes
    // them in their place: the same lists made elsewhere (on a device); none given, the host does.
    struct PieceNeighbours {
        std::vector<std::vector<Neighbour>> same, across;
    };
    using NeighbourMaker = std::function<PieceNeighbours(const Interface&)>;
    // The hand-over of the interface by an m x m lattice (hand_over, in any order), made elsewhere beside the table.
    using HandOverMaker = std::function<Triplets(const Interface&, int)>;
    AssembledScene assemble(const std::vector<UnifiedCell>& cells, int handover_m, int table_s,
                            Real table_c = EMPTY_TABLE_C_DEFAULT, bool retain_cover = false,
                            const EmptyTableMaker& table = {}, const NeighbourMaker& near = {},
                            const ClassMerger& merger = {}, const PieceMaker& pieces = {},
                            const HandOverMaker& hand = {});

    // The same from cells already in the assembly's own input form (the scene's regions
    // through cells/scene_cells.hpp); every cell has a region.
    AssembledScene assemble(const std::vector<AssemblyCell>& cells, int handover_m, int table_s,
                            Real table_c = EMPTY_TABLE_C_DEFAULT);

    // The unified cell in the assembly's own input form: its region carried as faces
    // with their own frames, its placement, its grid counts and leaves, its blocked
    // sets, its K.
    AssemblyCell assembly_cell(const UnifiedCell& cell);

    // Numbers each cell's private unknowns (the `sets` of its field part, expressed on the
    // entries) after the entries: fills numbering.private_first and unknown_count. A cell
    // with no private set has an empty list.
    void number_private_unknowns(AssembledScene& scene, const std::vector<UnifiedCell>& cells);

}  // namespace bolt
