// The transport between the cells (docs/implementation.md 3.2, 4, 6.4): T's first half, H,
// the light an out-entry sends on arriving as the in-field of another cell: the
// hand-over across the shared parts and the empty space's table, in one table by global
// entry, with the shares that go to no in-entry.
#pragma once

#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/core/colour.hpp"
#include "bolt/unified/storage.hpp"

namespace bolt {

    // A sparse matrix by rows (rows are all the global entries; an out-entry's row is
    // empty).
    struct SparseRows {
        std::vector<int> start, cols;
        std::vector<Real> vals;
        int rows() const { return start.empty() ? 0 : static_cast<int>(start.size()) - 1; }
    };

    struct Transport {
        // H[in-entry <- out-entry]: the hand-over's values and the table's.
        SparseRows H;
        // By global entry (nonzero on out-entries): the share the empty space's table
        // sends to the sink; and the share no in-entry and no sink takes, 1 less the
        // column's sum less the sink (rounding on a scene whose pieces all exist).
        std::vector<Real> sink, lost;
        // By global entry (nonzero on out-entries): the share of a column that goes on as lines
        // (scene.table.lines: a column all of whose light the landing rule continues as rays); the
        // column's identity is sum H + sink + lost + lines = 1, `lost` the rest as before.
        std::vector<Real> lines;
        // The storage mode H is applied in (the cells' blocks' mode). SPARSE applies the
        // table H. DENSE and LOW_RANK apply `stored`: H converted by convert_block
        // (unified/storage.hpp) as a block whose columns are the scene's out-entries and
        // rows its in-entries, numbered compactly a piece after another, so that its
        // groups are the pieces: a pair of groups is (the out-piece of a cell, the
        // in-piece its light reaches), a dense sub-block, or a factor pair where its rank
        // pays (the far pairs of the empty space's table), and its columns keep their
        // sums (the sink and `lost` above hold in every mode).
        StorageMode mode;
        Block stored;
        // By compact column and by compact row of `stored`: its global entry.
        std::vector<int> column_entry, row_entry;
    };

    // H as the table and, for DENSE and LOW_RANK, converted to the mode.
    Transport make_transport(const AssembledScene& scene, const StorageMode& mode = StorageMode{}, bool borrow = false);

    // y on the in-entries' places = H x_out (the out-entries' places of x), zero
    // elsewhere in y; y is resized to x's size. H in the transport's mode.
    void apply_transport(const Transport& transport, const std::vector<Colour>& x, std::vector<Colour>& y);

    // The values H stores in the transport's mode and the multiply-adds of one
    // application (cost_of of the converted block; the table's values for SPARSE).
    BlockCost transport_cost(const Transport& transport);

    // The transpose of H by rows of out-entries (for the coarse level's columns).
    SparseRows transposed(const SparseRows& rows, int columns);

}  // namespace bolt
