// The builder's product written to files and read back (docs/implementation.md 1, rule 5): by cell, the
// blocks of its field part, its exits and its losses as .npy arrays, under one field.json header of the run.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bolt/unified/build_field.hpp"

namespace bolt {

    // What the header says of the run and of each cell (the cell's product is in its own folder).
    struct FieldFilesHeader {
        // The scene, the kind of its cells and the builder's counts and words as the program took them.
        std::string scene, kind, share, hand_on;
        FieldBuildCounts counts;
        // By cell: its name and its numbers of in- and out-entries.
        std::vector<std::string> names;
        std::vector<int> in_counts, out_counts;
    };

    // Writes dir/field.json and, for each cell with a part or a builder's product, dir/cell_<c>/: from the part
    // (parts[c]) blocks.npy (from kind, from index, to kind, to index, arrival a block), block<b>_rows / _cols /
    // _vals / _group_begin and first_rays; from the builder's product (built[c], null for a cell that expresses
    // its part) exit_start and the exits' fields, the losses, the lines and the column errors by in-entry. A cell
    // whose part and product are an earlier cell's (shared) is written once, under the earlier cell's folder,
    // and the header names it.
    void write_built_fields(const std::string& dir, const FieldFilesHeader& header,
                            const std::vector<std::shared_ptr<const FieldPart>>& parts,
                            const std::vector<std::shared_ptr<const BuiltFieldPart>>& built);

    // Reads back one cell's folder: the part's blocks (SPARSE) and first_rays when written, and where the
    // builder's product was written its exits, losses, lines and column errors by in-entry and total_rays (else
    // they stay empty). The beams, the hand-on and the fine-content tables are not written and stay empty.
    BuiltFieldPart read_built_field(const std::string& cell_dir);

}  // namespace bolt
