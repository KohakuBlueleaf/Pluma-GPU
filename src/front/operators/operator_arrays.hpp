// The flat arrays of the operators made on the device (private to frontend/triangles/optix): what
// shares_and_spreads (backend/solve/operators.cpp, under HandOn::NONE) and make_field_part
// (unified/build_field.cpp) make, read by operator_host.cpp and operator_kernel.cu alike.
#pragma once
#include <cstddef>

#include "../post/post_arrays.hpp"

namespace bolt::device_operators {

    using device_walk::ProductBeam;
    using device_walk::ProductExit;
    using device_walk::V3;

    // The hand-over's values summed by their column (an out-entry) into `weight` and, times the spread of their
    // row, into `sum`; then by entry `spread` = sum / weight where something is handed over (else unchanged).
    struct Receivers {
        const int *rows, *cols;
        const Real* vals;
        int values;
        const Real* direct;
        Real *weight, *sum, *spread;
        int entries;
    };

    // The shares of a cell's (out-entry, in-face) places: `count` of them, `slots` an out-entry, the beams from
    // `beam_first`, written from `r_first`; the cell's out-entries' numbers from `out_first` of `outs`.
    struct ShareCell {
        int beam_first, r_first, out_first, slots, count;
    };
    struct Shares {
        const ShareCell* cells;  // in increasing r_first
        int cell_count;
        const int* outs;
        const ProductBeam* beam;
        const Real* spread;
        Real* r;
        int places;
        // needed_share where `needed`, else `constant` at every place (ShareSetting).
        bool needed;
        Real constant;
    };

    // A column of a part made (an in-entry of a making cell): its exits in the run's array and in the parts'
    // flattened one; its share of out-entry o at r[share_at + o * slots]; its exits' fine content from fine_at
    // (negative: none).
    struct PartColumn {
        int first_exit, flat_first, count;
        int share_at, slots, fine_at;
    };

    constexpr unsigned char KEPT = 1, MIXED = 2;

    struct Parts {
        const PartColumn* columns;
        int column_count;
        int flat;  // the exits of all columns
        const ProductExit* exits;
        const Real* r;
        const Real* fine;
        // By flat exit: its column, its ray share, which of the two blocks it adds to; then where it is the first
        // of its out-entry in its column (of each block), and the scans of those (flat + 1).
        int* column_of;
        Real* share;
        unsigned char* adds;
        int *kept_lead, *mixed_lead, *kept_scan, *mixed_scan;
        // The blocks' rows and values, and by column (one more at the end) where each block's start.
        int *kept_rows, *mixed_rows;
        V3 *kept_vals, *mixed_vals;
        int *kept_first, *mixed_first;
    };

    // The table's values by column (cols sorted), a thread a column: `first` (entries + 1) filled by column_sums.
    // reach, column, kept: added onto (by entry). line_moments: by column where `wanted`, sum M f / denominator.
    struct Columns {
        const int *rows, *cols;
        const Real *vals, *moments;
        int values, entries;
        const Real* fine;
        int* first;
        Real *reach, *column, *kept;
        const unsigned char* wanted;
        const Real* denominator;
        Real* line_moments;  // 4 an entry
    };
    void column_sums(const Columns& a, void* stream);
    void line_moments(const Columns& a, void* stream);

    void receivers(const Receivers& a, void* stream);
    void shares(const Shares& a, void* stream);
    // share, adds, column_of; then the leads and their scans and the columns' starts (`scratch` of scan_bytes).
    std::size_t scan_bytes(int count);
    void part_counts(const Parts& a, void* scratch, std::size_t bytes, void* stream);
    void part_values(const Parts& a, void* stream);

}  // namespace bolt::device_operators
