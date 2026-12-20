// The law at the arrivals on the device: the host call of the stage (tau_law.cu).
#pragma once

#include "tau_buffer.hpp"
#include "tau_walk_data.hpp"

namespace bolt::tau {

    // What the stage hands on: one TauArrivalRec for every task (the arrival's booked weight, its first rays, the terms
    // of its sums; a = -1 for an arrival the host's event_at refuses), and the law's leaving lines summed by
    // (from_entry, a, l).
    struct LawRecords {
        DeviceBuf<TauArrivalRec> arr;
        DeviceBuf<TauLawRec> laws;
        long long n_arr = 0, n_law = 0, law_lines = 0;
        // The ledger's ordered sums: the leaves' sums (TAU_TERM_FIELDS_DEV numbers a leaf, TAU_TERM_LEAF_DEV
        // consecutive terms of one cell added one after the other), the cell of each leaf, the leaves of a cell in
        // order; the host finishes with the tree (formula_tau.hpp).
        std::vector<float> leaf_sums;
        std::vector<int> leaf_cell;
    };

    // Runs every task in chunks. `d_lobe` has `lobe_stride` entries a cell (by material * 16 + lobe line). Ledgers are
    // updated by atomics.
    void run_law(const WalkIn& X, const TauArrival* d_tasks, long long n_tasks, int max_l_u, TauLedger* d_ledger,
                 TauLobeAcc* d_lobe, long long lobe_stride, LawRecords* out);

} // namespace bolt::tau
