// The host call of the walk (tau_walk.cu).
#pragma once

#include "tau_buffer.hpp"
#include "tau_walk_data.hpp"

namespace bolt::tau {

    struct WalkRecords {
        DeviceBuf<TauTriple> tri;
        DeviceBuf<TauSink> sink;
        DeviceBuf<TauArrivalRec> arr;
        DeviceBuf<TauArrival> task;
        long long n_tri = 0, n_sink = 0, n_arr = 0, n_task = 0;
    };

    // Counts, scans, writes: the records of all lines, and the ledger of every cell
    // (zeroed by the caller) in `d_ledger`.
    void run_walk(const WalkIn& X, int lines, TauLedger* d_ledger, WalkRecords* out);

} // namespace bolt::tau
