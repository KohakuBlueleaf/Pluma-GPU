#pragma once
#include "private_exit.hpp"

namespace bolt::resident {
    struct DeviceSurvey {
        // I1 owns the per-cell descriptors and their per-piece grid arrays.
        const ShareCell* grids;
        int pieces;
        Real* shares;
    };
    std::size_t survey_workspace_bytes(int capacity, int pieces);
    // Enqueues the entire survey. Stream order after positions makes shares
    // ready for phase B and ends the lifetime of events and workspace.
    void reduce_events(DeviceSurvey survey, const Meta* cells, const Event* events, const int* origins,
                       const int* count, int capacity, void* workspace, CUstream_st* stream);
}  // namespace bolt::resident
