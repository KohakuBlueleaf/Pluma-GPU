// The hand-over held on the device (private to frontend/triangles/optix): its values in the order of the columns, then
// the rows.
#pragma once
#include "../device_memory.hpp"
#include "bolt/frontend/triangles/optix/handover/device_handover.hpp"

namespace bolt {

    struct HeldHandOver {
        device_walk::Stream own;
        int count = 0;
        // In-entries, out-entries (global), and the share.
        const int* rows = nullptr;
        const int* cols = nullptr;
        const Real* vals = nullptr;
        // The arrays, after the stream they are freed on.
        device_walk::PoolBlock block{own.stream};
    };

}  // namespace bolt
