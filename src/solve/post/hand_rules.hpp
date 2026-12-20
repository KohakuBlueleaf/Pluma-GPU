// The two decisions of the hand-over post that host and device both make, written once.
#pragma once

#include "bolt/core/host_device.hpp"

namespace bolt::hand {

    // A row of the relation's landing is a private unknown's: the unknowns from `entries` on.
    BOLT_HOST_DEVICE inline bool is_private_row(int row, int entries) {
        return row >= entries;
    }

    // A colour holds light when any channel is not zero (the flight's frontier test).
    BOLT_HOST_DEVICE inline bool holds_light(float x, float y, float z) {
        return x != 0 || y != 0 || z != 0;
    }

}  // namespace bolt::hand
