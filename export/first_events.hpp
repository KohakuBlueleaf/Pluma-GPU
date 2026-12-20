// The CPU's first events of the camera's lines, for the device's walk to be compared with.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"

namespace exporter {

    // What the first answer that is not a pass gave one camera line (the layout of the file, 48 bytes).
    struct FirstEvent {
        // kind: 1 event, 2 emission, 3 ended (a work budget or an absorbing surface), 4 the line ends at a cell with no ray part,
        // 5 the line leaves every region and meets the empty space.
        std::int32_t kind, cell, piece, side;
        // The distance from the camera, the world point, the cells passed on the way.
        float distance, point[3];
        std::int32_t passes, face;
    };

    // The lines of lattice `camera` (width x height, one a pixel), walked by the cells' answers as `Reader::run` walks them.
    std::vector<FirstEvent> first_events(const bolt::Carrier& carrier, const bolt::CarryCamera& camera, int empty_cell,
                                         std::uint64_t stream);

    void write_first_events(const std::string& path, const std::vector<FirstEvent>& events, int width, int height);

}  // namespace exporter
