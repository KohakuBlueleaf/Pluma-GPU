// The CPU's direct light at the camera's events (reader=flight, the read's defaults): for the device's direct term to be compared
// with, per line by the line's key.
#pragma once
#include <string>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/reader.hpp"

namespace exporter {

    // Reads the picture of `reader` on the camera and writes FILE: the number of records (int64), then for each camera event in the
    // order of its key: key (uint64), the light of the sources without a map and of those with a map (3 floats each).
    void write_direct_dump(const std::string& path, const bolt::Reader& reader, const bolt::Carrier& carrier,
                           const bolt::CarryCamera& camera);

}  // namespace exporter
