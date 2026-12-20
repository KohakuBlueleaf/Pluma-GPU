// The CPU's Field read of the camera's lines (reader=field, chart=1: each line's event is read by its row and the surface
// fit, `Reader::surface_row`), for the device's row and surface value to be compared with: the picture, the paths its
// lines took and the cell each meets first. One line a pixel (lat = 1).
#pragma once
#include <string>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/reader.hpp"

namespace exporter {

    // Reads the picture of `reader` on the camera and writes FILE: width height, then for each pixel mean(3) (floats),
    // path (the LookupPicture bits) and cell (ints). Also the stats of the read are printed.
    void write_field_dump(const std::string& path, const bolt::Reader& reader, const bolt::Carrier& carrier,
                          const bolt::CarryCamera& camera);

}  // namespace exporter
