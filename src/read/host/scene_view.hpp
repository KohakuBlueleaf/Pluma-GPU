// The device's views of a loaded container, and the small settings the container carries as text.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "src/read/bcu/loader.hpp"
#include "src/read/physics/scene.cuh"

namespace bcu {

    // Points every member of the view at its section; throws naming a section that is missing or of another type.
    SceneView make_scene_view(const DeviceContainer& c);

    // The text of a text section (meta.numerics, meta.keys, ...).
    std::string section_text(const DeviceContainer& c, const std::string& name);

    // The value of `name = value` in a numerics text; throws if the name is not there.
    float numeric_value(const std::string& numerics_text, const std::string& name);

    // The number of the line of a text that is exactly `name` (the number of a product name).
    int line_number(const std::string& text, const std::string& name);

    // The value of `name=value` in the keys text of the container's frame; throws if the name is not there.
    // The number after a name on a line of meta.options.
    int option_value(const std::string& options_text, const std::string& name);
    float option_float(const std::string& options_text, const std::string& name);
    long long key_value(const std::string& keys_text, const std::string& name);

    // The keys the device does not read from a container but assumes the value of (the CPU's defaults of the split gather's look-up read): a container made with another value is refused by
    // name, for every reader. `sky_draws_given`: the draws of the sky were asked for on the command line (--sky), which stands for the container's skyn.
    void refuse_unassumed_keys(const DeviceContainer& c, bool sky_draws_given, int sky_draws);

    // The shell control (shell > 1) crosses the first face of a cell by its geometry, for cells that are boxes: refuses by name a formula cell that has not six quadrilateral faces.
    void refuse_cells_that_are_not_boxes(const DeviceContainer& c);

    // A whole section of i32 / f32 values, copied from the device.
    std::vector<int> download_ints(const DeviceContainer& c, const std::string& name);
    std::vector<float> download_floats(const DeviceContainer& c, const std::string& name);
    // A whole section of u8 values, one int each.
    std::vector<int> download_ints_of_bytes(const DeviceContainer& c, const std::string& name);

    // The calibration's step of each cell (backend/read/spatial/transport.cpp spacing): the largest size of a face's polygon in the
    // cells of its grid, in the cell's frame.
    std::vector<float> cell_pitches(const DeviceContainer& c);

    // One int of a section of i32 values, copied from the device.
    int download_int(const DeviceContainer& c, const std::string& name, std::size_t index);

}  // namespace bcu
