#pragma once
#include "src/kept/assembly/landing.cuh"
#include <vector>

namespace bolt::assembly2 {
    struct Device;
    struct Sizes {
        std::size_t pieces, polygons, points, faces, corners, offsets, ids;
    };
    Device* upload(Scene scene, Sizes sizes, int workers);
    void release(Device*);
    // The CUDA context on the current device, as upload makes it (a replayed table: bolt/core/snapshot.hpp).
    void touch_context();
    void execute(Device*, int worker, Sender, const std::vector<Query>&, const std::vector<Candidate>&,
                 std::vector<Result>&, std::vector<Hit>&, std::vector<Group>&);
}  // namespace bolt::assembly2
