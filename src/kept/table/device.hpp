#pragma once

#include "overlap.cuh"
#include <vector>

namespace bolt::assembly_gpu {
    struct Device;
    Device* upload(const std::vector<Piece>& pieces, const std::vector<std::size_t>& polygons,
                   const std::vector<Point>& vertices, int workers);
    void release(Device* device);
    void run(Device* device, int worker, const std::vector<Projection>& projections, const std::vector<Query>& queries,
             Result* results);
}  // namespace bolt::assembly_gpu
