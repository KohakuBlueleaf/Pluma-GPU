// The triangles' plane numbers (ownership.hpp, plane_groups) found on an NVIDIA GPU (CUDA): the same numbers, the
// greedy rule with every triangle decided as those it waits for are. Single precision. Optional
// (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <vector>

#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The numbers kept in `triangles` (DeviceTriangles::planes), and written to `group` where given. False where the
    // launches do not end within their limit: the host groups then.
    bool device_plane_groups(const Scene& scene, DeviceTriangles& triangles, std::vector<int>* group = nullptr);

}  // namespace bolt
