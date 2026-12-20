// The search for a surface given twice (ownership.cpp, refuse_invalid: two triangles of one plane, facing the same
// way, that overlap) on an NVIDIA GPU (CUDA). Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <vector>

#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // True where no two triangles of `scene` are one surface given twice (`plane`: plane_groups', empty: those
    // kept in `triangles`); false where two
    // are (the host then names them). `pairs`, when given: the pairs looked at.
    bool device_none_twice(const Scene& scene, const std::vector<int>& plane, DeviceTriangles& triangles,
                           long long* pairs = nullptr);

}  // namespace bolt
