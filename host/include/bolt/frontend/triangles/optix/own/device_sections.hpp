// The sections of the closed meshes by the regions' faces (blocked.hpp, MadeSections) made on an NVIDIA GPU (CUDA):
// each mesh's box and first transmitting material, and the sections' segments. Single precision. Optional
// (BOLT_WITH_GPU_BUILDER).
#pragma once

#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"

namespace bolt {

    // `made` filled for `faces`; false (nothing to read) where the pairs are too many to number.
    bool device_sections(const Scene& scene, const std::vector<SectionFace>& faces, DeviceTriangles& triangles,
                         MadeSections& made);

}  // namespace bolt
