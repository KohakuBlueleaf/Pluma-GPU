// The cut of a scene's triangles by its regions (ownership.hpp, TriangleCut) made on an NVIDIA GPU (CUDA), operation by
// operation as own_scene's threads make it. Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/frontend/triangles/ownership.hpp"

namespace bolt {

    // The time of each part of device_cut in milliseconds (the host's clock, the device waited for at the end of each
    // part): the triangles packed, their way up, the kernels, the pieces' way down.
    struct DeviceCutTimes {
        Real pack = 0.0f, upload = 0.0f, kernels = 0.0f, download = 0.0f;
        long long device_bytes = 0;
    };

    // The cut, or false where own_scene's own threads must make it: a triangle it refuses (the threads say why), or a
    // region of more faces than the kernel's room.
    // `keep`: the pieces stay on the device, the cells' pieces made of them there (TriangleCut::keep).
    bool device_cut(const CutScene& scene, TriangleCut& cut, DeviceTriangles& triangles,
                    DeviceCutTimes* times = nullptr, bool keep = false);

}  // namespace bolt
