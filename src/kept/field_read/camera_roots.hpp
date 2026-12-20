#pragma once
#include "backend/read/wave.hpp"
#include "bolt/backend/pencil/regions.hpp"

namespace bolt::read2 {
    struct CameraRoot {
        Vec3 direction{}, point{};
        Vec2 st{};
        Real distance = 0;
        int cell = -1, face = -1;
        bool entered = false, hinted = false;
    };
    void camera_roots(kept_gpu::Geometry, const CarryCamera&, const PencilMap&, const std::vector<RegionEntry>&,
                      const std::vector<unsigned char>&, Real, uint64_t, CameraRoot*, Meeting*, Seed*);
}  // namespace bolt::read2
