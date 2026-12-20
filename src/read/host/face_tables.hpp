// The fine tables of the faces, made once from the container (device/face_tables.cuh): the entry locator's coarse lists cut again by a finer grid, each listing its
// pieces in the order of the full list.
#pragma once
#include "src/read/bcu/loader.hpp"
#include "src/read/physics/scene.cuh"

namespace bcu {

    // Makes the tables on the device and sets the scene's ft_* pointers; prints one line of what they hold.
    void build_face_tables(const DeviceContainer& c, SceneView* scene);

}  // namespace bcu
