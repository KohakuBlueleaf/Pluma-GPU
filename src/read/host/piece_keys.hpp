// The first fragment key of each piece row (device/patch.cuh find_fragment): the cell's keys (piece, entry piece) are ascending, so the keys of a piece are a short run;
// the table by the piece's row (the triangle's id in the world structure) says where it starts, instead of a bisection of the whole cell's keys.
#pragma once
#include "src/read/bcu/loader.hpp"
#include "src/read/physics/scene.cuh"

namespace bcu {

    // Makes the table on the device and sets scene->piece_key_first (rows + 1 places, absolute places in patchset.by_entry.key).
    void build_piece_keys(const DeviceContainer& c, SceneView* scene);

}  // namespace bcu
