// The grids of a region's in-face pieces (private to frontend/triangles/optix): by face, a uniform grid over the
// bounds of the pieces' corners in the face's two coordinates, about one grid cell a piece, each grid cell listing in
// the face's order every piece whose triangle a point of the cell can pass point_in_triangle_2d of (walk_device.cuh).
#pragma once
#include <array>
#include <vector>

#include "bolt/core/vec.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    struct InFaceGrids {
        std::vector<InGrid> grids;  // by face
        std::vector<int> start;     // by grid cell, the run of `at` (cells + 1)
        std::vector<int> at;        // positions in the cell's in_face array (faces one after another)
    };

    // The grids of the faces, by face its pieces' corners in its two coordinates.
    InFaceGrids in_face_grids(const std::vector<std::vector<std::array<Vec2, 3>>>& in_face);

    // The grid cell of a coordinate along one side: floor((x - lo) scale) within 0..n-1 (the kernel's in_face_run).
    int grid_cell(Real x, Real lo, Real scale, int n);

}  // namespace bolt::device_walk
