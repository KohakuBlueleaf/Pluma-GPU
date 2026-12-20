// The slice of closed triangle meshes by a plane (docs/implementation.md 3, open support),
// in the plane's own coordinates (s, t): X = origin + s eu + t ev.
#pragma once

#include <vector>

#include "bolt/geometry/plane.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The oriented section (interior on the left in (s, t)) of one closed mesh by the plane
    // moved by +0 (side > 0) or -0 (side < 0): a vertex within 1e-12 of the plane's extent is
    // on the plane and counts as below the +0 plane and above the -0 plane.
    std::vector<Segment> slice_mesh(const std::vector<Triangle>& triangles, int mesh, const PlaneCoords& plane,
                                    int side);

    // The blocked set of the plane: the points where the inside of a closed mesh lies on both
    // sides (the section at +0 intersected with the section at -0), as convex pieces in
    // (s, t), one mesh after another (two meshes' sets may overlap). A surface lying in the
    // plane blocks nothing.
    ConvexSet blocked_set(const std::vector<Triangle>& triangles, const PlaneCoords& plane);

    // The closed meshes of a triangle list, each its triangles (in their order) and its box
    // (widened by 1e-9 of its size: it only skips a mesh wholly on one side of a plane).
    struct MeshIndex {
        std::vector<int> meshes;
        std::vector<std::vector<Triangle>> triangles;
        std::vector<Vec3> lo, hi;
    };
    MeshIndex mesh_index(const std::vector<Triangle>& triangles);

    // blocked_set from the index: the same answer, a mesh whose box lies wholly on one side
    // of the plane (beyond its tolerance) not sliced.
    ConvexSet blocked_set(const MeshIndex& index, const PlaneCoords& plane);
    // The same of the meshes alone whose box meets the box [lo, hi]: all that a part of the plane within it can meet.
    ConvexSet blocked_set(const MeshIndex& index, const PlaneCoords& plane, Vec3 lo, Vec3 hi);
    // Whether the box of the index's mesh k meets the box [lo, hi].
    bool box_meets(const MeshIndex& index, std::size_t k, Vec3 lo, Vec3 hi);

}  // namespace bolt
