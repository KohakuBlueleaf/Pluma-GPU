// The content of a triangle region as plain arrays in the cell's own frame: what a realisation of
// the region's ray part on another device reads (frontend/triangles/optix). The numbers are the
// region's own, bit for bit: its pieces as it meets them and its faces.
#pragma once
#include <array>
#include <memory>
#include <vector>
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    struct RegionArrays {
        // The scene (its materials and triangles, read by piece).
        std::shared_ptr<const Scene> scene;
        // The region's geometry in the cell's frame (the faces a line leaves by).
        CellGeometry geometry;
        // The cell's frame's origin in the scene (a point of the scene is a point of the cell plus it).
        Vec3 origin{};
        // The region's number in the scene, and what keeps its pieces (KeptPieces), or null.
        int region = 0;
        std::shared_ptr<const KeptPieces> kept;
        // The pieces in the cell's frame, in the region's order (two-sided as the region meets them): empty where they
        // are kept. Their count either way.
        std::vector<Piece> pieces;
        int piece_count = 0;
        // By face, the pieces lying in it.
        std::vector<std::vector<int>> in_face;
        // Those pieces' corners in the face's two coordinates.
        std::vector<std::vector<std::array<Vec2, 3>>> in_face_corners;
        // By piece: 0 opaque, 1 partly covered, 2 alpha-tested (empty: none partly covered).
        std::vector<char> partial;
        // The region holds a medium; a face meets a glass body's section.
        bool medium = false, bodies = false;
        // The medium's law (frontend/triangles/region_medium.hpp, MediumLaw): its extinction, the phase function's
        // mean cosine, the albedo, and whether its lobe is sharp (a ray line).
        Real medium_sigma = 0.0, medium_g = 0.0;
        Colour medium_albedo{};
        bool medium_sharp = false;
    };

}  // namespace bolt
