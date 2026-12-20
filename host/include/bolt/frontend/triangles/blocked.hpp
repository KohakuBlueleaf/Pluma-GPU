// The blocked set of a cell's faces (docs/implementation.md 3, open support; 5.1, geometry):
// where each face of a region lies inside the opaque content of the scene's closed meshes.
// This is the front end's side of the assembly: the meshes are sliced here, and the
// assembly takes the result as the cell's own.
#pragma once

#include <functional>
#include <vector>

#include "bolt/geometry/slice.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // By face of `region`: the cross-section of the closed meshes by the face's plane
    // (blocked_set), in the face's (s, t), within the face's polygon.
    std::vector<ConvexSet> blocked_sets(const MeshIndex& meshes, const Region& region);
    // The same from the scene's triangles.
    std::vector<ConvexSet> blocked_sets(const Scene& scene, const Region& region);

    // Where a face of a region lies inside a transmitting closed mesh (a glass body): the
    // mesh's cross-section by the face's plane in the face's (s, t), and the material that
    // gives the body its volume (the mesh's first transmitting triangle's).
    struct BodySection {
        ConvexSet section;
        int material = 0;
    };

    // By face of `region`, the sections of the transmitting closed meshes that reach the
    // face (a mesh wholly on one side of its plane is left out). A line that enters by the face
    // inside such a section is inside that body (its Beer-Lambert volume goes with it across
    // the cell).
    std::vector<std::vector<BodySection>> body_sections(const Scene& scene, const MeshIndex& meshes,
                                                        const Region& region);

    // A face's plane, its box widened and its polygon in (s, t), as the sections take them.
    struct SectionFace {
        PlaneCoords plane;
        Vec3 lo, hi;
        Polygon outline;
    };
    // The meshes' sections made elsewhere: by mesh its box and the material that gives a glass body its volume (-1:
    // none); by face the meshes that may cut it (jobs[first[f] .. first[f + 1]), in the meshes' order); job j's section
    // within the face, the convex polygons polygon_first[j] .. polygon_first[j + 1], polygon p's corners from
    // corner_first[p] to corner_first[p + 1]; the largest |coordinate| of the scene's triangles.
    struct MadeSections {
        std::vector<Vec3> lo, hi;
        std::vector<int> glass;
        std::vector<int> first;
        std::vector<int> jobs;  // by job its mesh
        std::vector<int> polygon_first, corner_first;
        std::vector<Vec2> corners;
        Real size = 0.0;
    };
    // Makes the sections of the faces given; false: the threads here do.
    using SectionMaker = std::function<bool(const Scene&, const std::vector<SectionFace>&, MadeSections&)>;
    // Every region's faces in order (region after region).
    std::vector<SectionFace> section_faces(const Scene& scene);
    // blocked_sets and body_sections of the region whose faces are from `first` on, from the sections made.
    std::vector<ConvexSet> blocked_sets(const MadeSections& made, const Region& region, int first);
    std::vector<std::vector<BodySection>> body_sections(const MadeSections& made, const Region& region, int first);

}  // namespace bolt
