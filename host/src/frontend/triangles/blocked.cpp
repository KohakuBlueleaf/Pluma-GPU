#include "bolt/frontend/triangles/blocked.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt {

    namespace {

        // The box of a face of the region, widened as the meshes' boxes are.
        void face_box(const Region& region, int f, Vec3* lo, Vec3* hi) {
            *lo = {INFINITY, INFINITY, INFINITY};
            *hi = {-INFINITY, -INFINITY, -INFINITY};
            for (const Vec3& p : region.polygon(f)) {
                *lo = {std::min(lo->x, p.x), std::min(lo->y, p.y), std::min(lo->z, p.z)};
                *hi = {std::max(hi->x, p.x), std::max(hi->y, p.y), std::max(hi->z, p.z)};
            }
            const Real w = numerics().mesh_box_pad * std::max({hi->x - lo->x, hi->y - lo->y, hi->z - lo->z});
            *lo = *lo - Vec3{w, w, w};
            *hi = *hi + Vec3{w, w, w};
        }

    }  // namespace

    std::vector<ConvexSet> blocked_sets(const MeshIndex& meshes, const Region& region) {
        std::vector<ConvexSet> out;
        for (int f = 0; f < region.face_count(); ++f) {
            const RegionFace rf = region.face(f);
            Vec3 lo, hi;
            face_box(region, f, &lo, &hi);
            out.push_back(intersect(blocked_set(meshes, PlaneCoords{rf.origin, rf.eu, rf.ev}, lo, hi),
                                    ConvexSet{face_polygon_st(region, f)}));
        }
        return out;
    }

    std::vector<std::vector<BodySection>> body_sections(const Scene& scene, const MeshIndex& meshes,
                                                        const Region& region) {
        std::vector<std::vector<BodySection>> out(static_cast<std::size_t>(region.face_count()));
        for (std::size_t k = 0; k < meshes.meshes.size(); ++k) {
            int material = -1;
            for (const Triangle& t : meshes.triangles[k]) {
                const Material& m = scene.materials[static_cast<std::size_t>(t.material)];
                if (m.gltf && m.transmission > 0.0) {
                    material = t.material;
                    break;
                }
            }
            if (material < 0) {
                continue;
            }
            for (int f = 0; f < region.face_count(); ++f) {
                Vec3 lo, hi;
                face_box(region, f, &lo, &hi);
                if (!box_meets(meshes, k, lo, hi)) {
                    continue;
                }
                const RegionFace rf = region.face(f);
                // The mesh's box (widened) on one side of the face's plane: no section.
                bool above = true, below = true;
                for (int corner = 0; corner < 8; ++corner) {
                    const Vec3 c{(corner & 1) ? meshes.hi[k].x : meshes.lo[k].x,
                                 (corner & 2) ? meshes.hi[k].y : meshes.lo[k].y,
                                 (corner & 4) ? meshes.hi[k].z : meshes.lo[k].z};
                    const Real d = dot(c - rf.origin, rf.normal);
                    above = above && d > 0.0;
                    below = below && d < 0.0;
                }
                if (above || below) {
                    continue;
                }
                ConvexSet section = intersect(blocked_set(meshes.triangles[k], PlaneCoords{rf.origin, rf.eu, rf.ev}),
                                              ConvexSet{face_polygon_st(region, f)});
                if (!section.empty()) {
                    out[static_cast<std::size_t>(f)].push_back({std::move(section), material});
                }
            }
        }
        return out;
    }

    std::vector<ConvexSet> blocked_sets(const Scene& scene, const Region& region) {
        return blocked_sets(mesh_index(scene.triangles), region);
    }

    std::vector<SectionFace> section_faces(const Scene& scene) {
        std::vector<SectionFace> out;
        for (const Region& region : scene.regions) {
            for (int f = 0; f < region.face_count(); ++f) {
                const RegionFace rf = region.face(f);
                SectionFace face{{rf.origin, rf.eu, rf.ev}, {}, {}, face_polygon_st(region, f)};
                face_box(region, f, &face.lo, &face.hi);
                out.push_back(std::move(face));
            }
        }
        return out;
    }

    namespace {

        // One job's section, appended to `out`.
        void append_section(const MadeSections& made, int job, ConvexSet& out) {
            const std::size_t j = static_cast<std::size_t>(job);
            for (int p = made.polygon_first[j]; p < made.polygon_first[j + 1]; ++p) {
                const Vec2* corners = made.corners.data();
                out.emplace_back(corners + made.corner_first[static_cast<std::size_t>(p)],
                                 corners + made.corner_first[static_cast<std::size_t>(p) + 1]);
            }
        }

    }  // namespace

    std::vector<ConvexSet> blocked_sets(const MadeSections& made, const Region& region, int first) {
        std::vector<ConvexSet> out;
        for (int f = 0; f < region.face_count(); ++f) {
            const std::size_t at = static_cast<std::size_t>(first + f);
            ConvexSet all;
            for (int j = made.first[at]; j < made.first[at + 1]; ++j) {
                append_section(made, j, all);
            }
            out.push_back(std::move(all));
        }
        return out;
    }

    std::vector<std::vector<BodySection>> body_sections(const MadeSections& made, const Region& region, int first) {
        std::vector<std::vector<BodySection>> out(static_cast<std::size_t>(region.face_count()));
        for (int f = 0; f < region.face_count(); ++f) {
            const std::size_t at = static_cast<std::size_t>(first + f);
            const RegionFace rf = region.face(f);
            for (int j = made.first[at]; j < made.first[at + 1]; ++j) {
                const std::size_t k = static_cast<std::size_t>(made.jobs[static_cast<std::size_t>(j)]);
                if (made.glass[k] < 0) {
                    continue;
                }
                // The mesh's box (widened) on one side of the face's plane: no section.
                bool above = true, below = true;
                for (int corner = 0; corner < 8; ++corner) {
                    const Vec3 c{(corner & 1) ? made.hi[k].x : made.lo[k].x, (corner & 2) ? made.hi[k].y : made.lo[k].y,
                                 (corner & 4) ? made.hi[k].z : made.lo[k].z};
                    const Real d = dot(c - rf.origin, rf.normal);
                    above = above && d > 0.0;
                    below = below && d < 0.0;
                }
                if (above || below) {
                    continue;
                }
                ConvexSet section;
                append_section(made, j, section);
                if (!section.empty()) {
                    out[static_cast<std::size_t>(f)].push_back({std::move(section), made.glass[k]});
                }
            }
        }
        return out;
    }

}  // namespace bolt
