#include "bolt/frontend/triangles/scene_unified.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/empty/scene_sources.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/geometry/slice.hpp"
#include "bolt/material/medium.hpp"
#include "../../geometry/load_cells.hpp"
#include "../../geometry/load_meshes.hpp"

namespace bolt {

    namespace {

        // The scene's largest coordinate: what the tolerance of "a point lies on a surface's
        // plane" is taken against (as the ownership's plane groups take it).
        Real scene_size(const Scene& scene) {
            Real size = 0.0;
            const std::size_t n = scene.triangles.size();
#pragma omp parallel for schedule(static) reduction(max : size) if (n > 1024)
            for (std::size_t i = 0; i < n; ++i) {
                for (const Vec3& p : scene.triangles[i].p) {
                    size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                }
            }
            return size;
        }

        // The sphere that holds every region: the centre of their corners' bounding box
        // and the distance to its far corner.
        void bounding_sphere(const Scene& scene, Vec3* centre, Real* radius) {
            const Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            for (const Region& r : scene.regions) {
                for (int f = 0; f < r.face_count(); ++f) {
                    for (const Vec3& p : r.polygon(f)) {
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                }
            }
            if (scene.regions.empty()) {
                lo = hi = Vec3{};
            }
            *centre = 0.5 * (lo + hi);
            *radius = 0.5 * length(hi - lo);
        }

    }  // namespace

    UnifiedScene unified_scene(std::shared_ptr<const Scene> scene, int n, int K, const std::vector<CellCounts>& counts,
                               const KindChoice& kind, const PlaneGrouper& grouper, const CutMaker& cut,
                               const TwiceCheck& none_twice, const SectionMaker& sections,
                               const TrianglesSize& size_of) {
        // A medium fills the region it names (validate_media refuses one outside its range).
        validate_media(*scene);
        std::vector<const Medium*> medium_of(scene->regions.size(), nullptr);
        for (const Medium& m : scene->media) {
            medium_of[static_cast<std::size_t>(m.region)] = &m;
        }
        if (load::session) {
            load::session->generate = load::session->lap();
        }
        const Ownership own = own_scene(*scene, grouper, cut, none_twice, size_of);
        if (load::session) {
            load::session->clip = load::session->lap();
        }
        if (own.kept && kind.formula) {
            throw std::invalid_argument(
                "unified_scene: the formula kind reads every piece; the cut's maker keeps them");
        }
        // The meshes' sections made outside, or the meshes indexed for the threads here.
        MadeSections made;
        std::vector<int> face_first{0};
        for (const Region& r : scene->regions) {
            face_first.push_back(face_first.back() + r.face_count());
        }
        const bool sliced = sections && sections(*scene, section_faces(*scene), made);
        // The meshes indexed whole, or (BOLT_FAST_LOAD) as runs a region selects from.
        std::optional<load::Meshes> index;
        if (!sliced) {
            index.emplace(*scene);
        }
        if (load::session) {
            load::session->mesh = load::session->lap();
        }
        const Real tolerance = numerics().plane_group_distance * (sliced ? made.size : scene_size(*scene));
        // The cells' surfaces: a thread a cell, for none needs another's; of those that refuse, the first is told.
        const int cell_count = static_cast<int>(scene->regions.size());
        std::vector<std::optional<TriangleRegion>> regions(scene->regions.size());
        std::vector<std::string> refusals(scene->regions.size());
        std::vector<std::optional<UnifiedCell>> surfaces(scene->regions.size());
        std::vector<std::exception_ptr> failures(scene->regions.size());
#pragma omp parallel for schedule(dynamic, 1) if (cell_count > 1)
        for (int i = 0; i < cell_count; ++i) {
            const std::size_t c = static_cast<std::size_t>(i);
            try {
                const Region& r = scene->regions[c];
                const CellCounts given = c < counts.size() ? counts[c] : CellCounts{};
                const int cell_n = given.n > 0 ? given.n : r.n > 0 ? r.n : n;
                const int cell_K = given.K > 0 ? given.K : r.K > 0 ? r.K : K;
                MeshIndex local;
                const MeshIndex& meshes = sliced ? local : index->select(r, load::enabled(), local);
                refusals[c] = kind.formula ? formula_refusal(*scene, own.cells[c], medium_of[c])
                                           : "the line-built kind was asked for";
                // The formula kind adds the medium itself (9.5): its triangle cell is the surfaces only.
                regions[c].emplace(scene, i, own.cells[c], cell_n, cell_K,
                                   sliced ? blocked_sets(made, r, face_first[c]) : blocked_sets(meshes, r), tolerance,
                                   refusals[c].empty() ? nullptr : medium_of[c],
                                   sliced ? body_sections(made, r, face_first[c]) : body_sections(*scene, meshes, r),
                                   own.kept);
                surfaces[c] = regions[c]->unified_cell();
            } catch (...) {
                failures[c] = std::current_exception();
            }
        }
        UnifiedScene out;
        for (std::size_t c = 0; c < scene->regions.size(); ++c) {
            if (failures[c]) {
                std::rethrow_exception(failures[c]);
            }
        }
        // The formula cells themselves, by several threads when BOLT_FAST_LOAD asks (load::cells; the checking run makes
        // them twice, so then the surfaces are copied and not moved).
        load::cells(out, scene->regions.size(), [&](std::size_t c, UnifiedScene& out, bool) {
            const Region& r = scene->regions[c];
            const std::string& refusal = refusals[c];
            const TriangleRegion& region = *regions[c];
            UnifiedCell surface = load::checking() ? UnifiedCell(*surfaces[c]) : std::move(*surfaces[c]);
            if (refusal.empty()) {
                out.cells.push_back(formula_cell(std::move(surface), scene, own.cells[c], kind.lattice, medium_of[c],
                                                 r.name, region.lobe_of(), region.event_place(), region.event_start(),
                                                 region.lobe_kernel_of(), region.lattice_of()));
                out.kinds.push_back(medium_of[c] ? "formula (with its medium)" : "formula");
            } else {
                out.cells.push_back(std::move(surface));
                out.kinds.push_back("lines (" + refusal + ")");
            }
            out.regions.push_back(region);
            out.pieces.push_back(region.piece_count());
            out.emitters.push_back(region.emitter_count());
        });
        out.dropped_area = own.dropped_sum;
        Vec3 centre{};
        Real radius = 0.0;
        bounding_sphere(*scene, &centre, &radius);
        // The empty space: the scene's lamps without geometry and its sky, every one read
        // (frontend/empty).
        out.cells.push_back(scene_empty_space(*scene, centre, radius, kind.sky_d, kind.sources_as_rays));
        out.camera = carry_camera(scene->camera);
        return out;
    }

    CarryCamera carry_camera(const Camera& camera) {
        CarryCamera c;
        c.position = camera.eye;
        c.forward = camera.forward;
        c.up = camera.up;
        c.fov_x_degrees = 2.0 * std::atan(camera.tan_half_x) * 180.0 / PI;
        c.width = camera.width;
        c.height = camera.height;
        return c;
    }

}  // namespace bolt
