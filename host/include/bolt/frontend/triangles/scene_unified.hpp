// A scene as unified cells (docs/implementation.md 5.1): one cell of the triangle kind
// for each of its regions (the pieces the region owns, their materials, its blocked set)
// and the empty space's cell, which the hand-written kind provides as it is, with the
// scene's environment as its source. The camera as the back end's.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // Which kind of cell a region gets.
    struct KindChoice {
        // The formula kind (frontend/formula, docs/implementation.md 5.5) for every region
        // whose content it accepts; false: the line-built kind for every region (the
        // side-by-side run).
        bool formula = true;
        // The lattice of the formula kind's regular lines.
        FormulaCounts lattice;
        // The lattice of the environment's parallel pencils in the empty space: 2 d^2 directions
        // over the sphere (EmptySpace::sky_pencils); 0: no pencils, the read samples the sky at the
        // receiver (Source::toward_broad). 8 is the pencils to compare with. The one place the
        // programs' default of the sky is defined.
        int sky_d = 0;
        // The COMPARISON setting: every source in its ray form alone (the sky as a lattice of
        // pencils the lamp end draws, the emitters as points with their refinement): never the
        // default. By default the area lamps and the sky are the field form (6.6).
        bool sources_as_rays = false;
    };

    struct UnifiedScene {
        // The regions' cells in the scene's order, then the empty space's cell.
        std::vector<UnifiedCell> cells;
        // By region: the kind its cell is ("formula", or "lines" with the reason the formula
        // kind did not take it).
        std::vector<std::string> kinds;
        CarryCamera camera;
        // By region: the triangle region its cell is made from (the formula kind's cell too wraps one).
        std::vector<TriangleRegion> regions;
        // By region: the pieces its cell owns and its emitters.
        std::vector<int> pieces, emitters;
        // The pieces dropped as slivers by the clipping (the area, in the scene's units).
        Real dropped_area = 0.0;
    };

    // The scene's cells. A region's counts are the run's override for it if set, else its
    // own if set, else n and K; a region's medium (scene.media) fills its cell. A region whose
    // content the formula kind accepts gets it (`kind`); the others the line-built kind. Throws
    // std::invalid_argument for a medium outside its range and what the ownership refuses (a
    // channel of an albedo outside [0, 1), one surface given twice) and std::runtime_error
    // for a two-sided surface lying in a face's plane.
    // Where `cut` keeps the pieces (TriangleCut::keep) the cells lend no triangles and no mirrors: cells to build field
    // parts of, not to draw.
    UnifiedScene unified_scene(std::shared_ptr<const Scene> scene, int n, int K,
                               const std::vector<CellCounts>& counts = {}, const KindChoice& kind = {},
                               const PlaneGrouper& grouper = {}, const CutMaker& cut = {},
                               const TwiceCheck& none_twice = {}, const SectionMaker& sections = {},
                               const TrianglesSize& size_of = {});

    // The scene's pinhole as the back end's camera.
    CarryCamera carry_camera(const Camera& camera);

}  // namespace bolt
