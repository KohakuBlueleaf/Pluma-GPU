// The light maps on the card (BOLT_LAMP_DEVICE=1): the plain-data interface of the rasteriser's kernels (device_maps.cu), which the
// host driver (device_builder.cpp) calls. A map is made by RASTER because what it stores (coverage of a lattice cell, the planes and
// surfaces that reach it, the edges) is what only a raster gives; the first meeting of a lattice point is the nearest covering triangle.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/kept/maps/raster.hpp"

namespace bolt::lamp_device {

    // One view's map in the layout of the container (docs/format.md lhit.*, lcell.*), on the card: what the read takes. Arrays by lattice
    // point (row-major in the view); plane and group lists by lattice point through their `first` offsets.
    struct ViewResident {
        int points = 0, planes = 0, groups = 0;
        int* hit_cell = nullptr;           // [points] the cell met first, -1 none
        int* hit_i = nullptr;              // [points x 3] kind key_known side
        std::uint64_t* hit_key = nullptr;  // [points]
        float* hit_f = nullptr;            // [points x 7] unresolved(3) distance normal(3)
        int* cell_i = nullptr;             // [points x 5] partial count overflow group_overflow groups
        int* plane_first = nullptr;        // [points + 1]
        float* plane_f = nullptr;          // [planes x 5] normal(3) offset cover
        int* plane_i = nullptr;            // [planes x 2] covered varies
        int* group_first = nullptr;        // [points + 1]
        float* group_f = nullptr;          // [groups x 2] nearest farthest
        int* group_i = nullptr;            // [groups x 3] component open sheets
        int* component = nullptr;          // [triangles] the component of each lent triangle (lview.component)
        int triangles = 0;
        std::shared_ptr<void> memory;  // owns the arrays above
        std::size_t bytes = 0;
    };

    // What one view's raster made, for the host copy of the map (hits: the host's PencilHit, bands of PENCIL_BAND_ROWS lattice rows of
    // the host's PencilCell, null where no lattice cell of the band has a plane or a surface) and the counts of the host's map.
    struct ViewOut {
        std::vector<std::shared_ptr<PencilCell[]>> bands;
        long submitted = 0, aside = 0, tested = 0, covered = 0, components = 0;
        ViewResident resident;
    };

    // The maps' triangle table in the container's layout (ltri.index, ltri.cell, ltri.key: one row for each distinct (cell, key) of the lent
    // triangles, ordered by (cell, key), the triangle's number in the order of the carrier's cells and their lent triangles; where a key repeats
    // in a cell the last triangle's number is the row's, as the host's table holds it), on the card. `count` is ltri.size of the table.
    struct TriangleTable {
        int count = 0;
        int* index = nullptr;
        int* cell = nullptr;
        std::uint64_t* key = nullptr;
        std::shared_ptr<void> memory;
        std::size_t bytes = 0;
    };

    struct Scene;  // the lent triangles and their adjacency, on the card
    struct Gpu;    // one worker: a stream and the scratch of a view's raster, over a scene

    // Uploads the lent triangles and finds their adjacency by the edges they share; edges / shared as the host's Adjacency counts them.
    std::shared_ptr<Gpu> gpu_prepare(const std::vector<read2::Flat>& flat, long* edges, long* shared);

    // Gives back to the driver what the pool of the kept maps still holds (after they are released).
    void release_pool();

    // The table of the lent triangles of the worker's scene (made on its stream, waited for).
    std::shared_ptr<TriangleTable> gpu_triangle_table(Gpu& gpu);

    // Another worker over the same triangles (its own stream and scratch), for making several maps at once.
    std::shared_ptr<Gpu> gpu_worker(const Gpu& other);
    std::shared_ptr<Gpu> gpu_worker(const std::shared_ptr<Scene>& scene);

    // One view: false and `why` when the stage refuses it (the pairs of triangle and tile over the budget; the host stage then runs).
    // `hits` has width x height entries, `component` one per lent triangle. `keep_resident` makes the container layout on the card.
    // `host_hits`, `host_cells`: whether the host's copy of the hits, the components and the cell records is made (false: only the card
    // holds them; the host's arrays are left as they are).
    bool gpu_view(Gpu& gpu, const read2::View& view, const std::vector<char>& active, Real round, bool keep_resident,
                  bool host_hits, bool host_cells, std::size_t budget_bytes, PencilHit* hits, int* component, ViewOut* out,
                  std::string* why);

    // The bytes the card holds for the stage, counted from the sizes of what was allocated: the triangles and their adjacency (once), and
    // a worker's scratch.
    std::size_t gpu_scene_bytes(const Gpu& gpu);
    std::size_t gpu_bytes(const Gpu& gpu);

}  // namespace bolt::lamp_device
