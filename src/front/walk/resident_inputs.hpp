// The walks' inputs held on the device across runs (walk_inputs.hpp; private to frontend/triangles/optix): the block
// with the walk's view of its cells (Cell), the run's numbering of their in-entries and the entry pieces as their
// starting lines' plans read them.
#pragma once
#include <cstddef>
#include <vector>

#include "bolt/scene/types.hpp"
#include "bolt/unified/entries.hpp"
#include "../device_memory.hpp"
#include "start_lines.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    struct ResidentInputs {
        DeviceBlock block;
        // The cells on the device, and their number.
        const Cell* cells = nullptr;
        std::size_t cell_count = 0;
        const LineFace* line_faces = nullptr;
        // The run's numbering: cell c's in-entries from entry_first[c], and by in-entry its cell (on the host and on
        // the device).
        std::vector<int> entry_first, cell_of_entry;
        const int* entry_cells = nullptr;
        // The entry pieces, every cell's in turn; the threads drawing their lines (K^2 a piece), and the most fan
        // triangles their polygons make (two less than a polygon's vertices).
        const PlanPiece* pieces = nullptr;
        int piece_count = 0, threads = 0;
        std::size_t fan_most = 0;
        // The scene's textures, their bytes, the sRGB code's linear values (empty when no material reads a texture)
        // and the GGX lobe's six tables (empty when no material has the metallic-roughness law or a coat).
        const Texture* textures = nullptr;
        const unsigned char* texels = nullptr;
        const Real* srgb = nullptr;
        const Real* tables[6] = {};
        Real ms = 0.0f;
    };

    // The device's kind of a material (walk_arrays.hpp), -1 for one it does not walk.
    int device_kind(const bolt::Material& m);

    // Whether a point of a piece of this material reads its triangle of the scene (Parent): a material with a texture
    // (the texture coordinates) or a normal map (the tangents). A smooth triangle's is read whatever its material.
    bool reads_parent(const bolt::Material& m);

    // The most triangles the fans of a cell's entry pieces have: two less than its vertices a polygon.
    std::size_t fan_most(const CellEntries& entries);

}  // namespace bolt::device_walk
