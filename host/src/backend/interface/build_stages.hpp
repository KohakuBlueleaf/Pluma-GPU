// The stages of build_interface (docs/implementation.md 3), in the order they run: each
// takes the interface the stages before it made and the cells, and adds its own product.
// Private to backend/interface.
#pragma once

#include <vector>

#include "bolt/backend/interface/interface.hpp"

namespace bolt::interface_build {

    // 1. The cells' counts and placed regions, and where each cell's faces begin in the
    // interface's face index (throws std::invalid_argument for a cell that is not legal).
    void place_cells(Interface& itf, const std::vector<AssemblyCell>& cells);
    // 2. Each face's grid: n_u x n_v cells (the cell's own counts, or the rule of section 3
    // from the cell's n), and the face-indexed tables of parts and pieces made empty.
    void grids(Interface& itf, const std::vector<AssemblyCell>& cells);

    // A face's polygon in its (s, t): the cell's own, or the region's.
    Polygon face_polygon(const Interface& itf, const std::vector<AssemblyCell>& cells, int cell, int face);
    // 3. Shared parts: coplanar faces of opposite normals, their polygons intersected.
    void shared_parts(Interface& itf, const std::vector<AssemblyCell>& cells);
    // 4. Exposed parts: each face minus its shared parts.
    void exposed_parts(Interface& itf, const std::vector<AssemblyCell>& cells);
    // 5. Open supports: each part minus the blocked set of side a's face; the parts' areas.
    void open_supports(Interface& itf, const std::vector<AssemblyCell>& cells, const ClassMerger& merger);
    // 6. The lines that cut each face, by face index: the planes of the touching cells'
    // faces along their contacts, from the first contact to the last.
    std::vector<std::vector<FaceCut>> cut_lines(const Interface& itf);
    // 7. Pieces: each grid cell of each face intersected with each part's open support, cut by
    // the lines, in connected components.
    // A piece of a shared part is also cut by the other side's grid cells and lines.
    void pieces(Interface& itf, const std::vector<std::vector<FaceCut>>& cuts);
    // 8. Each piece of a shared part is paired with the piece of the
    // other side that is the same piece (itf.twin), and the two have one area. Throws
    // std::logic_error for a piece with no twin or with two.
    void twins(Interface& itf);

}  // namespace bolt::interface_build
