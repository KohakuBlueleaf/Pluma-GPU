// The original builder's part A (patch_legacy.cpp), for the check of the patches.
#pragma once

#include <memory>
#include <vector>

#include "formula_patches.hpp"

namespace bolt::detail {

    std::unique_ptr<ShapeA> legacy_shape_a(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                           const CellEntries& entries);

}  // namespace bolt::detail
