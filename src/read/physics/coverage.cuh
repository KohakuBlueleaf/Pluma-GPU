// Whether a piece is there at a world point (region_content.cpp there): a partly covered surface of coverage 0 there is not (a hole of an alpha test); every
// other piece is. `share` is what a partly covered piece lets through (1 - coverage), an opaque one nothing.
#pragma once
#include "src/read/physics/material.cuh"

namespace bcu {

    BCU_FN bool piece_there(const SceneView& s, int row, float3 world) {
        return s.piece_partial[row] == 0 || coverage_at(s, s.piece_tri[row], s.piece_mat[row], world) > 0.0f;
    }

    BCU_FN float piece_share(const SceneView& s, int row, float3 world) {
        return s.piece_partial[row] == 0 ? 0.0f : 1.0f - coverage_at(s, s.piece_tri[row], s.piece_mat[row], world);
    }

}  // namespace bcu
