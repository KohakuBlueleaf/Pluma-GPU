// The pieces' neighbours (backend/interface, piece_neighbours and piece_neighbours_across) found on an NVIDIA GPU
// (CUDA) from the pieces held there: the same pairs, both kinds in one pass. Single precision. Optional
// (BOLT_WITH_GPU_BUILDER).
#pragma once

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/frontend/triangles/optix/pieces/device_pieces.hpp"

namespace bolt {

    // The lists of `itf`'s pieces, which `held` holds. Throws std::runtime_error where there are too many to count.
    PieceNeighbours device_piece_neighbours(const Interface& itf, const HeldPieces& held);

}  // namespace bolt
