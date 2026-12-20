// The position pieces of an interface (backend/interface: open supports, pieces, twins) made on an NVIDIA GPU (CUDA), a
// grid cell of each part at a time. Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/interface/interface.hpp"

namespace bolt {

    // The numbered pieces as they lie on the device (optix/pieces/held_pieces.hpp).
    struct HeldPieces;

    // The parts' open supports, the pieces, what was dropped and the twins of `itf`, whose parts are made and whose
    // faces `cuts` cut: the host's numbering, a piece's polygons not always the host's (the same area). The parts'
    // `classes` are not filled. Returns the pieces held on the device. Throws std::runtime_error, `itf` unchanged,
    // where a room of the kernels is too small.
    std::shared_ptr<HeldPieces> device_make_pieces(Interface& itf, const std::vector<AssemblyCell>& cells,
                                                   const std::vector<std::vector<FaceCut>>& cuts);

    // The pieces of `itf`, made by the host, held on the device the same way.
    std::shared_ptr<HeldPieces> device_hold_pieces(const Interface& itf);

}  // namespace bolt
