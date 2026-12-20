// The hand-over across the shared parts (backend/interface, hand_over) made on an NVIDIA GPU (CUDA) from the pieces
// held there. Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include "bolt/frontend/triangles/optix/pieces/device_pieces.hpp"

namespace bolt {

    // The values as they lie on the device (optix/handover/held_handover.hpp).
    struct HeldHandOver;

    // The triplets of hand_over(itf, m) for `itf`'s pieces, which `held` holds, in the order of the columns, then the
    // rows; `kept`, where given, is set to the same values held on the device (null: none). Throws std::runtime_error
    // where there are too many to count.
    Triplets device_hand_over(const Interface& itf, const HeldPieces& held, int m,
                              std::shared_ptr<HeldHandOver>* kept = nullptr);

}  // namespace bolt
