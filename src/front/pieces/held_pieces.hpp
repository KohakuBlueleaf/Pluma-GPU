// The numbered pieces held on the device (private to frontend/triangles/optix).
#pragma once
#include "../device_memory.hpp"
#include "bolt/frontend/triangles/optix/pieces/device_pieces.hpp"
#include "piece_arrays.hpp"

namespace bolt {

    struct HeldPieces {
        cudaStream_t stream = nullptr;
        int count = 0, polygons = 0, corners = 0;
        device_pieces::PieceOut at{};
        // Each piece's arrays, in one block, after the stream they are freed on.
        std::unique_ptr<device_walk::PoolBlock> block;
        HeldPieces();
        HeldPieces(const HeldPieces&) = delete;
        HeldPieces& operator=(const HeldPieces&) = delete;
        ~HeldPieces();
        void wait() const;
    };

}  // namespace bolt
