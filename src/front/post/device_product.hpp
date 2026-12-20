// The product of a run of device_fields kept on the device (private to frontend/triangles/optix): the exits and the
// own beams where the post left them, and by cell of the run where its parts of them start.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "../device_memory.hpp"
#include "post_arrays.hpp"

namespace bolt {

    struct DeviceProduct {
        cudaStream_t stream = nullptr;
        // The post's work and product blocks, given back on `stream`.
        std::unique_ptr<device_walk::PoolBlock> work, grid;
        device_walk::PinnedBlock down;
        const device_walk::ProductExit* exits = nullptr;
        const device_walk::ProductBeam* beam = nullptr;
        // By run-wide in-entry where its exits start (one more at the end); by cell (one more at the end) its first
        // in-entry, exit and own beam.
        std::vector<int> exit_start;
        std::vector<std::size_t> entry_first, exit_first, own_first;
        DeviceProduct() = default;
        DeviceProduct(const DeviceProduct&) = delete;
        DeviceProduct& operator=(const DeviceProduct&) = delete;
        ~DeviceProduct() {
            work.reset();
            grid.reset();
            if (stream) {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
        }
    };

}  // namespace bolt
