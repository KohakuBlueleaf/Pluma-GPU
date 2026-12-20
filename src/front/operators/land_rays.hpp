// The landing rule's lines traced against the table's structure (DeviceTable::surfaces): for each line the in-entry
// on the piece it meets first, -1 where it meets a face with no piece there, or nothing.
#pragma once
#include <cuda_runtime.h>

#include <memory>

#include "../empty/table_rays.hpp"

namespace bolt::device_operators {

    struct LandRayParams {
        device_table::TableScene scene;
        OptixTraversableHandle surfaces;
        // By triangle: its piece, or ~ its face.
        const int* surface;
        // By line, in the world.
        const device_table::V3 *origins, *directions;
        int* lands;
    };

    // The pipeline of the lines, of no scene: made once.
    class LandPipeline {
    public:
        LandPipeline();
        LandPipeline(const LandPipeline&) = delete;
        LandPipeline& operator=(const LandPipeline&) = delete;
        ~LandPipeline();
        // `n` lines of `params` (in the device's memory) traced on stream `s`.
        void launch(const LandRayParams* params, int n, cudaStream_t s) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::device_operators
