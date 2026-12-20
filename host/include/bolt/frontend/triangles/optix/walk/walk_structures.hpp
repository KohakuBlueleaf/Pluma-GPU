// What the device walks trace against and launch, made once before the runs (OptiX): the walks' pipeline
// (walk_programs.cu) on the device's context, of no scene (WalkPipeline: made while the host makes the scene), and
// one geometry acceleration structure a cell over its region's pieces in the cell's frame (triangle i the piece i; a
// piece lying in a face left out). Every run of device_walks or device_fields over the same cells, in the same order,
// launches them.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"

namespace bolt {

    namespace device_walk {
        struct Run;
    }

    class WalkStructures;

    class WalkPipeline {
    public:
        // The device's context (its first call) and OptiX's, the walks' pipeline made and launched once on no works
        // (the cost of a first launch, taken here and not by a run).
        WalkPipeline();
        ~WalkPipeline();
        WalkPipeline(const WalkPipeline&) = delete;
        WalkPipeline& operator=(const WalkPipeline&) = delete;

        // The device's memory held (the records and the launches' parameters), in bytes, and the time taken, in
        // milliseconds of the host's clock.
        std::size_t bytes() const;
        Real setup_ms() const;
        // The pipeline's stacks in bytes a thread: the raygen's continuation stack and the pipeline's.
        unsigned raygen_stack() const;
        unsigned continuation_stack() const;

    private:
        friend class WalkStructures;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class WalkStructures {
    public:
        // The structures of `cells` (their regions' pieces, read now), built and compacted, launched by `pipeline`
        // (which outlives them).
        WalkStructures(const WalkPipeline& pipeline, const std::vector<DeviceWalkCell>& cells);
        ~WalkStructures();
        WalkStructures(const WalkStructures&) = delete;
        WalkStructures& operator=(const WalkStructures&) = delete;

        // The cells, and the pieces of cell c, as made.
        std::size_t cells() const;
        std::size_t pieces(std::size_t c) const;
        // The device's memory held (the structures and their handles), in bytes, and the time taken to make them, in
        // milliseconds of the host's clock.
        std::size_t bytes() const;
        Real setup_ms() const;

        // The most threads of a launch of the walks running at once: its SMs, each holding as many as its threads and
        // registers allow at the programs' register count.
        int resident_threads() const;
        // The launches' parameters: `run` (`run.cells` in the order of the cells made) put in the block `slot` (of
        // WALK_SLOTS) on `stream` (a cudaStream_t), for the launches after on the stream.
        static constexpr int WALK_SLOTS = 3;
        void set_walks(const device_walk::Run& run, int slot, void* stream) const;
        // The walks of the run in the block `slot` by `threads` threads, one work each (walk_lines), on `stream`. The
        // launches of one stream at a time.
        void launch_walks(int slot, int threads, void* stream) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt
