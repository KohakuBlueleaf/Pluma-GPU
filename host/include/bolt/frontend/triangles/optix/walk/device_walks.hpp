// The builder's walks of a triangle region's cell on an NVIDIA GPU (CUDA and OptiX): the walks of
// build_field_part (unified/build_field.hpp) over the region's ray part, by a device thread an in-entry, the lines
// its stack has no room for walked by later launches (OptiX's programs, the nearest piece traced against the cell's
// structure: walk_structures.hpp), by the same rule with the same keyed numbers, given back as the walks
// build_field_part takes (FieldWalks), every cell of a run in one launch. Optional (CMake option
// BOLT_WITH_GPU_BUILDER), single precision; it refuses by name a region whose content it does not walk.
#pragma once
#include <cstddef>
#include <string>
#include <vector>
#include "bolt/frontend/triangles/region_arrays.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/entries.hpp"

namespace bolt {

    class WalkInputs;
    class WalkStructures;

    // The time of each part of the calls of device_walks, in milliseconds (the device's own clock for
    // plan, lines, walk and download; the host's for the others), and the exits made.
    struct DeviceWalkTimes {
        // The device's: the starting lines planned, then drawn, the walks, the walks down.
        Real plan = 0.0f, lines = 0.0f, walk = 0.0f, download = 0.0f;
        // The host's parts: the flat arrays made (prepare), the device's memory and stream made and freed
        // (device), the walks put back by in-entry (unpack).
        Real prepare = 0.0f, device = 0.0f, unpack = 0.0f;
        // Of `device`: the memory allocated (the device's and the host's blocks).
        Real allocate = 0.0f;
        long exits = 0;
        // The launches of the walks (1, and one more while lines are queued), the first's threads, and the most lines
        // a launch queued.
        int launches = 0, threads = 0;
        long queued_most = 0;
        // The most memory of the device a call held at once (its input and output, the exits, the queue, the exits'
        // order), in bytes.
        long long device_bytes = 0;
    };

    // Makes the device ready (its context, the cost of the first call, and the first memory of the pool its steps
    // share) and gives the time taken, in milliseconds of the host's clock.
    Real device_start();

    // The device (for the record of a run): its SMs, an SM's limits of threads and registers, the warp.
    struct DeviceFacts {
        int sms = 0, threads_per_sm = 0, registers_per_sm = 0, warp = 0;
    };
    DeviceFacts device_facts();

    // "" when the device walks the region, else what of its content it does not walk.
    std::string device_walk_refusal(const RegionArrays& region);

    // One cell to walk: its region's arrays, its geometry and entries (its locator's). All must
    // outlive the call.
    struct DeviceWalkCell {
        const RegionArrays* region = nullptr;
        const CellGeometry* geometry = nullptr;
        const CellEntries* entries = nullptr;
    };

    // The device's memory a run of device_walks or device_fields over `cells` takes for its walks (its arrays, the
    // first room of its exits and queues, the exits' order), taken once from the device's pool and given back to it,
    // which keeps it: the runs take it again without asking the device's driver. Gives the bytes set aside, the exits
    // they hold and the time taken, in milliseconds of the host's clock.
    struct WalkRoom {
        std::size_t bytes = 0, exits = 0;
        Real ms = 0.0f;
    };
    WalkRoom reserve_device_walks(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                  const FieldBuildCounts& counts);

    // The walks of every cell's lines, by cell, in one launch over all their in-entries, traced against `structures`
    // and reading `inputs` (both made from the same cells, in the same order). Throws
    // std::invalid_argument for a region device_walk_refusal refuses and std::runtime_error for a device
    // error.
    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                         const WalkInputs& inputs, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times = nullptr);

}  // namespace bolt
