// The device programs of the walks on OptiX (walk_structures.hpp, launch_walks): the launch's threads walk the run's
// in-entries or the queued lines by walk_device.cuh's walk_lines, the nearest piece found by OptiX's trace against the
// cell's acceleration structure (optix_trace.cuh).
#include <type_traits>

#include "optix_trace.cuh"
#include "walk_device.cuh"

using bolt::Real;
using namespace bolt::device_walk;

extern "C" {
__constant__ WalkParams params;
}

static_assert(std::is_same<OptixTraversableHandle, unsigned long long>::value, "WalkParams' handles are OptiX's");

namespace {

    // The walk's `find` (march's search, walk_lines' one call): nearest's piece and t over the cell S, traced. A hole's
    // search again starts past the t the trace gave.
    struct TracedNearest {
        __device__ int operator()(const Cell& S, V3 o, V3 d, int skip_a, int skip_b, Real* t, Real t_lo) const {
            const int cell = static_cast<int>(&S - params.run.cells);
            const NearestHit h = trace_nearest(params.handles[cell], o, d, t_lo, *t, skip_a, skip_b, cell);
            if (h.piece >= 0) {
                *t = h.t;
            }
            return h.piece;
        }
    };

}  // namespace

// Every launch index a work of the walks (walk_lines): the module holds one copy of the walk.
extern "C" __global__ void __raygen__walk() {
    walk_lines(params.run, static_cast<int>(optixGetLaunchIndex().x), static_cast<int>(optixGetLaunchDimensions().x),
               TracedNearest{});
}

extern "C" __global__ void __anyhit__skip_planes() {
    skip_planes(params.run.cells);
}

extern "C" __global__ void __closesthit__nearest() {
    closest_piece();
}

extern "C" __global__ void __miss__none() {
}
