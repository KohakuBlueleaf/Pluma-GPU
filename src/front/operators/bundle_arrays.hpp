// The channels' listed faces found on the device (private to frontend/triangles/optix): backend/channels/
// bundle_reach.hpp's problem, solved by bundle_kernel.cu.
#pragma once

#include "bolt/backend/channels/bundle_reach.hpp"

namespace bolt::device_operators {

    // On `stream` (a cudaStream_t), waited for.
    BundleLists device_bundle_lists(const BundleProblem& problem, void* stream);

}  // namespace bolt::device_operators
