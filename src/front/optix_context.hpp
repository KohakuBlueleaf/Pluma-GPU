// The OptiX device context that the builder's pipelines share (private to frontend/triangles/optix): making one takes
// over a tenth of a second, whatever is then made on it.
#pragma once
#include <optix.h>

#include <memory>

namespace bolt {

    // The context on the current CUDA device (the CUDA context made if none was), alive while any pipeline holds it;
    // from any thread.
    std::shared_ptr<OptixDeviceContext_t> shared_optix_context();

}  // namespace bolt
