// The shared OptiX context (optix_context.hpp), and the one definition of OptiX's function table.
#include "optix_context.hpp"

#include <cuda_runtime.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <mutex>
#include <stdexcept>
#include <string>

#include "device_memory.hpp"

namespace bolt {

    std::shared_ptr<OptixDeviceContext_t> shared_optix_context() {
        static std::mutex one_at_a_time;
        static std::weak_ptr<OptixDeviceContext_t> held;
        const std::lock_guard<std::mutex> lock(one_at_a_time);
        std::shared_ptr<OptixDeviceContext_t> context = held.lock();
        if (!context) {
            device_walk::check(cudaFree(nullptr), "the device's context");
            OptixDeviceContext made = nullptr;
            OptixDeviceContextOptions options{};
            OptixResult r = optixInit();
            if (r == OPTIX_SUCCESS) {
                r = optixDeviceContextCreate(nullptr, &options, &made);
            }
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error("optix_context: the device's OptiX context: error " + std::to_string(r));
            }
            context.reset(made, [](OptixDeviceContext c) { optixDeviceContextDestroy(c); });
            held = context;
        }
        return context;
    }

}  // namespace bolt
