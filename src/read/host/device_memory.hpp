// The device memory of the read's buffers, counted: what is allocated through these calls is the frame's buffers (docs/design.md 3).
// The peak of what the whole device holds (the container, the structures, OptiX's and CUDA's own) is sampled at each allocation.
#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>

namespace bcu {

    struct DeviceMemory {
        std::size_t live = 0, peak = 0;      // the bytes of the buffers allocated here
        std::size_t used_peak = 0;           // the most the device held (total - free) when sampled
    };

    inline DeviceMemory& device_memory() {
        static DeviceMemory m;
        return m;
    }

    inline void sample_device_use() {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            DeviceMemory& m = device_memory();
            m.used_peak = std::max(m.used_peak, total_bytes - free_bytes);
        }
    }

    inline void* device_alloc(std::size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<std::size_t>(bytes, 1)) != cudaSuccess) {
            throw std::runtime_error("out of device memory");
        }
        DeviceMemory& m = device_memory();
        m.live += bytes;
        m.peak = std::max(m.peak, m.live);
        sample_device_use();
        return p;
    }

    inline void device_free(void* p, std::size_t bytes) {
        cudaFree(p);
        device_memory().live -= bytes;
    }

    template <typename T>
    T* device_array(std::size_t n) {
        return static_cast<T*>(device_alloc(n * sizeof(T)));
    }

}  // namespace bcu
