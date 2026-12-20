// The device's memory and clock as the host side of the device's work holds them (private to
// frontend/triangles/optix): a block of the device's memory, of its kept pool or of the host's freed with its owner, a
// pair of the device's events, a status checked.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt::device_walk {

    using Clock = std::chrono::steady_clock;

    inline Real ms_since(Clock::time_point t) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t).count();
    }

    inline void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("device_walks: ") + what + ": " + cudaGetErrorString(status));
        }
    }

    // A pair of the device's events, read in milliseconds.
    struct Timer {
        cudaEvent_t begin = nullptr, end = nullptr;
        Timer() {
            check(cudaEventCreate(&begin), "cudaEventCreate");
            check(cudaEventCreate(&end), "cudaEventCreate");
        }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;
        ~Timer() {
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
        Real elapsed() const {
            static_assert(sizeof(Real) == sizeof(0.0F), "the device walks are built in single precision");
            Real ms = 0.0f;
            check(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
            return ms;
        }
    };

    // Memory of the device, or of the host, freed with its owner. The host's is ordinary (pageable) memory:
    // a block of page-locked memory copies faster (4 ms against 7 ms up, 3 against 14-22 down for the
    // workshop's 160 000 entries) but takes 56-67 ms to allocate, more than it saves in one call; for the
    // reading room's product (287 MB) it takes 142 ms to allocate and 38 to free and copies no faster (32 ms).
    struct DeviceBlock {
        char* data = nullptr;
        std::size_t size = 0;
        DeviceBlock() = default;
        DeviceBlock(const DeviceBlock&) = delete;
        DeviceBlock& operator=(const DeviceBlock&) = delete;
        ~DeviceBlock() {
            if (data) {
                cudaFree(data);
            }
        }
        void allocate(std::size_t bytes) {
            if (data) {
                cudaFree(data);
                data = nullptr;
                size = 0;
            }
            check(cudaMalloc(&data, std::max<std::size_t>(bytes, 1)), "cudaMalloc");
            size = std::max<std::size_t>(bytes, 1);
        }
    };
    // The device's pool of memory ordered on streams (cudaMallocAsync), set to keep what is given back to it: a block
    // taken again of what it keeps costs no call to the device's driver (the first block it is given costs the most).
    inline cudaMemPool_t kept_pool() {
        int device = 0;
        cudaMemPool_t pool = nullptr;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetDefaultMemPool(&pool, device), "cudaDeviceGetDefaultMemPool");
        unsigned long long keep = ~0ULL;
        check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep), "cudaMemPoolSetAttribute");
        return pool;
    }

    // A stream, destroyed with its owner.
    struct Stream {
        cudaStream_t stream = nullptr;
        Stream() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
        Stream(const Stream&) = delete;
        Stream& operator=(const Stream&) = delete;
        ~Stream() { cudaStreamDestroy(stream); }
    };

    // Memory of the kept pool, taken and given back on `stream` (which outlives the block), given back with its owner.
    struct PoolBlock {
        char* data = nullptr;
        std::size_t size = 0;
        cudaStream_t stream = nullptr;
        explicit PoolBlock(cudaStream_t s) : stream(s) {}
        PoolBlock(const PoolBlock&) = delete;
        PoolBlock& operator=(const PoolBlock&) = delete;
        ~PoolBlock() {
            if (data) {
                cudaFreeAsync(data, stream);
            }
        }
        void release() {
            if (data) {
                check(cudaFreeAsync(data, stream), "cudaFreeAsync");
                data = nullptr;
                size = 0;
            }
        }
        void allocate(std::size_t bytes) {
            release();
            check(cudaMallocAsync(reinterpret_cast<void**>(&data), std::max<std::size_t>(bytes, 1), stream),
                  "cudaMallocAsync");
            size = std::max<std::size_t>(bytes, 1);
        }
    };

    struct HostBlock {
        char* data = nullptr;
        HostBlock() = default;
        HostBlock(const HostBlock&) = delete;
        HostBlock& operator=(const HostBlock&) = delete;
        ~HostBlock() { std::free(data); }
        void allocate(std::size_t bytes) {
            std::free(data);
            data = static_cast<char*>(std::malloc(std::max<std::size_t>(bytes, 1)));
        }
    };

    // Page-locked memory of the host (the device copies to it while the host goes on), freed with its owner.
    struct PinnedBlock {
        char* data = nullptr;
        PinnedBlock() = default;
        PinnedBlock(const PinnedBlock&) = delete;
        PinnedBlock& operator=(const PinnedBlock&) = delete;
        ~PinnedBlock() {
            if (data) {
                cudaFreeHost(data);
            }
        }
        void allocate(std::size_t bytes) {
            check(cudaMallocHost(reinterpret_cast<void**>(&data), std::max<std::size_t>(bytes, 1)), "cudaMallocHost");
        }
    };
    // `n` events of the device (timed or not), destroyed with their owner.
    struct Events {
        std::vector<cudaEvent_t> events;
        explicit Events(int n, bool timed = false) : events(static_cast<std::size_t>(n), nullptr) {
            for (cudaEvent_t& e : events) {
                check(cudaEventCreateWithFlags(&e, timed ? cudaEventDefault : cudaEventDisableTiming),
                      "cudaEventCreate");
            }
        }
        Events(const Events&) = delete;
        Events& operator=(const Events&) = delete;
        ~Events() {
            for (cudaEvent_t e : events) {
                if (e) {
                    cudaEventDestroy(e);
                }
            }
        }
        cudaEvent_t operator[](std::size_t k) const { return events[k]; }
    };
    // Places arrays one after another in a block (each at a multiple of 256 bytes).
    struct Layout {
        std::size_t size = 0;
        template <class T> std::size_t place(std::size_t count) {
            const std::size_t at = size;
            size += (count * sizeof(T) + 255) / 256 * 256;
            return at;
        }
    };

}  // namespace bolt::device_walk
