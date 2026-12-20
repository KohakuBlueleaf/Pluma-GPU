#pragma once
#include "src/kept/field_read/read2_buffer.cuh"

namespace bolt::read2 {
    struct MapStream {
        cudaStream_t stream{};
        int pools = 0;
        MapStream() {
            int device;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device));
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        ~MapStream() { cudaStreamDestroy(stream); }
        void sync() const { check(cudaStreamSynchronize(stream)); }
    };

    // All allocations, copies, kernels and CUB calls use the owning map's
    // stream. A device without memory pools still has a synchronous allocator.
    template <class T> struct MapBuffer {
        const MapStream& owner;
        T* p = nullptr;
        size_t capacity = 0;
        explicit MapBuffer(const MapStream& s) : owner(s) {}
        MapBuffer(const MapBuffer&) = delete;
        cudaError_t release() {
            if (!p)
                return cudaSuccess;
            return owner.pools ? cudaFreeAsync(p, owner.stream) : cudaFree(p);
        }
        ~MapBuffer() { release(); }
        void reserve(size_t n) {
            if (n <= capacity)
                return;
            check(release());
            p = nullptr;
            if (owner.pools)
                check(cudaMallocAsync(reinterpret_cast<void**>(&p), n * sizeof(T), owner.stream));
            else
                check(cudaMalloc(&p, n * sizeof(T)));
            capacity = n;
        }
        void upload(const T* src, size_t n) {
            reserve(n);
            transfer_bytes(true, n * sizeof(T), true);
            check(cudaMemcpyAsync(p, src, n * sizeof(T), cudaMemcpyHostToDevice, owner.stream));
        }
        void download(T* dst, size_t n) {
            transfer_bytes(false, n * sizeof(T), true);
            check(cudaMemcpyAsync(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost, owner.stream));
        }
    };
}  // namespace bolt::read2
