#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
namespace bolt::read2 {
    inline void check(cudaError_t e) {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("READ2 CUDA: ") + cudaGetErrorString(e));
    }
}
#include "hardware.cuh"
namespace bolt::read2 {
    template <class T> struct Buffer {
        T* p = nullptr;
        size_t capacity = 0;
        Buffer() = default;
        Buffer(const Buffer&) = delete;
        ~Buffer() { cudaFree(p); }
        void reserve(size_t n) {
            if (capacity >= n)
                return;
            check(cudaFree(p));
            p = nullptr;
            check(cudaMalloc(&p, n * sizeof(T)));
            capacity = n;
        }
        void upload(const T* src, size_t n) {
            reserve(n);
            transfer_bytes(true, n * sizeof(T));
            check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        }
        void download(T* dst, size_t n) { transfer_bytes(false, n * sizeof(T)); check(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
    };
}  // namespace bolt::read2
