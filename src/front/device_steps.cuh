// What the interface's kernels share (private to frontend/triangles/optix): a kernel's grid, the list an item of
// several lists one after another is of.
#pragma once
#include <cuda_runtime.h>

namespace bolt::device_steps {

    namespace {

        constexpr int BLOCK = 256;

        __host__ __forceinline__ int blocks(int items) {
            return (items + BLOCK - 1) / BLOCK;
        }
        __device__ __forceinline__ int item() {
            return blockIdx.x * BLOCK + threadIdx.x;
        }
        // The last of the n lists that starts at or before `at` (first[0] = 0 <= at < first[n]): never an empty one.
        __device__ __forceinline__ int list_of(const int* first, int n, int at) {
            int lo = 0, hi = n;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                (first[mid] <= at ? lo : hi) = mid;
            }
            return lo;
        }

    }  // namespace

}  // namespace bolt::device_steps
