// The items of a launch made for an upper bound: a thread takes item after item (a stride of the grid), so a launch needs no more threads than the card holds
// and a thread without an item does nothing. The function runs for each item the thread takes; a `return` in it ends that item only.
#pragma once

namespace bcu {

    template <class F>
    __device__ __forceinline__ void for_each_item(int count, F&& item) {
        const int stride = static_cast<int>(gridDim.x * blockDim.x);
        for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += stride) {
            item(i);
        }
    }

    // The same for a warp an item: all lanes of a warp take the same items.
    template <class F>
    __device__ __forceinline__ void for_each_warp(int count, F&& item) {
        const int stride = static_cast<int>(gridDim.x * blockDim.x / 32);
        for (int i = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / 32); i < count; i += stride) {
            item(i);
        }
    }

    // The sum of an int over the 32 lanes of a warp.
    __device__ __forceinline__ int warp_count(int v) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        }
        return v;
    }

}  // namespace bcu
