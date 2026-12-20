#pragma once
#include <cub/block/block_radix_sort.cuh>
#include "continuation.cuh"

namespace bolt::resident {
    // The walk has already reduced row keys in caller order. Sort the compact
    // indices in parallel, with a source-local ordinal for straight corrections.
    // Those corrections must reach the host gather in original emission order.
    template <int Threads, int Items, int Minimum> __global__ void order_segments(const Result* results, Entry* pool) {
        const auto& r = results[blockIdx.x];
        if (r.reason || r.count <= Minimum || r.count > Threads * Items)
            return;
        using Sort = cub::BlockRadixSort<std::uint64_t, Threads, Items>;
        __shared__ typename Sort::TempStorage temp;
        Entry* rows = pool + r.first;
        std::uint64_t keys[Items];
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int j = threadIdx.x + Threads * i;
            std::uint64_t key = ~std::uint64_t(0);
            if (j < r.count) {
                const auto& e = rows[j];
                key = (std::uint64_t(e.group()) << 48) | (std::uint64_t(e.group() == Straight ? 0 : e.key()) << 16) | j;
            }
            keys[i] = key;
        }
        Sort(temp).SortBlockedToStriped(keys, 0, 50);
        Entry ordered[Items];
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (threadIdx.x + Threads * i < r.count)
                ordered[i] = rows[keys[i] & 65535];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (threadIdx.x + Threads * i < r.count)
                rows[threadIdx.x + Threads * i] = ordered[i];
    }
}  // namespace bolt::resident
