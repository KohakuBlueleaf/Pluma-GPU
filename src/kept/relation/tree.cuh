#pragma once
#include "continuation.cuh"
#include <cub/block/block_scan.cuh>

namespace bolt::resident {
    // One block per already ordered column. Every sorted key run has the
    // original source ordinal as tie-breaker. At offset d, prefix j combines
    // [j-2d+1, j-d] then [j-d+1, j], clipped to the run. Never use floating
    // point atomics or a library-selected floating point reduction tree.
    template <int Threads, int Items, int Minimum>
    __global__ void combine_runs(Result* results, Entry* pool) {
        auto& r = results[blockIdx.x];
        const int count = r.count;
        if (r.reason || count <= Minimum || count > Threads * Items)
            return;
        Entry* rows = pool + r.first;
        using Scan = cub::BlockScan<int, Threads>;
        __shared__ typename Scan::TempStorage scratch;
        __shared__ unsigned tags[Threads * Items];
        const int base = Items * threadIdx.x;
        Entry current[Items];
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            int j = base + i;
            if (j < count) {
                current[i] = rows[j];
                tags[j] = current[i].tag;
            }
        }
        __syncthreads();
        for (int d = 1; d < count; d *= 2) {
            bool changed = false;
#pragma unroll
            for (int i = 0; i < Items; ++i) {
                int j = base + i;
                if (j < count && j >= d && current[i].group() != Straight && tags[j - d] == tags[j]) {
                    current[i].weight = rows[j - d].weight + current[i].weight;
                    changed = true;
                }
            }
            if (!__syncthreads_or(changed))
                break;
#pragma unroll
            for (int i = 0; i < Items; ++i)
                if (base + i < count)
                    rows[base + i] = current[i];
            __syncthreads();
        }
        // Only the last prefix in a run is the total. Straight entries
        // retain their original individual order for the later gather.
        int keep[Items], offset[Items], total;
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int j = base + i;
            keep[i] = j < count && (j + 1 == count || current[i].group() == Straight || tags[j + 1] != tags[j]);
        }
        Scan(scratch).ExclusiveSum(keep, offset, total);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (keep[i])
                rows[offset[i]] = current[i];
        if (threadIdx.x == 0)
            r.count = total;
    }
}  // namespace bolt::resident
