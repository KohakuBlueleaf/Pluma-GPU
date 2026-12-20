// Compile only for isolated stage measurements. One record per warp,
// including early returns. No architecture-specific operation is needed
// for the regular assembly path.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <map>
#include <vector>
namespace bolt::assembly2::telemetry {
    using Tick = unsigned long long;
    struct Span {
        Tick start, stop;
        int launch, sm;
    };
    struct Counters {
        Span* spans;
        unsigned capacity, used;
        Tick lanes, samples;
    };
    static __device__ Counters counters[3];

    __device__ inline Tick now() {
#if __CUDA_ARCH__ >= 300
        Tick t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return t;
#else
        return clock64();
#endif
    }
    struct Trace {
        Span* span;
        __device__ Trace(int kernel, int launch) {
            unsigned id = 0;
            auto& c = counters[kernel];
            if (!(threadIdx.x & 31))
                id = atomicAdd(&c.used, 1u);
            id = __shfl_sync(0xffffffff, id, 0);
            span = id < c.capacity ? c.spans + id : nullptr;
            if (span && !(threadIdx.x & 31)) {
                unsigned sm = 0;
#if __CUDA_ARCH__ >= 300
                asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
#endif
                *span = {now(), 0, launch, int(sm)};
            }
            __syncwarp();
        }
        __device__ ~Trace() {
            auto mask = __activemask();
            if (span && (threadIdx.x & 31) == __ffs(mask) - 1)
                atomicMax(&span->stop, now());
        }
    };
    // Dynamic masks at the work sites, sampled on one block in 64.
    __device__ inline void sample(int kind) {
        if (blockIdx.x % 64) return;
        unsigned mask = __activemask();
        if ((threadIdx.x & 31) == __ffs(mask) - 1) {
            atomicAdd(&counters[kind].lanes, Tick(__popc(mask)));
            atomicAdd(&counters[kind].samples, 1ull);
        }
    }
}
