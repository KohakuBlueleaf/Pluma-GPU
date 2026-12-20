#pragma once
// Linux diagnostic build of kept_replay only. Wrap calls made by the
// statically linked launch stubs, and defer event reads until after the run.
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <vector>

namespace kept_counters {
    using Clock = std::chrono::steady_clock;
    struct Launch {
        const void* kernel;
        unsigned blocks, threads;
        size_t shared;
        cudaEvent_t first, last;
        double submit_us;
    };
    inline std::mutex lock;
    inline std::vector<Launch> launches;
    inline std::atomic<size_t> up{}, down{}, async_up{}, async_down{};
    inline bool active = false;
    inline void bytes(size_t n, cudaMemcpyKind kind, bool async) {
        if (!active)
            return;
        if (kind == cudaMemcpyHostToDevice)
            (async ? async_up : up) += n;
        if (kind == cudaMemcpyDeviceToHost)
            (async ? async_down : down) += n;
    }
    inline void check(cudaError_t rc) {
        if (rc != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(rc));
    }
    struct Transfer {
        cudaMemcpyKind kind;
        cudaEvent_t begin, end;
    };
    inline std::vector<Transfer> transfers;
    template <class Submit> cudaError_t timed_copy(size_t n, cudaMemcpyKind kind, cudaStream_t stream, Submit submit) {
        // A synchronous read of the tiny frontier counter includes all
        // preceding GPU work in its CPU call time. Only bracket payloads.
        if (!active || n < 1024)
            return submit();
        Transfer t{kind, nullptr, nullptr};
        check(cudaEventCreate(&t.begin));
        check(cudaEventCreate(&t.end));
        check(cudaEventRecord(t.begin, stream));
        auto rc = submit();
        check(cudaEventRecord(t.end, stream));
        std::lock_guard guard(lock);
        transfers.push_back(t);
        return rc;
    }
    inline void start() {
        up = down = async_up = async_down = 0;
        active = true;
    }
    inline void report(double elapsed) {
        active = false;
        int device;
        cudaDeviceProp prop;
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        struct Group {
            int count = 0;
            unsigned min_grid = ~0u, max_grid = 0, threads = 0;
            size_t shared = 0;
            double ms = 0, submit = 0;
        };
        std::map<const void*, Group> table;
        double total = 0, submit = 0;
        for (auto& l : launches) {
            float ms;
            check(cudaEventElapsedTime(&ms, l.first, l.last));
            check(cudaEventDestroy(l.first));
            check(cudaEventDestroy(l.last));
            auto& g = table[l.kernel];
            ++g.count;
            g.min_grid = std::min(g.min_grid, l.blocks);
            g.max_grid = std::max(g.max_grid, l.blocks);
            g.threads = l.threads;
            g.shared = l.shared;
            g.ms += ms;
            g.submit += l.submit_us;
            total += ms;
            submit += l.submit_us;
        }
        for (auto [kernel, g] : table) {
            cudaFuncAttributes a;
            check(cudaFuncGetAttributes(&a, kernel));
            const char* name = "unknown";
#if CUDART_VERSION >= 12030
            check(cudaFuncGetName(&name, kernel));
#endif
            int blocks;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, g.threads, g.shared));
            std::printf("KEPT4_KERNEL ms=%.3f launches=%d grid=%u..%u threads=%u regs=%d shared=%zu local=%zu "
                        "max_warps=%u submit_us=%.1f name=%.120s\n",
                        g.ms, g.count, g.min_grid, g.max_grid, g.threads, a.numRegs, a.sharedSizeBytes + g.shared,
                        a.localSizeBytes, blocks * g.threads / prop.warpSize, g.submit, name);
        }
        std::printf("KEPT4_GPU sm=%d max_warps=%d launches=%zu ms=%.3f busy_pct=%.2f submit_us=%.1f H2D=%zu D2H=%zu "
                    "async_H2D=%zu async_D2H=%zu\n",
                    prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor / prop.warpSize, launches.size(), total,
                    100 * total / elapsed, submit, up.load(), down.load(), async_up.load(), async_down.load());
        double h2d = 0, d2h = 0;
        for (const auto& t : transfers) {
            float ms;
            check(cudaEventSynchronize(t.end));
            check(cudaEventElapsedTime(&ms, t.begin, t.end));
            check(cudaEventDestroy(t.begin));
            check(cudaEventDestroy(t.end));
            if (t.kind == cudaMemcpyHostToDevice)
                h2d += ms;
            if (t.kind == cudaMemcpyDeviceToHost)
                d2h += ms;
        }
        std::printf("KEPT4_COPY payloads=%zu H2D_ms=%.3f D2H_ms=%.3f\n", transfers.size(), h2d, d2h);
        transfers.clear();
        launches.clear();
    }
}  // namespace kept_counters
extern "C" {
// Some standalone CUDA distributions omit cuda_profiler_api.h.
cudaError_t CUDARTAPI cudaProfilerStart();
cudaError_t CUDARTAPI cudaProfilerStop();
#if CUDART_VERSION >= 13000
using KernelSymbol = cudaKernel_t;
#define KEPT_REAL_LAUNCH __real___cudaLaunchKernel
#define KEPT_WRAP_LAUNCH __wrap___cudaLaunchKernel
#else
using KernelSymbol = const void*;
#define KEPT_REAL_LAUNCH __real_cudaLaunchKernel
#define KEPT_WRAP_LAUNCH __wrap_cudaLaunchKernel
#endif
cudaError_t KEPT_REAL_LAUNCH(KernelSymbol, dim3, dim3, void**, size_t, cudaStream_t);
cudaError_t KEPT_WRAP_LAUNCH(KernelSymbol f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    using namespace kept_counters;
    // One launch of each symbol in a dedicated Nsight run. The replay
    // serializes its stage submissions, including the two async passes.
    static const bool sample = [] {
        const char* x = std::getenv("BOLT_KEPT4_NCU");
        return x && *x == '1';
    }();
    if (sample) {
        static std::map<const void*, bool> seen;
        if (seen.emplace(f, true).second) {
            check(cudaProfilerStart());
            auto status = KEPT_REAL_LAUNCH(f, grid, block, args, shared, stream);
            check(cudaProfilerStop());
            return status;
        }
    }
    if (!active)
        return KEPT_REAL_LAUNCH(f, grid, block, args, shared, stream);
    Launch l{f, grid.x * grid.y * grid.z, block.x * block.y * block.z, shared, nullptr, nullptr, 0};
    check(cudaEventCreate(&l.first));
    check(cudaEventCreate(&l.last));
    check(cudaEventRecord(l.first, stream));
    auto begin = Clock::now();
    auto result = KEPT_REAL_LAUNCH(f, grid, block, args, shared, stream);
    l.submit_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    check(cudaEventRecord(l.last, stream));
    std::lock_guard guard(kept_counters::lock);
    launches.push_back(l);
    return result;
}
cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    kept_counters::bytes(n, kind, false);
    return kept_counters::timed_copy(n, kind, nullptr, [&] { return __real_cudaMemcpy(dst, src, n, kind); });
}
cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    kept_counters::bytes(n, kind, true);
    return kept_counters::timed_copy(n, kind, stream,
                                     [&] { return __real_cudaMemcpyAsync(dst, src, n, kind, stream); });
}
}
