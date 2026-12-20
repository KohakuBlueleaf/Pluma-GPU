// Optional link-time probe for kept_replay only. See kept_hardware.sh.
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
    using Clock = std::chrono::steady_clock;
    struct Launch {
        cudaEvent_t start, stop;
        unsigned blocks, threads, shared;
        double us;
        const void* kernel;
    };
    constexpr int capacity = 64;
    Launch calls[capacity];
    std::atomic<int> used{0};
    std::atomic<long long> upload{0}, download{0}, async_bytes{0};
    std::atomic<bool> enabled{false};
    Clock::time_point begin;
    long long epoch_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }
    void record(size_t bytes, cudaMemcpyKind kind) {
        if (kind == cudaMemcpyHostToDevice)
            upload += bytes;
        if (kind == cudaMemcpyDeviceToHost)
            download += bytes;
    }
    void check(cudaError_t e) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "kept_activity: %s\n", cudaGetErrorString(e));
            std::abort();
        }
    }
}  // namespace
extern "C" void kept_begin() {
    used = 0;
    upload = download = async_bytes = 0;
    for (auto& l : calls) {
        check(cudaEventCreate(&l.start));
        check(cudaEventCreate(&l.stop));
    }
    std::printf("KEPT_START epoch_ms=%lld\n", epoch_ms());
    begin = Clock::now();
    enabled = true;
}
extern "C" void kept_end() {
    enabled = false;
    const auto wall = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    const auto end = epoch_ms();
    double gpu = 0, submit = 0;
    if (!used || used > capacity)
        std::abort();
    for (int i = 0; i < used; ++i) {
        auto& l = calls[i];
        float ms = 0;
        check(cudaEventSynchronize(l.stop));
        check(cudaEventElapsedTime(&ms, l.start, l.stop));
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, l.kernel));
        gpu += ms;
        submit += l.us;
        std::printf("KEPT_LAUNCH id=%d blocks=%u threads=%u smem=%zu regs=%d ms=%.4f submit_us=%.2f\n", i, l.blocks,
                    l.threads, attr.sharedSizeBytes + l.shared, attr.numRegs, ms, l.us);
    }
    std::printf("KEPT_TIMES end_ms=%lld wall_ms=%.3f kernel_ms=%.3f busy_pct=%.2f launches=%d submit_us=%.2f "
                "h2d=%lld d2h=%lld async=%lld\n",
                end, wall, gpu, 100 * gpu / wall, used.load(), submit, upload.load(), download.load(),
                async_bytes.load());
    for (auto& l : calls) {
        check(cudaEventDestroy(l.start));
        check(cudaEventDestroy(l.stop));
    }
}

extern "C" cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
// CUDA 13 stubs invoke __cudaLaunchKernel with a cudaKernel_t handle.
// cudaFuncGetAttributes accepts either the handle or the host symbol.
#if CUDART_VERSION >= 13000
#define __real_cudaLaunchKernel __real___cudaLaunchKernel
#define __wrap_cudaLaunchKernel __wrap___cudaLaunchKernel
#endif
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    if (enabled)
        record(n, kind);
    return __real_cudaMemcpy(dst, src, n, kind);
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind,
                                              cudaStream_t s) {
    if (enabled) {
        record(n, kind);
        async_bytes += n;
    }
    return __real_cudaMemcpyAsync(dst, src, n, kind, s);
}
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* k, dim3 grid, dim3 block, void** args, size_t shared,
                                               cudaStream_t s) {
    if (!enabled)
        return __real_cudaLaunchKernel(k, grid, block, args, shared, s);
    const int slot = used++;
    if (slot >= capacity)
        std::abort();
    auto& l = calls[slot];
    l.blocks = grid.x * grid.y * grid.z;
    l.threads = block.x * block.y * block.z;
    l.shared = shared;
    l.kernel = k;
    check(cudaEventRecord(l.start, s));
    const auto start = Clock::now();
    const auto rc = __real_cudaLaunchKernel(k, grid, block, args, shared, s);
    l.us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    check(cudaEventRecord(l.stop, s));
    return rc;
}
