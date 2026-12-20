#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace bolt::read2 {
    // Synchronized diagnostics only. Exclude this mode from production timings.
    inline bool hardware() {
        static const bool active = [] {
            const char* s = std::getenv("BOLT_READ2_HW");
            return s && !std::strcmp(s, "1");
        }();
        return active;
    }
    inline void transfer_bytes(bool upload, size_t bytes, bool async = false) {
        if (hardware())
            std::printf("READ2_COPY dir=%s bytes=%zu async=%d\n", upload ? "h2d" : "d2h", bytes, async);
    }
#ifdef __CUDACC__
    template<class K, class Launch>
    void measure(const char* name, K kernel, int blocks, int threads, cudaStream_t stream, Launch launch) {
        if (!hardware()) {
            launch();
            return;
        }
        cudaFuncAttributes attr{};
        int device, sms, active;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        check(cudaFuncGetAttributes(&attr, kernel));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0));
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start, stream));
        const auto t = std::chrono::steady_clock::now();
        launch();
        const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        std::printf("READ2_KERNEL name=%s ms=%.6f launch_us=%.3f blocks=%d threads=%d sm=%d regs=%d "
                    "shared=%zu local=%zu max_warps_sm=%d\n", name, ms, us, blocks, threads, sms,
                    attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, active * threads / 32);
    }
#endif
}
