// Opt-in serialized measurements. Occupancy is a launch resource ceiling,
// distinct from the fraction of active records in a frontier.
struct KernelTimes {
    bool on = flag("BOLT_GPU_ASSEMBLY2_PROFILE");
    cudaEvent_t a{}, b{};
    std::chrono::steady_clock::time_point submitted;
    double submitMs = 0;
    int launches = 0;
    KernelTimes() {
        if (on) {
            require(cudaEventCreate(&a));
            require(cudaEventCreate(&b));
        }
    }
    ~KernelTimes() {
        if (launches)
            std::fprintf(stderr, "ASSEMBLY2_ENQUEUE calls=%d host_ms=%.4f\n", launches, submitMs);
        if (a)
            cudaEventDestroy(a);
        if (b)
            cudaEventDestroy(b);
    }
    void start(cudaStream_t stream = nullptr) {
        if (on) {
            require(cudaEventRecord(a, stream));
            submitted = std::chrono::steady_clock::now();
        }
    }
    double stop(cudaStream_t stream = nullptr) {
        if (!on)
            return 0;
        submitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submitted).count();
        ++launches;
        require(cudaEventRecord(b, stream));
        require(cudaEventSynchronize(b));
        float ms = 0;
        require(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
    template <class Kernel> void describe(const char* name, Kernel k, int threads, long long items = 0, double ms = 0) {
        if (!on)
            return;
        int n, device, limit;
        cudaFuncAttributes info;
        require(cudaGetDevice(&device));
        require(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxThreadsPerMultiProcessor, device));
        require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, threads, 0));
        require(cudaFuncGetAttributes(&info, k));
        std::fprintf(stderr,
                     "ASSEMBLY2_KERNEL name=%s items=%lld ms=%.4f threads=%d blocks_sm=%d occupancy_pct=%.1f "
                     "registers=%d local_bytes=%zu shared_bytes=%zu\n",
                     name, items, ms, threads, n, 100. * n * threads / limit, info.numRegs, info.localSizeBytes, info.sharedSizeBytes);
    }
};
