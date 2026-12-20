#pragma once
#include <functional>
#include <memory>
#include <vector>

struct CUevent_st;

namespace bolt {
    // Only a caller that consumes the device handles may opt out of host
    // payloads. Legacy callers remain safe even with the environment set.
    inline thread_local bool accept_device_relation = false;
    // Called once the kept relation's tables are on the device, before its first pass.
    inline thread_local std::function<void()> after_kept_setup;
    namespace resident {
        struct WavePool;
        // An optional owner scoped to the caller's immutable scene binding.
        inline thread_local std::shared_ptr<WavePool>* bound_wave_pool = nullptr;
    }  // namespace resident
    // Hold the owner through the last consuming stream operation. An early
    // target reader waits on target_ready. The complete publication joins both views.
    struct DeviceRelation {
        struct Csr {
            const int* start = nullptr;  // unknowns + 1, zero-based
            const int* index = nullptr;  // nnz
            const float* rgb = nullptr;  // interleaved RGB, 3 * nnz
        };
        int device = -1, unknowns = 0, nnz = 0;
        Csr by_source, by_target;
        const float* exit_scale = nullptr;
        int exit_scale_count = 0;
        CUevent_st* target_ready = nullptr;
        CUevent_st* delta_commit_clock = nullptr;  // scope-owned optional clock
        int target_capacity = -1;
        bool target_provisional = false;
        void (*download)(Csr, int, int*, float*) = nullptr;
    };
    using TargetReady = std::function<void(std::shared_ptr<const DeviceRelation>, const std::vector<char>&)>;
    inline thread_local TargetReady on_target_ready;
}  // namespace bolt
