#pragma once
#include "bolt/core/gpu_fast.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace bolt::read2 {
    inline bool flag(const char* name) {
        const char* value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    }
    // The reference is entered between parallel regions, after the candidate has finished.
    inline bool reference = false;
    inline long map_errors = 0, lamp_errors = 0, device_views = 0, device_observations = 0;
    inline long host_views = 0;
    inline double camera_ms = 0, sampling_ms = 0, correction_ms = 0;
    inline bool combined() {
        const char* value = std::getenv("BOLT_GPU_READ2");
        return value && std::strcmp(value, "1_CHECK=1") == 0;
    }
    inline bool enabled() {
        static const bool selected = gpu_default_on("BOLT_GPU_READ2") || combined();
        return selected && !reference;
    }
    inline bool checking() {
        return enabled() && (flag("BOLT_GPU_READ2_CHECK") || combined());
    }
    struct Timer {
        using Clock = std::chrono::steady_clock;
        bool active = enabled();
        Clock::time_point start = active ? Clock::now() : Clock::time_point{};
        void lap(double& total) {
            if (active) {
                auto end = Clock::now();
                total += std::chrono::duration<double, std::milli>(end - start).count();
                start = end;
            }
        }
    };
}  // namespace bolt::read2
