#pragma once

#include "bolt/core/gpu_fast.hpp"
#include <cstdlib>
#include <cstring>

namespace bolt {
    // GPU solve stays opt-in. Only named solve optimizations use the preset.
    // An explicit value, including an empty string, always takes priority.
    inline const char* solve_setting(const char* name) {
        if (const char* value = std::getenv(name))
            return value;
        const char* preset = gpu_setting("BOLT_GPU_SOLVE_FAST");
        const char* gpu = gpu_setting("BOLT_GPU_SOLVE");
        return preset && std::strcmp(preset, "1") == 0 && gpu && std::strcmp(gpu, "1") == 0 ? "1" : nullptr;
    }

    inline bool solve_fast(const char* name) {
        const char* value = solve_setting(name);
        return value && std::strcmp(value, "1") == 0;
    }
}  // namespace bolt
