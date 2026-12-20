#pragma once

#include "bolt/core/gpu_fast.hpp"
#include "bolt/core/solve_fast.hpp"
#include <cstdlib>
#include <cstring>

namespace bolt::stage_options {
    inline bool enabled(const char* name) {
        const char* value = std::strcmp(name, "BOLT_GPU_DEPOSIT") == 0 ? solve_setting(name) : std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    }

    inline bool fast() {
        return enabled("BOLT_STAGE_CHECK") ||
               (solve_setting("BOLT_STAGE_FAST") ? solve_fast("BOLT_STAGE_FAST") : gpu_default_on("BOLT_GPU_SOLVE"));
    }
}  // namespace bolt::stage_options
