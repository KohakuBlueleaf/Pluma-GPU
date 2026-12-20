#pragma once
#include "bolt/core/gpu_fast.hpp"
#include <cstdlib>
#include <cstring>

namespace bolt::load {
    inline bool one(const char* key) {
        const char* v = std::getenv(key);
        return v && std::strcmp(v, "1") == 0;
    }
    inline bool checking() {
        const char* v = gpu_setting("BOLT_FAST_LOAD");
        return v &&
               (std::strcmp(v, "1_CHECK=1") == 0 || (gpu_default_on("BOLT_FAST_LOAD") && one("BOLT_FAST_LOAD_CHECK")));
    }
    inline bool enabled() {
        return gpu_default_on("BOLT_FAST_LOAD") || checking();
    }
}  // namespace bolt::load
