#pragma once
#include "bolt/core/gpu_fast.hpp"
#include <cstdlib>
#include <cstring>

namespace bolt::assembly2 {
    inline bool flag(const char* name) {
        auto x = std::getenv(name);
        return x && std::strcmp(x, "1") == 0;
    }
    inline bool host() {
        auto x = std::getenv("BOLT_GPU_ASSEMBLY2");
        return x && std::strcmp(x, "host") == 0;
    }
    inline bool combined() {
        auto x = std::getenv("BOLT_GPU_ASSEMBLY2");
        return x && std::strcmp(x, "1_CHECK=1") == 0;
    }
    inline bool enabled() {
        return gpu_default_on("BOLT_GPU_ASSEMBLY2") || host() || combined();
    }
    inline bool check() {
        return enabled() && (flag("BOLT_GPU_ASSEMBLY2_CHECK") || combined());
    }
}  // namespace bolt::assembly2
