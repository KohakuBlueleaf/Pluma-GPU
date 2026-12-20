#pragma once

#include "bolt/core/gpu_fast.hpp"
#include <cstdlib>
#include <cstring>

namespace bolt {
    // Only the host options documented in cpp/README.md opt into this default.
    // Preserve each option's own parsing, including an explicit empty string.
    inline const char* fast_setting(const char* name) {
        if (const char* value = std::getenv(name)) {
            return value;
        }
        const char* fast = gpu_setting("BOLT_FAST");
        return fast && std::strcmp(fast, "1") == 0 ? "1" : nullptr;
    }
}  // namespace bolt
