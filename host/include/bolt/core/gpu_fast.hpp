#pragma once

#include <cstdlib>
#include <cstring>

namespace bolt {
    // Only the top-level frame switches opt in. Keep getenv semantics even
    // for empty strings. Never publish defaults by modifying the environment.
    inline const char* gpu_setting(const char* name, const char* enabled = "1") {
        if (const char* value = std::getenv(name))
            return value;
        const char* preset = std::getenv("BOLT_GPU_FAST");
        return preset && std::strcmp(preset, "1") == 0 ? enabled : nullptr;
    }

    inline bool gpu_default_on(const char* name) {
        const char* value = gpu_setting(name);
        return value && std::strcmp(value, "1") == 0;
    }
}  // namespace bolt
