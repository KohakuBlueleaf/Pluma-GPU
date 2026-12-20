#pragma once
#include "bolt/core/gpu_fast.hpp"
#include <charconv>

namespace bolt::lamp_detail {
    inline std::size_t split_threshold() {
        if (const char* s = std::getenv("BOLT_KEPT4_MIN_ORIGINS")) {
            const char* end = s + std::strlen(s);
            std::size_t n{};
            auto result = std::from_chars(s, end, n);
            if (result.ec == std::errc{} && result.ptr == end)
                return n;
        }
        // Midpoint between measured coverage and large-frame origin counts.
        return (50871 + 369345) / 2;
    }

    inline bool split_walk_for(std::size_t origins) {
        if (const char* s = std::getenv("BOLT_GPU_KEPT4"))
            return *s == '1';
        return !std::getenv("BOLT_GPU_KEPT3") && gpu_default_on("BOLT_GPU_KEPT3") && origins >= split_threshold();
    }
}  // namespace bolt::lamp_detail
