#pragma once

#include "bolt/core/gpu_fast.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace bolt {

    // Time the caller's wall interval, including rejected trials and destruction
    // of temporaries. The solve interval includes entry/exit and any CHECK work.
    struct SolveStageTimes {
        using Clock = std::chrono::steady_clock;
        static bool enabled(const char* key) {
            const char* value = std::getenv(key);
            return value && std::strcmp(value, "1") == 0;
        }
        bool active = enabled("BOLT_STAGE_TIMES") || gpu_default_on("BOLT_GPU_SOLVE");
        Clock::time_point start = now();
        double solve = 0, bind = 0, sources = 0, geometry = 0, slopes = 0, boundary = 0, deposit = 0, products = 0,
               ledger = 0, validate = 0, check = 0;
        int calls = 0;

        Clock::time_point now() const { return active ? Clock::now() : Clock::time_point{}; }
        void charge(double& ms, Clock::time_point& previous) const {
            const auto end = now();
            ms += std::chrono::duration<double, std::milli>(end - previous).count();
            previous = end;
        }
        void print(const char* name) const {
            if (!active)
                return;
            const double total = std::chrono::duration<double, std::milli>(now() - start).count();
            const double other = total - solve - bind - sources - geometry - slopes - boundary - deposit - products -
                                 ledger - validate - check;
            std::printf(
                "STAGE_TIMES stage=%s calls=%d total_ms=%.3f solve_ms=%.3f outside_ms=%.3f "
                "bind_ms=%.3f sources_ms=%.3f geometry_ms=%.3f slopes_ms=%.3f boundary_ms=%.3f "
                "deposit_ms=%.3f products_ms=%.3f ledger_ms=%.3f validate_ms=%.3f check_ms=%.3f other_ms=%.3f\n",
                name, calls, total, solve, total - solve, bind, sources, geometry, slopes, boundary, deposit, products,
                ledger, validate, check, other);
        }
    };

}  // namespace bolt
