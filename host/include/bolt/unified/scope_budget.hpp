#pragma once
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace bolt {
    // The device memory the kept relation may hold, in bytes: BOLT_SCOPE_BUDGET_MB (default 3072) is the pool of the
    // kept relation (its beams, triples, rows, results and walk lanes) and BOLT_SCOPE_ARENA_PCT (default 100) the share
    // of it the pool may retain. The operators and the field the solver holds (sized by their own counts) come beside
    // it and are reported apart. No buffer is sized from the card's free memory.
    inline size_t scope_env_number(const char* name, size_t fallback) {
        const char* v = std::getenv(name);
        if (!v || !*v)
            return fallback;
        char* end = nullptr;
        const unsigned long long x = std::strtoull(v, &end, 10);
        return end && !*end && x ? size_t(x) : fallback;
    }
    inline size_t scope_budget_bytes() { return scope_env_number("BOLT_SCOPE_BUDGET_MB", 3072) << 20; }
    inline size_t arena_budget_bytes() { return scope_budget_bytes() / 100 * scope_env_number("BOLT_SCOPE_ARENA_PCT", 100); }
    // The walk lanes (about 115 KB each) the roots and the fold use, held outside the pool: BOLT_SCOPE_LANE_PCT (default 8).
    inline size_t lane_budget_bytes() { return scope_budget_bytes() / 100 * scope_env_number("BOLT_SCOPE_LANE_PCT", 8); }
    // BOLT_SCOPE_POOL_LOG=1: every pooled allocation of 32 MB or more, where it was made (a diagnostic of the budget).
    inline void note_pool_alloc(const char* where, size_t bytes) {
        static const bool on = std::getenv("BOLT_SCOPE_POOL_LOG") != nullptr;
        if (on && bytes >= (32u << 20))
            std::printf("POOL_ALLOC %s mb=%zu\n", where, bytes >> 20);
    }
    // BOLT_PREPARE_PARTS=1: the time since the last mark, by part, of the scene's tables (resident::prepare) and the bytes it planned for the card.
    inline std::chrono::steady_clock::time_point& prepare_mark_time() {
        static std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
        return t;
    }
    inline void prepare_part(const char* name, size_t bytes = 0) {
        static const bool on = std::getenv("BOLT_PREPARE_PARTS") != nullptr;
        if (!on)
            return;
        const auto now = std::chrono::steady_clock::now();
        std::printf("KEPT_PREPARE_PART %-28s ms=%8.1f mb=%.1f\n", name,
                    std::chrono::duration<double, std::milli>(now - prepare_mark_time()).count(), double(bytes) / 1048576.0);
        std::fflush(stdout);
        prepare_mark_time() = std::chrono::steady_clock::now();
    }
}  // namespace bolt
