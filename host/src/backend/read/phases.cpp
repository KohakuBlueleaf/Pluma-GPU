#include "bolt/backend/read/phases.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace bolt::read_phases {

    namespace {

        using Clock = std::chrono::steady_clock;

        const char* const NAMES[COUNT] = {"camera_map", "meeting", "record", "walk", "answer",
                                          "lookup",     "gather",  "direct", "bin",  "connect"};

        bool env_on(const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && std::strcmp(v, "0") != 0 && v[0] != '\0';
        }

        struct Sums {
            std::array<std::atomic<long long>, COUNT> ns{};
            std::array<std::atomic<long long>, COUNT> entries{};
        };

        Sums& sums() {
            static Sums s;
            return s;
        }

        // A thread's stack of phases; the time since `since` belongs to the phase on top.
        struct Thread {
            std::vector<int> stack;
            Clock::time_point since;
        };

        thread_local Thread self;

        void charge(Clock::time_point now) {
            if (!self.stack.empty()) {
                const long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - self.since).count();
                sums().ns[static_cast<std::size_t>(self.stack.back())].fetch_add(ns, std::memory_order_relaxed);
            }
            self.since = now;
        }

    }  // namespace

    bool enabled() {
        static const bool on = env_on("BOLT_READ_PHASES") || env_on("BOLT_GPU_READ");
        return on;
    }

    void enter(Phase phase) {
        charge(Clock::now());
        self.stack.push_back(phase);
        sums().entries[static_cast<std::size_t>(phase)].fetch_add(1, std::memory_order_relaxed);
    }

    void leave() {
        charge(Clock::now());
        if (!self.stack.empty()) {
            self.stack.pop_back();
        }
    }

    void reset() {
        for (int k = 0; k < COUNT; ++k) {
            sums().ns[static_cast<std::size_t>(k)] = 0;
            sums().entries[static_cast<std::size_t>(k)] = 0;
        }
    }

    void print(std::FILE* out, double wall_seconds) {
        if (!enabled()) {
            return;
        }
        long long total = 0;
        for (int k = 0; k < COUNT; ++k) {
            total += sums().ns[static_cast<std::size_t>(k)].load();
        }
        std::fprintf(out, "READ_PHASES wall %.2f s thread_sum %.2f s", wall_seconds, static_cast<double>(total) * 1e-9);
        for (int k = 0; k < COUNT; ++k) {
            const long long ns = sums().ns[static_cast<std::size_t>(k)].load();
            std::fprintf(out, " %s %.2f s (%.1f%%, %lld)", NAMES[k], static_cast<double>(ns) * 1e-9,
                         total > 0 ? 100.0 * static_cast<double>(ns) / static_cast<double>(total) : 0.0,
                         sums().entries[static_cast<std::size_t>(k)].load());
        }
        std::fprintf(out, "\n");
    }

}  // namespace bolt::read_phases
