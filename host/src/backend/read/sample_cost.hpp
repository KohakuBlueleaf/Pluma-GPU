#pragma once
#include "read2.hpp"
#include <array>
#include <cstdio>

namespace bolt::read2 {
    // Diagnostic worker time. Projection is inside answer. Each fallback
    // reason includes the stack calls descended from that unresolved child.
    enum Part {
        ANSWER,
        DIRECT,
        OBSERVE,
        PROJECT,
        DRAW,
        CHILD,
        SKIP_CAMERA,
        SKIP_OTHER,
        PIECE,
        EMITTER,
        MASK,
        GLASS,
        BRANCH,
        UNKNOWN,
        OTHER,
        PARTS
    };
    struct Costs {
        std::array<long long, PARTS> ns{}, calls{};
        long long unused = 0, observed = 0;
        void add(const Costs& c) {
            for (int i = 0; i < PARTS; ++i)
                ns[i] += c.ns[i], calls[i] += c.calls[i];
            unused += c.unused;
            observed += c.observed;
        }
        void wave(const char* phase, double elapsed) const {
            if (!ns[OTHER])
                return;
            std::printf("READ2_HOST phase=%s wall_ms=%.3f worker_ms=%.3f", phase, elapsed, ns[OTHER] / 1e6);
            const char* names[] = {"answer",     "direct", "observe", "projection", "draw",  "child",  "camera",
                                   "other_skip", "piece",  "emitter", "mask",       "glass", "branch", "unknown"};
            for (int i = 0; i < OTHER; ++i)
                std::printf(" %s=%lld/%.3f", names[i], calls[i], elapsed * ns[i] / ns[OTHER]);
            std::puts("");
        }
        void report() const {
            if (ns[OTHER] <= 0)
                return;
            std::printf(
                "READ2_SAMPLES answer_pct=%.2f direct_pct=%.2f observed_row_pct=%.2f unused=%lld observed=%lld\n",
                100.0 * ns[ANSWER] / ns[OTHER], 100.0 * ns[DIRECT] / ns[OTHER], 100.0 * ns[OBSERVE] / ns[OTHER], unused,
                observed);
        }
    };
    inline thread_local Costs* costs = nullptr;
    struct Tick {
        using Clock = std::chrono::steady_clock;
        Clock::time_point start = costs ? Clock::now() : Clock::time_point{};
        void charge(Part part) const {
            if (costs) {
                ++costs->calls[part];
                costs->ns[part] += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            }
        }
    };
}  // namespace bolt::read2
