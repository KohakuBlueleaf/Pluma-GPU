#pragma once
// Compiled only in the diagnostic build. Per-lane clocks include time spent
// waiting for a divergent sibling. They are not additive kernel wall times.
namespace bolt::resident {
    using Ticks = unsigned long long;
    enum Kind { PassCell, Glass, Masked, Narrow, Surface, End, Kinds };
    struct Times {
        Ticks count, total, before, query, children;
    };
    struct Detail {
        Times kinds[Kinds];
        Ticks cycles[33], turns[33];
        Ticks private_cycles, packets, multi, deep;
        unsigned longest;
    };
    struct Visit {
        Detail* detail;
        Ticks start, query = 0, answered = 0, draw = 0;
        int kind = End;
        __device__ ~Visit() {
            const auto now = clock64();
            auto& t = detail->kinds[kind];
            ++t.count;
            t.total += now - start;
            if (query)
                t.before += query - start;
            if (answered)
                t.query += answered - query;
            if (draw)
                t.children += now - draw;
        }
    };

    inline void print_detail(const std::vector<Detail>& rows) {
        Detail d{};
        for (const auto& r : rows) {
            for (int k = 0; k < Kinds; ++k) {
                auto& q = d.kinds[k];
                const auto& a = r.kinds[k];
                q.count += a.count;
                q.total += a.total;
                q.query += a.query;
                q.before += a.before;
                q.children += a.children;
            }
            for (int i = 1; i <= 32; ++i) {
                d.turns[i] += r.turns[i];
                d.cycles[i] += r.cycles[i];
            }
            d.packets += r.packets;
            d.multi += r.multi;
            d.deep += r.deep;
            d.private_cycles += r.private_cycles;
            d.longest = std::max(d.longest, r.longest);
        }
        Ticks all = 0, full = 0, used = 0, thin = 0;
        for (int i = 1; i <= 32; ++i) {
            all += d.cycles[i];
            full += 32 * d.cycles[i];
            used += i * d.cycles[i];
            if (i <= 4)
                thin += d.cycles[i];
            std::printf("GPU_KEPT3 occupancy=%d refills=%llu cycles=%llu\n", i, d.turns[i], d.cycles[i]);
        }
        std::printf("GPU_KEPT3 packets=%llu multi=%llu deep8=%llu longest=%u lane_cycles=%llu warp_cycles=%llu "
                    "thin_pct=%.2f weighted_live_pct=%.2f\n",
                    d.packets, d.multi, d.deep, d.longest, d.private_cycles, all, 100.0 * thin / all, 100.0 * used / full);
        const char* labels[] = {"pass", "glass", "mask", "narrow", "surface", "end"};
        for (int k = 0; k < Kinds; ++k) {
            const auto& a = d.kinds[k];
            std::printf("GPU_KEPT3 kind=%s count=%llu cycles=%llu before=%llu query=%llu children=%llu\n",
                        labels[k], a.count, a.total, a.before, a.query, a.children);
        }
    }
}
