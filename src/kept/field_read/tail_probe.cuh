// Diagnostic only. One lane per warp reports its lifetime and SM. Count
// active query steps on the host from the same results as normal dispatch.
struct WarpLife {
    unsigned long long start, end;
    unsigned sm;
    __device__ void begin() {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    }
    __device__ void finish() { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end)); }
};

void report_warps(const std::vector<WarpLife>& lives, const TailResult* out, int n, int sm) {
    unsigned long long first = ~0ull, last = 0, elapsed = 0, steps = 0, capacity = 0;
    std::set<unsigned> seen, middle, late;
    for (auto w : lives) {
        first = std::min(first, w.start);
        last = std::max(last, w.end);
        elapsed += w.end - w.start;
        seen.insert(w.sm);
    }
    for (auto w : lives) {
        const auto alive = [&](int pct) {
            const auto t = first + (last - first) * pct / 100;
            return w.start <= t && t < w.end;
        };
        if (alive(50)) middle.insert(w.sm);
        if (alive(90)) late.insert(w.sm);
    }
    for (int i = 0; i < n; i += 32) {
        int longest = 0;
        for (int j = i; j < std::min(i + 32, n); ++j) {
            longest = std::max(longest, out[j].steps);
            steps += out[j].steps;
        }
        capacity += 32ull * longest;
    }
    std::printf("READ2_WARPS sms=%d seen=%zu mid=%zu late=%zu mean_warps_sm=%.3f step_lane_fraction=%.5f "
                "tail_in=%zu tail_out=%zu scratch_per_lane=%zu\n", sm, seen.size(), middle.size(), late.size(),
                double(elapsed) / std::max(1ull, last - first) / sm, double(steps) / std::max(1ull, capacity),
                sizeof(Tail), sizeof(TailResult), sizeof(resident::AnswerSlot));
}
