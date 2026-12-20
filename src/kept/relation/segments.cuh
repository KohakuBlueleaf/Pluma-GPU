#pragma once
#include "continuation.cuh"
#include <cub/device/device_radix_sort.cuh>

namespace bolt::resident {
    // Keep the large per-origin stack and hash table stationary. Only a lane
    // number plus a scheduling key moves through the radix sort.
    struct Saved {
        Result r;
        Colour initial;
        std::uint64_t seed, seen;
        int top, homes, first, next, index;

        __device__ void restore(Walker& w) const {
            w.r = r;
            w.initial = initial;
            w.seed = seed;
            w.seen = seen;
            w.top = top;
            w.homes = homes;
            w.first = first;
            w.next = next;
        }
    };
    struct Segment {
        Saved* state = nullptr;
        const unsigned* order = nullptr;
        unsigned* keys = nullptr;
        int count = 0, budget = 0;
        static constexpr int bits = 15;  // at most 512 two-warp blocks
        __device__ int slot(int tid) const { return order && tid < count ? int(order[tid] & ((1u << bits) - 1)) : tid; }
        __device__ void save(int tid, int slot, const Walker& w, int index, const Origin& o) const {
            state[slot] = {w.r, w.initial, w.seed, w.seen, w.top, w.homes, w.first, w.next, index};
            const bool stacked = w.first >= 0 && w.top > w.first;
            const auto* p = stacked ? &w.lane.stack[w.top - 1] : nullptr;
            const unsigned cell = p ? p->cell : o.cell;
            const unsigned kind = p ? 2 + 2 * int(p->leave) + int(p->one) : int(w.first < 0);
            const unsigned depth = stacked ? 32 - __clz(w.top - w.first) : 0;
            // Collisions only affect grouping. Reserve the high bit for retired slots.
            const unsigned group = ((cell & 511u) << 7) | (kind << 4) | depth;
            keys[tid] = (group << bits) | unsigned(slot);
        }
    };
}  // namespace bolt::resident
