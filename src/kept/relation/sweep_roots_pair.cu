// The sweep kernels of paired public roots: two lanes trace independent home samples.
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        // Home samples have independent keys. Two lanes walk alternating
        // seeds, then normalize both child lists by the origin totals.
        __global__ void paired_roots(Sweep s, Lane* lanes, const int* active, int n) {
            const int tid = global_thread(), rank = tid & 1;
            const unsigned pair = 3u << (tid & 30);
            for (int i = tid / 2; i < n; i += gridDim.x * blockDim.x / 2) {
                Walker w{s.v, lanes[tid]};
                const auto& o = s.v.origins[active[i]];
                auto& r = w.r;
                const int seeds = o.end - o.begin;
                for (w.seed = rank; w.seed < seeds; ++w.seed) {
                    Packet p{};
                    bool home = false;
                    int expected = -1;
                    const int reason = w.packet(o, p, home, &expected);
                    if (reason >= 0) {
                        r.reason = reason;
                        break;
                    }
                    if ((r.reason = w.trace<false, false, false, false, false, true>(p, true)))
                        break;
                }
                auto sum = [&](Colour v) {
                    return Colour{v.x + __shfl_xor_sync(pair, v.x, 1), v.y + __shfl_xor_sync(pair, v.y, 1),
                                  v.z + __shfl_xor_sync(pair, v.z, 1)};
                };
                w.initial = sum(w.initial);
                r.sample = sum(r.sample);
                r.absorbed = sum(r.absorbed);
                r.cut = sum(r.cut);
                r.sink = sum(r.sink);
                r.steps += __shfl_xor_sync(pair, r.steps, 1);
                r.dispatched += __shfl_xor_sync(pair, r.dispatched, 1);
                const int top = w.top + __shfl_xor_sync(pair, w.top, 1);
                const int homes = w.homes + __shfl_xor_sync(pair, w.homes, 1);
                if (top > max_stack || homes > 16 || r.events || r.stopped || r.count)
                    r.reason = Space;
                const int other = __shfl_xor_sync(pair, r.reason, 1);
                if (!r.reason)
                    r.reason = other;
                r.unresolved = {w.initial.x > 0 ? 0 : o.rays.x, w.initial.y > 0 ? 0 : o.rays.y,
                                w.initial.z > 0 ? 0 : o.rays.z};
                if (!rank)
                    s.origins[i] = {r.reason,   r.steps, r.dispatched, 0,     0, r.sample,
                                    r.absorbed, r.cut,   r.unresolved, r.sink};
                __syncwarp(pair);
                if (r.reason)
                    continue;
                for (int k = 0; k < w.homes + w.top; ++k) {
                    const bool home = k < w.homes;
                    Packet p = home ? w.lane.home[k] : w.lane.stack[k - w.homes];
                    p.w = home ? o.mass * fraction(p.w, r.sample) : o.rays * fraction(p.w, w.initial);
                    if (!(peak(p.w) > 0))
                        continue;
                    const int slot = atomicAdd(&s.round->next, 1);
                    if (slot >= s.capacity) {
                        atomicExch(&s.round->overflow, 1);
                        fail(s, i, Space);
                        break;
                    }
                    s.beams[0].put(slot, p, i);
                }
            }
        }

        void set_state_roots_pair(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
