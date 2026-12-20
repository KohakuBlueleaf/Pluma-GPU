// The sweep kernel of the roots: home samples traced and normalised per origin: the definition; sweep_roots_*.cu
// instantiate it, one file an instantiation, so they compile in parallel.
#pragma once
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        // Home samples are traced and normalised per origin, as wave::roots
        // does; the released departures are the beams of the first round.
        template <bool Extended> __global__ void roots(Sweep s, Lane* lanes, const int* active, int n, int begin) {
            const int tid = global_thread();
            for (int i = begin + tid; i < n; i += gridDim.x * blockDim.x) {
                Walker w{s.v, lanes[tid]};
                const Origin& o = s.v.origins[active[i]];
                for (;;) {
                    Packet p{};
                    bool home = false;
                    int expected = -1;
                    const int reason = w.packet(o, p, home, &expected);
                    if (reason >= 0) {
                        w.r.reason = reason;
                        break;
                    }
                    if (home) {
                        if ((w.r.reason = w.trace<Extended>(p, true)))
                            break;
                        continue;
                    }
                    const int slot = atomicAdd(&s.round->next, 1);
                    if (slot >= s.capacity) {
                        atomicExch(&s.round->overflow, 1);
                        w.r.reason = Space;
                        break;
                    }
                    s.beams[0].put(slot, p, i, expected);
                }
                auto& st = s.origins[i];
                const auto& r = w.r;
                st = {r.reason, r.steps, r.dispatched, 0, 0, r.sample, r.absorbed, r.cut, r.unresolved, r.sink};
                if (!r.reason && (r.events || r.stopped))
                    st.reason = Space;
                if (!st.reason)
                    flush_rows(s, i, w.lane, r.count);
            }
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
