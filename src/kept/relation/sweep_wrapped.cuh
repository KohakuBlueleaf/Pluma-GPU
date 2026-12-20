// The sweep kernel of the whole walker step of one visit: the definition; sweep_wrapped_*.cu instantiate it, one file
// an instantiation, so they compile in parallel.
#pragma once
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        // The whole walker step of one visit: the cell's answer and the visit's
        // rows, events, stops and children. Kind files replace it kind by kind.
        template <bool Extended> __global__ void __launch_bounds__(threads) wrapped(Sweep s, Visit* scratch) {
            const Range range = s.round->range[Wrapped];
            const auto& b = s.live();
            const int tid = global_thread();
            for (int j = range.begin + tid; j < range.end; j += gridDim.x * blockDim.x) {
                const int i = s.order[j];
                const int o = b.origin[i];
                if (!alive(s, o))
                    continue;
                const Packet p = b.get(i);
                const auto& m = s.v.cells[p.cell];
                const auto& c = s.v.geo.cells[p.cell];
                auto& lane = scratch[tid];
                WalkerImpl<Visit> w{s.v, lane};
                const long long t0 = clock64();
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                const auto d = kept_gpu::local(c, p.d), from = kept_gpu::local(c, p.point - c.origin);
                if (m.glass.ior > 0) {
                    auto base = m.answer;
                    base.formula = false;
                    lane.a.query(base, p, d, from, key);
                } else
                    lane.a.query(m.answer, p, d, from, key, m.mask);
                const long long t1 = clock64();
                if (const int reason = w.template trace<Extended, true>(p, false)) {
                    fail(s, o, reason);
                    continue;
                }
                const auto& r = w.r;
                flush_rows(s, o, lane, r.count);
                for (int k = 0; k < r.events; ++k)
                    event(s, o, lane.events[k]);
                for (int k = 0; k < r.stopped; ++k)
                    stop(s, o, lane.stops[k]);
                int first_child = -1;
                if (w.top) {
                    const int first = warp_reserve(&s.round->next, w.top);
                    first_child = first;
                    if (first + w.top > s.capacity) {
                        atomicExch(&s.round->overflow, 1);
                        fail(s, o, Space);
                    } else
                        for (int k = 0; k < w.top; ++k)
                            s.next().put(first + k, lane.stack[k], o);
                }
                flush_sums(s, o, r);
                if (probing) {
                    const long long t2 = clock64();
                    probe.query[i] = t1 - t0;
                    probe.trace[i] = t2 - t1;
                    const auto& av = m.answer;
                    int nodes = 0, tests = 0;
                    const long long m0 = clock64();
                    count_march(av, p.leave || p.face < 0 ? from : answer_kernel::face_point(av.faces[p.face], p.st), d,
                                nodes, tests);
                    probe.march[i] = clock64() - m0;
                    probe.nodes[i] = nodes;
                    probe.tests[i] = tests;
                    probe.tree[i] = av.node_count;
                    probe.children[i] = w.top;
                    probe.rows[i] = r.count;
                    const int par = s.round->parity;
                    const long long chain = probe.chain[par][i] + probe.enter[i] + (t2 - t0);
                    atomicMax(probe.chain_max, (unsigned long long)chain);
                    if (w.top && first_child >= 0 && first_child + w.top <= s.capacity)
                        for (int k = 0; k < w.top; ++k)
                            probe.chain[par ^ 1][first_child + k] = chain;
                }
            }
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
