// The sweep kernels of the entry: crossing out of the cell, entry locate and the termination cut.
#include "sweep_device.cuh"

namespace bolt::resident::sweep {
    inline namespace kernels {
        // Crossing out of the cell, entry locate and the termination cut; the
        // surviving beams are counted into their (kind, cell) bin.
        // Under Warp a whole warp enters one beam (rounds below warp_below):
        // every lane runs the same steps, the locates are the warp's, lane 0 writes.
        template <bool Warp, bool StrictInterior> __global__ void __launch_bounds__(threads) enter(Sweep s) {
            const int n = s.round->n - s.round->resumed;
            if (Warp ? n >= s.warp_below : n < s.warp_below)
                return;
            const auto& b = s.live();
            __shared__ LocateScratch locate_scratch[Warp ? threads / 32 : 1];
            const int lane = threadIdx.x & 31;
            auto& sh = locate_scratch[Warp ? threadIdx.x / 32 : 0];
            const int first = Warp ? global_thread() / 32 : global_thread();
            const int stride = Warp ? gridDim.x * blockDim.x / 32 : gridDim.x * blockDim.x;
            const bool writer = !Warp || !lane;
            for (int j = first; j < n; j += stride) {
                if (writer)
                    s.meet[j].kind = -1;
                const long long t0 = clock64();
                if (probing && writer) {
                    probe.query[j] = probe.trace[j] = probe.enter[j] = probe.cross[j] = probe.march[j] = 0;
                    probe.nodes[j] = probe.tests[j] = probe.tree[j] = 0;
                    probe.work[j] = probe.children[j] = probe.rows[j] = 0;
                    probe.cell[j] = -1;
                    for (int k = 0; k < splits; ++k)
                        probe.split[size_t(j) * splits + k] = 0;
                }
                const int o = b.origin[j];
                if (!uniform_alive<Warp>(s, o))
                    continue;
                Packet p = b.get(j);
                if (probing && writer && p.cell >= 0)
                    probe.work[j] = locate_work(s.v.cells[p.cell].answer, p.face, p.st);
                Crossings local;
                WalkerImpl<Crossings> w{s.v, local};
                const bool crossing = !p.leave;
                const long long c0 = clock64();
                long long last = c0;
                if (crossing)
                    if (const int reason = Warp ? warp_cross(w, p, b.expected[j], sh, lane)
                                                : w.cross<StrictInterior>(p, b.expected[j])) {
                        if (writer)
                            fail(s, o, reason);
                        continue;
                    }
                if (probing && writer)
                    probe.cross[j] = clock64() - c0;
                if (writer)
                    split_at(j, 0, last);
                bool live = false;
                const Colour w_in = p.w;
                const bool ended = roulette_ends(s, p, w.r);
                if (writer && !ended && (p.w.x != w_in.x || p.w.y != w_in.y || p.w.z != w_in.z))
                    b.w[j] = p.w;
                if (!ended && p.cell >= 0 && peak(p.w) > 0) {
                    if (peak(p.w) <= p.cut || p.steps >= s.v.cfg.max_steps || p.events >= s.v.cfg.max_events)
                        w.r.cut = w.r.cut + p.w;
                    else {
                        const auto& m = s.v.cells[p.cell];
                        if (!m.traceable) {
                            if (writer)
                                fail(s, o, Unsupported);
                            continue;
                        }
                        if (crossing) {
                            bool out = false;
                            const Vec3 local_d = kept_gpu::local(s.v.geo.cells[p.cell], p.d);
                            const int at =
                                Warp ? warp_locate(m.answer, p.face, p.st, local_d, &out, sh, lane)
                                     : answer_kernel::locate<StrictInterior>(m.answer, p.face, p.st, local_d, &out);
                            if (out) {
                                if (writer)
                                    fail(s, o, Channel);
                                continue;
                            }
                            if (writer && s.reuse_entry) {
                                s.meet[j].record_piece = at;
                            }
                            p.in_face = at >= 0 ? p.face : m.answer.face_count;
                            if (at >= 0 && !w.add(Crossing, s.v.map[m.in + at], p.w)) {
                                if (writer)
                                    fail(s, o, Space);
                                continue;
                            }
                            if (writer)
                                b.put(j, p, o);
                        }
                        live = true;
                    }
                }
                if (writer)
                    split_at(j, 1, last);
                if (!writer)
                    continue;
                flush_rows(s, o, local, w.r.count);
                if (writer)
                    split_at(j, 2, last);
                flush_sums(s, o, w.r);
                if (writer)
                    split_at(j, 3, last);
                if (probing && writer) {
                    if (live && !p.leave)
                        probe.work[j] += locate_work(s.v.cells[p.cell].answer, p.face, p.st);
                    probe.cell[j] = p.cell;
                    probe.enter[j] = clock64() - t0;
                }
                if (live) {
                    const auto& m = s.v.cells[p.cell];
                    const int route = s.v.fogs && s.v.fogs[p.cell].sigma > 0 ? RouteFog
                                      : m.glass.ior > 0                      ? RouteGlass
                                      : m.mask.factor > 0                    ? RouteMasked
                                                                             : RouteOrdinary;
                    const int bin = (p.cell * 2 + int(p.leave)) & (bins - 1);
                    s.meet[j].kind = route;
                    s.meet[j].bin = bin;
                    atomicAdd(&s.round->histogram[route * bins + bin], 1);
                }
            }
        }

        template __global__ void enter<false>(Sweep s);
        template __global__ void enter<false, true>(Sweep s);
        template __global__ void enter<true>(Sweep s);
        void set_state_enter(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
