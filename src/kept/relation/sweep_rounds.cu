// The sweep kernels of around the visit: the (kind, bin) offsets and scatter, the forward to the wrapped step, the
// paused hits, the round close.
#include "sweep_device.cuh"
#include <cub/block/block_scan.cuh>

namespace bolt::resident::sweep {
    inline namespace kernels {
        // Exclusive offsets of the (kind, bin) counts of kinds [First, Last), after
        // the routes' slots for the answer kinds, and each kind's range.
        template <int First, int Last> __global__ void __launch_bounds__(1024) offsets(Sweep s) {
            constexpr int count = (Last - First) * bins, per = (count + 1023) / 1024;
            using Scan = cub::BlockScan<int, 1024>;
            __shared__ typename Scan::TempStorage temp;
            __shared__ int total;
            int* h = s.round->histogram + First * bins;
            const int base = First ? s.round->n : 0;
            int local[per], sum = 0;
            for (int k = 0; k < per; ++k) {
                const int i = threadIdx.x * per + k;
                local[k] = i < count ? h[i] : 0;
                sum += local[k];
            }
            int prefix, all;
            Scan(temp).ExclusiveSum(sum, prefix, all);
            prefix += base;
            for (int k = 0; k < per; ++k) {
                const int i = threadIdx.x * per + k;
                if (i < count)
                    h[i] = prefix;
                prefix += local[k];
            }
            if (!threadIdx.x)
                total = base + all;
            __syncthreads();
            const int k = threadIdx.x;
            if (k < Last - First)
                s.round->range[First + k] = {h[k * bins], k + 1 < Last - First ? h[(k + 1) * bins] : total};
        }

        template <int First, int Last> __global__ void __launch_bounds__(threads) scatter(Sweep s) {
            const int n = s.round->n;
            for (int j = global_thread(); j < n; j += gridDim.x * blockDim.x) {
                const auto& m = s.meet[j];
                if (m.kind >= First && m.kind < Last)
                    s.order[atomicAdd(&s.round->histogram[m.kind * bins + m.bin], 1)] = j;
            }
        }

        __global__ void defer_hits(Sweep s, Deferred* saved, Event* samples, int* origins) {
            const auto& b = s.live();
            for (int i = global_thread(); i < s.round->n; i += gridDim.x * blockDim.x) {
                auto& m = s.meet[i];
                if ((m.kind != SurfaceLaw && m.kind != SurfaceUniform) || m.record_piece < 0)
                    continue;
                const int o = b.origin[i];
                const Packet p = b.get(i);
                if (!alive(s, o) || !s.v.cells[p.cell].draws || p.mixed || p.shared >= s.v.cfg.depth)
                    continue;
                const int at = atomicAdd(&s.round->deferred, 1);
                if (at < s.capacity) {
                    saved[at] = {p, m};
                    samples[at] = {p.cell, m.record_piece, m.record_st, p.w};
                    origins[at] = o;
                } else
                    fail(s, o, Space);
                atomicSub(&s.round->histogram[m.kind * bins + m.bin], 1);
                m.kind = -1;
            }
        }

        __global__ void resume_hits(Sweep s, const Deferred* saved, const int* origins) {
            const int resumed = s.round->resumed;
            // Deferred beams the live buffer cannot hold fail their origins (redone on the host), as any beam past capacity.
            for (int j = resumed + global_thread(); j < min(s.round->deferred, s.capacity); j += gridDim.x * blockDim.x)
                fail(s, origins[j], Space);
            const int first = s.round->n - resumed;
            for (int j = global_thread(); j < resumed; j += gridDim.x * blockDim.x) {
                const int i = first + j;
                if (probing)
                    for (int k = 0; k < splits; ++k)
                        probe.split[size_t(i) * splits + k] = 0;
                s.live().put(i, saved[j].packet, origins[j]);
                const Meeting m = saved[j].meeting;
                s.meet[i] = m;
                classify(s, i, m.kind, m.bin);
            }
        }

        __global__ void prepare_resume(Sweep s, cudaGraphConditionalHandle first_round, int limit) {
            auto& r = *s.round;
            if (r.rounds >= limit)
                return;
            r.resumed = min(min(r.deferred, s.capacity), max(0, s.capacity - r.n));
            r.n += r.resumed;
            r.peak = max(r.peak, r.n);
            cudaGraphSetConditional(first_round, r.n > 0);
        }

        // Routes [First, Last) go to the wrapped walker step unchanged.
        template <int First, int Last> __global__ void __launch_bounds__(threads) forward(Sweep s) {
            const Range range{s.round->range[First].begin, s.round->range[Last - 1].end};
            const auto& b = s.live();
            for (int j = range.begin + global_thread(); j < range.end; j += gridDim.x * blockDim.x) {
                const int i = s.order[j];
                if (alive(s, b.origin[i]))
                    classify(s, i, Wrapped, (b.cell[i] * 2 + (b.flags[i] & Leave)) & (bins - 1));
            }
        }

        // Swap the beam buffers, clear the bins and decide on another round.
        template <bool graph>
        __global__ void __launch_bounds__(1024)
            close(Sweep s, cudaGraphConditionalHandle loop, int limit, int frontier) {
            auto& R = *s.round;
            for (int i = threadIdx.x; i < Kinds * bins; i += blockDim.x)
                R.histogram[i] = 0;
            if (threadIdx.x)
                return;
            if (s.trace_rounds && R.n) {
                unsigned long long time;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
                R.last_done = time;
                if (R.n > fat_round_beams)
                    R.fat_done = time;
            }
            // Beams past the capacity were refused (their origins failed): the next round holds what fits.
            const int next = min(R.next, s.capacity);
            R.peak = max(R.peak, next);
            R.parity ^= 1;
            R.n = next;
            R.next = 0;
            R.resumed = 0;
            ++R.rounds;
            if constexpr (graph)
                cudaGraphSetConditional(loop, next > frontier && R.rounds < limit);
        }

        __global__ void fail_live(Sweep s) {
            const int n = s.round->n;
            for (int j = global_thread(); j < n; j += gridDim.x * blockDim.x)
                fail(s, s.live().origin[j], Space);
        }

        template __global__ void offsets<0, routes>(Sweep s);
        template __global__ void offsets<routes, Kinds>(Sweep s);
        template __global__ void scatter<0, routes>(Sweep s);
        template __global__ void scatter<routes, Kinds>(Sweep s);
        template __global__ void forward<RouteFog, routes>(Sweep s);
        template __global__ void forward<RouteGlass, routes>(Sweep s);
        template __global__ void forward<RouteOrdinary, routes>(Sweep s);
        template __global__ void close<false>(Sweep s, cudaGraphConditionalHandle loop, int limit, int frontier);
        template __global__ void close<true>(Sweep s, cudaGraphConditionalHandle loop, int limit, int frontier);
        void set_state_rounds(const State& state) {
            set_state_here(state);
        }
    }  // namespace kernels
}  // namespace bolt::resident::sweep
