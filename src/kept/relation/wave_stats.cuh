#pragma once

// Diagnostic builds only. One update per warp at entry/exit, with a
// separate lane sample at the first useful operation in a dense range.
namespace bolt::resident::wave {
#ifdef BOLT_KEPT4_COUNTERS
    enum Phase { Source, Cross, Continue, GlassQuery, Ordinary, Passing, EventRows, Scatter, Fold, PhaseCount };
    struct Stat {
        unsigned long long warp_ns, warps, groups, live, tail_ns;
    };
    struct Watch {
        Stat* s;
        unsigned long long start;
        __device__ static unsigned long long now() {
            unsigned long long time;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
            return time;
        }
        __device__ Watch(Stat* stats, Phase phase) : s(stats ? stats + phase : nullptr), start(s ? now() : 0) {}
        __device__ void sample() {
            if (!s)
                return;
            unsigned m = __activemask();
            if ((threadIdx.x & 31) == __ffs(m) - 1) {
                atomicAdd(&s->live, (unsigned long long)__popc(m));
                atomicAdd(&s->groups, 1ull);
            }
        }
        __device__ ~Watch() {
            if (s && !(threadIdx.x & 31)) {
                auto ns = now() - start;
                atomicAdd(&s->warp_ns, ns);
                atomicMax(&s->tail_ns, ns);
                atomicAdd(&s->warps, 1ull);
            }
        }
    };
#define KEPT4_WATCH(phase) wave::Watch watch(q.stats, phase)
#define KEPT4_SAMPLE() watch.sample()
#else
#define KEPT4_WATCH(phase) ((void)0)
#define KEPT4_SAMPLE() ((void)0)
#endif
}  // namespace bolt::resident::wave
