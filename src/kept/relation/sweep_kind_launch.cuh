#pragma once
// The kind kernels' launch traits and declarations: what the pass needs to launch them; the
// definitions are in sweep_kinds.cuh (compiled once, in sweep_kinds.cu).
#include "sweep.cuh"

namespace bolt::resident::sweep {

    // Per-kind launch configuration traits (primary template in sweep.cuh).
    // SurfaceLaw's live working set across law::surface_line + merge is ~100 regs;
    // min_blocks=2 (128 regs/thread on sm_89, 33% occ = 16 warps/SM) cuts spill
    // traffic by >8x (1924 B -> ~200 B) while keeping 4 warps/sub-partition.
    template <> struct KindLaunch<SurfaceLaw> {
        static constexpr int block = 256;     // 16 half-warps per block
        static constexpr int min_blocks = 2;  // 33% occupancy @ <= 128 regs on L4
    };

    template <> struct KindLaunch<SurfaceUniform> {
        static constexpr int block = 256;
        static constexpr int min_blocks = 4;  // 67% occupancy @ <= 64 regs
    };

    template <> struct KindLaunch<Pass> {
        static constexpr int block = 256;
        static constexpr int min_blocks = 4;  // 67% occupancy @ <= 64 regs
    };

    template <> struct KindLaunch<Ended> {
        static constexpr int block = 256;
        static constexpr int min_blocks = 6;
    };

    template <> struct KindLaunch<GlassEvent> {
        static constexpr int block = 256;
        static constexpr int min_blocks = 4;
    };

    // Primary template declarations (specialized per Kind and Warp mode below).
    template <Kind K, bool Warp = false>
    __global__ void __launch_bounds__(KindLaunch<K>::block, KindLaunch<K>::min_blocks) kind(Sweep s);

    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceUniform>::block,
                                      KindLaunch<SurfaceUniform>::min_blocks) kind<SurfaceUniform, false>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceLaw>::block,
                                      KindLaunch<SurfaceLaw>::min_blocks) kind<SurfaceLaw, true>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<SurfaceUniform>::block,
                                      KindLaunch<SurfaceUniform>::min_blocks) kind<SurfaceUniform, true>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<Pass>::block, KindLaunch<Pass>::min_blocks) kind<Pass, false>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<Pass>::block, KindLaunch<Pass>::min_blocks) kind<Pass, true>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<Ended>::block,
                                      KindLaunch<Ended>::min_blocks) kind<Ended, false>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<GlassEvent>::block,
                                      KindLaunch<GlassEvent>::min_blocks) kind<GlassEvent, false>(Sweep s);
    template <>
    __global__ void __launch_bounds__(KindLaunch<GlassEvent>::block,
                                      KindLaunch<GlassEvent>::min_blocks) kind<GlassEvent, true>(Sweep s);
}  // namespace bolt::resident::sweep
