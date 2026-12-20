// What the host and the programs share of the sky's broad part sampled at the receiver (device/sky_draws.cuh): the size of the lattice of draws and the launch's record.
#pragma once
#include <cuda_runtime.h>

#include "src/read/physics/scene.cuh"

namespace bcu {

    // The number of draws an event takes of the sky's broad part: a quality knob of the read (`--sky=N`), a power of two from SKY_DRAWS_LEAST to SKY_DRAWS_MOST. This is the only place that
    // knows the default.
    constexpr int SKY_DRAWS_DEFAULT = 16, SKY_DRAWS_LEAST = 4, SKY_DRAWS_MOST = 256;

    BCU_FN bool sky_draws_valid(int n) { return n >= SKY_DRAWS_LEAST && n <= SKY_DRAWS_MOST && (n & (n - 1)) == 0; }

    // The stride of the second coordinate of the rank lattice of n draws, u_i = (frac((i + .5) / n + a), frac(((i stride) mod n + .5) / n + b)): the odd stride (coprime to n) for which the least
    // distance between two of the n points on the unit torus is the largest (the least of such strides where several are equal; docs/design.md). 16, 64 and 256 keep the CPU's (Connector::broad):
    // 3, 27 and 27 (for 256 the best is 71 with a least distance .0647 against .0618, not clearly better).
    BCU_FN int sky_stride(int n) {
        switch (n) {
            case 4: return 3;
            case 8: return 3;
            case 16: return 3;
            case 32: return 7;
            case 64: return 27;
            case 128: return 23;
            default: return 27;
        }
    }

    // What the programs and kernels that draw need of the batch's events: two float4 an event, the point and the first number of its shift, the law's normal
    // (zero: the event takes no light) and the second number.
    struct SkyDraws {
        const float4* events;
        const float4* directions;  // the launch's draws' directions (xyz) and whether the draw is traced (w 1), a place a draw from `first` (sky_directions_kernel)
        unsigned* bits;  // a bit a draw (event * draws + draw), a word of 32 draws: set where the sky is seen along the draw
        long long total;
        long long first;  // the first draw of this launch (a multiple of 32)
        int draws, stride;
        unsigned long long* traced;  // the rays traced (null: not counted); the verifying build (BCU_SKY_VERIFY) counts the draws whose direction differs after it
    };

    // The draws a launch of the sky's visibility takes: their directions are made first by a kernel of their own (a thread a draw, the card full of warps), then traced.
    constexpr long long SKY_CHUNK = 1LL << 21;

}  // namespace bcu
