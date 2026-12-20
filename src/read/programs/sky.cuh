// The visibility of the sky's broad part (device/sky_draws.cuh): a thread a draw of an event takes the direction its own kernel made (sky_directions_kernel: from the event's point and
// its shift, no queue of lines), traces the segment to a point beyond the scene where the direction is above the event's surface and the density is not zero, and each lane sets
// its own bit. Included by programs/walk.cu.
#pragma once
#include "src/read/physics/sky_draws.cuh"

// One thread a draw: bit `first + launch index` of the draws' bits (a draw of an event: event = bit / draws).
extern "C" __global__ void __raygen__sky() {
    const SkyDraws& q = params.sky;
    const long long at = static_cast<long long>(optixGetLaunchIndex().x), g = q.first + at;
    bool traced = false, seen = false;
    if (g < q.total) {
        const float4 d = q.directions[at];
        if (d.w > 0.0f) {
            const long long event = g / q.draws;
            const float4 a = q.events[2 * event];
            const float3 x = make3(a.x, a.y, a.z);
            traced = true;
            seen = transmittance(x, sky_point(params.scene, x, make3(d.x, d.y, d.z))) > 0.0f;
        }
#ifdef BCU_SKY_VERIFY
        // (the verifying build: the draw made here, in the thread, as the raygen made it before the directions had a kernel of their own, against the kernel's; counted where they differ in a bit)
        {
            const long long event = g / q.draws;
            const int draw = static_cast<int>(g - event * q.draws);
            const float4 a = q.events[2 * event], b = q.events[2 * event + 1];
            const SkyDraw m = sky_draw(params.scene, sky_lattice_point(draw, q.draws, q.stride, make2(a.w, b.w)));
            const bool above = m.density > 0.0f && dot(m.direction, make3(b.x, b.y, b.z)) > 0.0f;
            if (q.traced != nullptr && (above != (d.w > 0.0f) || (above && (__float_as_uint(m.direction.x) != __float_as_uint(d.x) || __float_as_uint(m.direction.y) != __float_as_uint(d.y) ||
                                                                                __float_as_uint(m.direction.z) != __float_as_uint(d.z))))) {
                atomicAdd(q.traced + 1, 1ULL);
            }
        }
#endif
    }
    // A lane that sees the sky sets its own bit of its own word (the words are zero before the launch): no assumption on which lanes of a warp share a word.
    if (seen) {
        atomicOr(&q.bits[g >> 5], 1u << static_cast<unsigned>(g & 31));
    }
    if (q.traced != nullptr) {
        // (the rays traced, counted by the lanes that are here together: any grouping of the lanes gives the same sum)
        const unsigned here = __activemask();
        const unsigned count = __popc(__ballot_sync(here, traced));
        if (count > 0u && (here & -here) == (1u << (threadIdx.x & 31u))) {
            atomicAdd(q.traced, static_cast<unsigned long long>(count));
        }
    }
}
