// The share of the light that gets through the scene's surfaces between a point and a target (backend/carry/transmittance.cpp segment_transmittance,
// frontend/triangles/region_content.cpp passes): an opaque piece stops the segment, a partly covered one leaves 1 - coverage of it, and the planes the segment
// starts or ends on are skipped (at most two). One trace of the world's structure whose any-hit decides each piece it meets. Included by programs/walk.cu.
#pragma once

namespace {

    // The share of the segment from `start` to `target` (world).
    __device__ float transmittance(float3 start, float3 target) {
        const float3 span = target - start;
        const float len = length(span);
        if (!(len > 0.0f)) {
            return 1.0f;
        }
        unsigned blocked = 1u, share = __float_as_uint(1.0f), plane_a = 0xffffffffu, plane_b = 0xffffffffu, along = __float_as_uint(len);
        LINE_COUNT(LR_TRACES, 1);
        optixTrace(params.world, start, (1.0f / len) * span, 0.0f, len, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_ENFORCE_ANYHIT, GROUP_SHARE, 0, MISS_VISIBLE, blocked, share, plane_a,
                   plane_b, along);
        return blocked != 0u ? 0.0f : __uint_as_float(share);
    }

}  // namespace

// One thread a segment: its transmittance.
extern "C" __global__ void __raygen__transmittance() {
#ifdef BCU_WALK_COUNTERS
    const long long begin = clock64();
#endif
    const int i = static_cast<int>(optixGetLaunchIndex().x);
    const Segments& q = params.segments;
    if (i < min(*q.count, q.capacity)) {
        const float4 a = q.start[i], b = q.target[i];
        q.result[i] = transmittance(make3(a.x, a.y, a.z), make3(b.x, b.y, b.z));
#ifdef BCU_WALK_COUNTERS
        params.record[LR_COUNT * i + LR_MODE] = LR_SEGMENT;
        LINE_COUNT(LR_CYCLES, static_cast<unsigned>(clock64() - begin));
#endif
    }
}

// A piece met by a visibility segment (RegionContent::passes): one whose plane holds an end of the segment (within the cell's tolerance) is not in the way, for
// the first two planes there are (a third stops the segment); a partly covered piece multiplies the share by what it leaves, and the segment goes on (a product of
// 0 ends it); an opaque piece ends it.
extern "C" __global__ void __anyhit__share() {
    LINE_COUNT(LR_ANYHIT, 1);
    const SceneView& s = params.scene;
    const int p = static_cast<int>(optixGetPrimitiveIndex());
    const int row = s.gas_row[p];
    const int cell = cell_of_row(s, row);
    const Placement pl = load_placement(s, cell);
    const float3 origin = optixGetWorldRayOrigin(), direction = optixGetWorldRayDirection();
    const float3 end = origin + __uint_as_float(optixGetPayload_4()) * direction;
    const float* fm = s.piece_frame + 9 * row;
    const float* corner = s.piece_p + 9 * row;
    const float3 normal = make3(fm[6], fm[7], fm[8]), at = make3(corner[0], corner[1], corner[2]);
    const float tolerance = s.cell_tolerance[cell];
    if (fabsf(dot(normal, to_local(pl, origin) - at)) <= tolerance || fabsf(dot(normal, to_local(pl, end) - at)) <= tolerance) {
        const unsigned plane = static_cast<unsigned>(s.piece_i[5 * row + col::PIECE_PLANE]);
        if (plane == optixGetPayload_2() || plane == optixGetPayload_3()) {
            optixIgnoreIntersection();
            return;
        }
        if (optixGetPayload_2() == 0xffffffffu) {
            optixSetPayload_2(plane);
            optixIgnoreIntersection();
            return;
        }
        if (optixGetPayload_3() == 0xffffffffu) {
            optixSetPayload_3(plane);
            optixIgnoreIntersection();
            return;
        }
    }
    if (p < s.gas_partial_first) {
        return;
    }
    const float share = __uint_as_float(optixGetPayload_1()) * piece_share(s, row, origin + optixGetRayTmax() * direction);
    optixSetPayload_1(__float_as_uint(share));
    if (share > 0.0f) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __miss__visible() {
    optixSetPayload_0(0u);
}
