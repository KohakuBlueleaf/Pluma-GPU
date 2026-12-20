// The device program of land_rays.hpp: a thread a line.
#include <optix.h>

#include "../empty/table_geometry.cuh"
#include "land_rays.hpp"

using bolt::Real;
using namespace bolt::device_table;

extern "C" {
__constant__ bolt::device_operators::LandRayParams params;
}

extern "C" __global__ void __raygen__lines() {
    const unsigned i = optixGetLaunchIndex().x;
    const TableScene& sc = params.scene;
    const V3 o = params.origins[i], d = params.directions[i];
    // As the table's rays: the back of a face is passed, so the cell the line leaves is not met.
    optixTraverse(params.surfaces, make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z), Real(0), INFINITY, Real(0),
                  OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
                  0, 1, 0);
    int in = -1;
    if (optixHitObjectIsHit()) {
        const int met = params.surface[optixHitObjectGetPrimitiveIndex()];
        if (met >= 0) {
            const Piece& piece = sc.pieces[met];
            const Face& f = sc.faces[piece.face];
            const int K = sc.regions[f.region].K;
            const V2 on = disc_to_square({dot(d, f.t1), dot(d, f.t2)});
            in = piece.entry + interval_of(on.x, K) + K * interval_of(on.y, K);
        }
    }
    params.lands[i] = in;
}
