// The trace of one nearest-hit query on OptiX (private to frontend/triangles/optix), the walk's search for the nearest
// piece (walk_programs.cu): the line traced against its cell's acceleration
// structure over the open range t_lo < t < t_hi (and t > 0, as ray_triangle), both sides of every triangle met; the
// closest hit gives the piece and its t. The pieces of the query's skipped planes are ignored by the any-hit program,
// which runs only for a query that skips a plane. Five payload values: t, piece, skip_a, skip_b, cell.
#pragma once
#include <optix.h>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    // The piece met (-1: none) and its t (t_hi when none).
    struct NearestHit {
        Real t;
        int piece;
    };

    // The smallest float above x, for x >= 0 finite (the open bound below as OptiX's closed tmin).
    __device__ __forceinline__ Real above_real(Real x) {
        return __int_as_float(__float_as_int(x) + 1);
    }
    // The largest float below x, for x > 0 (the open bound above as OptiX's closed tmax; +inf gives the largest).
    __device__ __forceinline__ Real below_real(Real x) {
        return __int_as_float(__float_as_int(x) - 1);
    }

    // The piece of the cell `cell` (structure `gas`, 0 for none) the line meets first in the open range, and its t
    // (t_hi and -1: none).
    __device__ __forceinline__ NearestHit trace_nearest(OptixTraversableHandle gas, V3 o, V3 d, Real t_lo, Real t_hi,
                                                        int skip_a, int skip_b, int cell) {
        NearestHit h{t_hi, -1};
        // nearest accepts t > t_lo, t < t_hi and (ray_triangle) t > 0: the closed range [above(lo), below(t_hi)]
        // holds exactly the floats of that open one.
        const Real lo = above_real(t_lo > Real(0) ? t_lo : Real(0));
        if (gas != 0 && t_hi > Real(0) && lo <= below_real(t_hi)) {
            unsigned t_bits = __float_as_uint(t_hi), piece = 0xffffffffu;
            unsigned a = static_cast<unsigned>(skip_a), b = static_cast<unsigned>(skip_b),
                     c = static_cast<unsigned>(cell);
            const bool skips = skip_a >= 0 || skip_b >= 0;
            optixTrace(gas, make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z), lo, below_real(t_hi), Real(0),
                       OptixVisibilityMask(255), skips ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0,
                       t_bits, piece, a, b, c);
            if (piece != 0xffffffffu) {
                h.t = __uint_as_float(t_bits);
                h.piece = static_cast<int>(piece);
            }
        }
        return h;
    }

    // The any-hit program's body: a piece of a skipped plane is ignored (`cells` the run's).
    __device__ __forceinline__ void skip_planes(const Cell* cells) {
        const int plane = cells[optixGetPayload_4()].pieces[optixGetPrimitiveIndex()].plane;
        if (plane == static_cast<int>(optixGetPayload_2()) || plane == static_cast<int>(optixGetPayload_3())) {
            optixIgnoreIntersection();
        }
    }

    // The closest-hit program's body: the hit's t and piece into the payload.
    __device__ __forceinline__ void closest_piece() {
        optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
        optixSetPayload_1(optixGetPrimitiveIndex());
    }

}  // namespace bolt::device_walk
