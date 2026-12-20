// The carrier's interval inside the world planes of a convex region. Both the
// host region tree and a read bundle use this same entry and face tie rule.
#pragma once

#include <cmath>

#include "bolt/core/vec.hpp"

#ifdef __CUDACC__
#define BOLT_REGION_FN __host__ __device__
#else
#define BOLT_REGION_FN
#endif

namespace bolt {
    struct RegionInterval {
        Real in = -INFINITY, out = INFINITY;
        int face = -1;

        BOLT_REGION_FN bool clip(int index, Vec3 point, Vec3 normal, Vec3 o, Vec3 d) {
            const Real dn = dot(d, normal);
            const Real ahead = dot(point - o, normal);
            if (dn == 0) {
                return !(ahead < 0);
            }
            const Real s = ahead / dn;
            if (dn < 0) {
                if (s > in) {
                    in = s;
                    face = index;
                }
            } else if (s < out) {
                out = s;
            }
            return true;
        }
        BOLT_REGION_FN Real distance() const { return in < 0 ? Real(0) : in; }
        BOLT_REGION_FN bool enters() const { return face >= 0 && out > distance(); }
    };
}  // namespace bolt

#undef BOLT_REGION_FN
