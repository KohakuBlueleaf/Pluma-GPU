#pragma once
#include "bolt/core/frame.hpp"

namespace bolt::assembly2 {
    struct Candidate {
        Vec3 lo, hi, n;
        int face;
    };
    struct Cone {
        Vec3 lo, hi;
        Real pad;
        BOLT_HOST_DEVICE Cone(const Frame& frame, Vec3 d, Real padding) : pad(padding) {
            const Vec3 local{dot(d, frame.t1), dot(d, frame.t2), dot(d, frame.m)};
            const Vec3 width{pad, pad, pad};
            lo = local - width;
            hi = local + width;
        }
        // Same order and rounded divisions as BundleReach::OfPiece::kept.
        BOLT_HOST_DEVICE bool keeps(const Candidate& c) const {
            Real against = (c.n.x > 0 ? lo.x : hi.x) * c.n.x + (c.n.y > 0 ? lo.y : hi.y) * c.n.y +
                           (c.n.z > 0 ? lo.z : hi.z) * c.n.z;
            if (!(against < pad))
                return false;
            Real lower = 0, upper = INFINITY;
            for (int a = 0; a < 3; ++a) {
                if (lo[a] > 0)
                    upper = fminf(upper, c.hi[a] / lo[a]);
                else if (lo[a] < 0)
                    lower = fmaxf(lower, c.hi[a] / lo[a]);
                else if (c.hi[a] < 0)
                    return false;
                if (hi[a] > 0)
                    lower = fmaxf(lower, c.lo[a] / hi[a]);
                else if (hi[a] < 0)
                    upper = fminf(upper, c.lo[a] / hi[a]);
                else if (c.lo[a] > 0)
                    return false;
            }
            return upper > 0 && lower <= upper;
        }
    };
}  // namespace bolt::assembly2
