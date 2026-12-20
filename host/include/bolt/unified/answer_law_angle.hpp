// Tent weights depend on the low bits of atan2f. A rounded double atan2 differs on
// common Linux libm builds which round the ratio, atan and quadrant separately.
#pragma once
#include <cmath>
#include "bolt/core/host_device.hpp"

namespace bolt::law {
    // Binary32 coefficients and argument reduction from the fdlibm atan approximation.
    // Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    // Developed at SunPro, a Sun Microsystems, Inc. business.
    // Permission to use, copy, modify, and distribute this software is freely
    // granted, provided that this notice is preserved.
    // atan(x), x >= 0. Reduce around 0, 1/2, 1, 3/2 and infinity.
    // The high and low parts of atan(center) and the two chains of the
    // odd polynomial preserve the individual binary32 roundings.
    BOLT_HOST_DEVICE inline float atan_positive(float x) {
        // The large-ratio branch rounds pi/2 once, before quadrant adjustment.
        if (x >= 0x1p25f) {
            return 0x1.921fb6p0f;
        }
        float hi = 0, lo = 0;
        if (x < 0.4375f) {
            if (x < 0x1p-29f) {
                return x;
            }
        } else if (x < 0.6875f) {
            hi = 0.46364760399f;
            lo = 5.0121582440e-09f;
            x = (2 * x - 1) / (2 + x);
        } else if (x < 1.1875f) {
            hi = 0.78539812565f;
            lo = 3.7748947079e-08f;
            x = (x - 1) / (x + 1);
        } else if (x < 2.4375f) {
            hi = 0.98279368877f;
            lo = 3.4473217170e-08f;
            x = (x - 1.5f) / (1 + 1.5f * x);
        } else {
            hi = 1.5707962513f;
            lo = 7.5497894159e-08f;
            x = -1 / x;
        }
        const float z = x * x, w = z * z;
        const float a =
            z *
            (3.3333334327e-01f +
             w * (1.4285714924e-01f +
                  w * (9.0908870101e-02f + w * (6.6610731184e-02f + w * (4.9768779427e-02f + w * 1.6285819933e-02f)))));
        const float b =
            w *
            (-2.0000000298e-01f +
             w * (-1.1111110449e-01f + w * (-7.6918758452e-02f + w * (-5.8335702866e-02f + w * (-3.6531571299e-02f)))));
        return hi - ((x * (a + b) - lo) - x);
    }

    // Disc coordinates are finite. The origin is handled before asking for an angle.
    BOLT_HOST_DEVICE inline float float_quadrant(float y, float x) {
        constexpr float pi = 3.14159265358979323846f, tail = -8.742277657347586e-8f;
        if (y == 0) {
            return x < 0 ? std::copysign(pi, y) : y;
        }
        if (x == 0) {
            return std::copysign(pi / 2, y);
        }
        const float ratio = std::fabs(y / x);
        const float a = atan_positive(ratio);
        return std::copysign(x < 0 ? pi - (a - tail) : a, y);
    }

    // Pick the host convention from values where the two forms differ. On a host
    // with a different libm the check against the original callbacks remains strict.
    inline bool uses_float_quadrants() {
        for (int i = 1; i < 32; ++i) {
            const float x = 0.1f * i - 1.7f, y = 0.125f * i;
            if (std::atan2(y, x) != float_quadrant(y, x)) {
                return false;
            }
        }
        return true;
    }
}  // namespace bolt::law
