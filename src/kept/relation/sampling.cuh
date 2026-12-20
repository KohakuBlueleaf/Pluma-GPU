#pragma once
#include "resident.hpp"

namespace bolt::resident {
    // Binary32 sin/cos on the small interval used by square and lattice
    // samples. Coefficients of the Arm/glibc sincosf approximation. Keep
    // reduction and polynomial evaluation in binary64. Near a float rounding
    // midpoint, libm implementations can differ, so replay that origin.
    __device__ inline bool ambiguous(double q) {
        const float f = float(fabs(q));
        return fabs(double(f) - fabs(q)) >= double(0.49999998L) * (nextafterf(f, INFINITY) - f);
    }
    __device__ inline Vec2 circle(Real t, bool& retry) {
        constexpr double quadrant = 0x1.921fb54442d18p+0;
        const int k = int(nearbyint(double(t) / quadrant));
        const double x = double(t) - double(k) * quadrant, a = x * x;
        const double y = x + x * a * (-0x1.555545995a603p-3 + a * (0x1.1107605230bc4p-7 - a * 0x1.994eb3774cf24p-13));
        const double z =
            1 + a * (-0x1.ffffffd0c621cp-2 +
                     a * (0x1.55553e1068f19p-5 + a * (-0x1.6c087e89a359dp-10 + a * 0x1.99343027bf8c3p-16)));
        retry |= ambiguous(y) || ambiguous(z);
        return {Real(((k + 1) & 2 ? -1 : 1) * (k & 1 ? y : z)), Real((k & 2 ? -1 : 1) * (k & 1 ? z : y))};
    }
    __device__ inline Vec3 disc(Vec2 u, bool& retry) {
        const Real a = 2 * u.x - 1, b = 2 * u.y - 1;
        const bool side = fabsf(a) > fabsf(b);
        const Real r = side ? a : b;
        const Real angle = r == 0 ? 0 : side ? (PI / 4) * (b / a) : PI / 2 - (PI / 4) * (a / b);
        Vec2 xy = r * circle(angle, retry);
        return {xy.x, xy.y, sqrtf(fmaxf(0, 1 - xy.x * xy.x - xy.y * xy.y))};
    }
    // Match surface_line's choice of random coordinates. A midpoint in
    // a coordinate unused by this lobe must not roll back a whole origin.
    __device__ inline law::Number number(const law::Event& e, int i, int lines, Vec2 u, bool& retry) {
        const auto form = law::coordinates(e, i, lines);
        if (form == law::Coordinates::Angle) {
            Vec2 cs = circle(2 * PI * u.y, retry);
            return {u, cs.x, cs.y, {}};
        }
        if (form == law::Coordinates::None)
            return {u, 0, 0, {}};
        return {u, 0, 0, disc(u, retry)};
    }
}  // namespace bolt::resident
