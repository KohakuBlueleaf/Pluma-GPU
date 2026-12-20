// Direction squares (docs/implementation.md 3): the concentric map of the unit square
// onto the unit disc, lifted to the hemisphere. Area on the square is projected solid
// angle over pi, so each of the K x K squares has mu = pi / K^2.
#pragma once

#include "bolt/core/trig_real.hpp"
#include <algorithm>

#include "bolt/core/frame.hpp"

namespace bolt {

    constexpr Real PI = 3.14159265358979323846;

    // The disc point of the square point (u, v) in [0, 1]^2.
    inline Vec2 square_to_disc(Vec2 s) {
        const Real a = 2.0 * s.x - 1.0, b = 2.0 * s.y - 1.0;
        if (a == 0.0 && b == 0.0) {
            return {0.0, 0.0};
        }
        Real r, phi;
        if (std::fabs(a) > std::fabs(b)) {
            r = a;
            phi = (PI / 4.0) * (b / a);
        } else {
            r = b;
            phi = PI / 2.0 - (PI / 4.0) * (a / b);
        }
        Real sine, cosine;
        sin_cos_of(phi, &sine, &cosine);
        return {r * cosine, r * sine};
    }

    // The square point of the disc point d (the inverse of square_to_disc).
    inline Vec2 disc_to_square(Vec2 d) {
        const Real r = std::sqrt(d.x * d.x + d.y * d.y);
        if (r == 0.0) {
            return {0.5, 0.5};
        }
        Real phi = atan2_of(d.y, d.x);
        if (phi < -PI / 4.0) {
            phi += 2.0 * PI;
        }
        Real a, b;
        if (phi < PI / 4.0) {
            a = r;
            b = phi * a / (PI / 4.0);
        } else if (phi < 3.0 * PI / 4.0) {
            b = r;
            a = -(phi - PI / 2.0) * b / (PI / 4.0);
        } else if (phi < 5.0 * PI / 4.0) {
            a = -r;
            b = (phi - PI) * a / (PI / 4.0);
        } else {
            b = -r;
            a = -(phi - 3.0 * PI / 2.0) * b / (PI / 4.0);
        }
        return {Real(0.5 * (a + 1.0)), Real(0.5 * (b + 1.0))};
    }

    // The unit direction of the square point s about the frame's m (density cos / pi
    // over the square: the direction a Lambert surface of normal m sends light along).
    inline Vec3 square_direction(const Frame& f, Vec2 s) {
        const Vec2 d = square_to_disc(s);
        const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - d.x * d.x - d.y * d.y));
        return d.x * f.t1 + d.y * f.t2 + z * f.m;
    }

    // The index of the interval of [0, 1] cut into n that holds t: half-open, the last
    // closed.
    inline int interval_of(Real t, int n) {
        return std::clamp(static_cast<int>(std::floor(t * n)), 0, n - 1);
    }

    // --- A face's own squares (docs/implementation.md 3, 3.1): f.t1, f.t2 the unit
    // vectors of the face's two axes, f.m its outward normal. ---

    // The square (iu + K * iv) of a direction w through the face: the disc point
    // (w . t1, w . t2), whichever side of the face w goes to.
    inline int face_square_of(const Frame& f, Vec3 w, int K) {
        const Vec2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        return interval_of(s.x, K) + K * interval_of(s.y, K);
    }

    // The unit direction of the square point s: out of the cell (along +m) or into it.
    inline Vec3 face_square_direction(const Frame& f, Vec2 s, bool out) {
        const Vec2 d = square_to_disc(s);
        const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - d.x * d.x - d.y * d.y));
        return d.x * f.t1 + d.y * f.t2 + (out ? z : -z) * f.m;
    }

    // The square of the reverse of every direction of square k: k mirrored through the
    // centre.
    inline int reversed_square(int k, int K) {
        return (K - 1 - k % K) + K * (K - 1 - k / K);
    }

}  // namespace bolt
