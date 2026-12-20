// The GGX microfacet's parts (docs/implementation.md 13.1), shared by the laws of the
// glTF model: alpha, the distribution of normals, Smith's masking, the visibility, the
// normals visible from a direction (Heitz 2018) and the change of frame.
#pragma once

#include "bolt/core/trig_real.hpp"
#include <algorithm>
#include <cmath>

#include "bolt/core/frame.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/core/vec.hpp"

namespace bolt::ggx {

    inline Real alpha_of(Real roughness) {
        return std::max(roughness * roughness, numerics().rough_alpha_min);
    }

    // GGX's distribution of normals at the unit half vector h of the normal n:
    // alpha^2 / (pi q^2) with q = (n.h)^2 (alpha^2 - 1) + 1 = alpha^2 (n.h)^2 + s^2, s^2 the
    // squared length of the part of h perpendicular to n. The perpendicular part is taken
    // from the vector (h - (n.h) n), never as 1 - (n.h)^2: a lobe narrower than the
    // type's step of 1 - c^2 (alpha below about 0.01 in single precision) has q made of
    // that difference, which cancels near n.h = 1. One form for both types.
    inline Real ggx_d(Vec3 n, Vec3 h, Real a2) {
        const Real c = std::max<Real>(0.0, dot(n, h));
        const Vec3 p = h - c * n;
        const Real q = a2 * c * c + dot(p, p);
        return a2 / (PI * q * q);
    }

    // Smith's masking of one direction of cosine c.
    inline Real smith_g1(Real c, Real a2) {
        return 2.0 * c / (c + std::sqrt(a2 + (1.0 - a2) * c * c));
    }

    // Smith's Lambda of one direction of cosine c > 0.
    inline Real smith_lambda(Real c, Real a2) {
        return (std::sqrt(a2 + (1.0 - a2) * c * c) - c) / (2.0 * c);
    }

    // The height-correlated Smith visibility, 1 / (4 cos_o cos_i) included.
    inline Real smith_v(Real co, Real ci, Real a2) {
        const Real a = ci * std::sqrt(co * co * (1.0 - a2) + a2);
        const Real b = co * std::sqrt(ci * ci * (1.0 - a2) + a2);
        return 0.5 / (a + b);
    }

    inline Vec3 to_world(const Frame& f, Vec3 v) {
        return v.x * f.t1 + v.y * f.t2 + v.z * f.m;
    }

    inline Vec3 to_local(const Frame& f, Vec3 v) {
        return {dot(v, f.t1), dot(v, f.t2), dot(v, f.m)};
    }

    // A normal drawn from GGX's distribution of those visible from v (a unit
    // vector of the local frame, v.z >= 0) at the square point u (Heitz 2018).
    inline Vec3 visible_normal(Real alpha, Vec3 v, Vec2 u) {
        const Vec3 vh = normalize(Vec3{alpha * v.x, alpha * v.y, v.z});
        const Real len2 = vh.x * vh.x + vh.y * vh.y;
        const Vec3 a = len2 > 0.0 ? (1.0 / std::sqrt(len2)) * Vec3{-vh.y, vh.x, 0.0} : Vec3{1.0, 0.0, 0.0};
        const Vec3 b = cross(vh, a);
        const Real r = std::sqrt(u.x), phi = 2.0 * PI * u.y;
        Real sine_phi, cosine_phi;
        sin_cos_of(phi, &sine_phi, &cosine_phi);
        const Real t1 = r * cosine_phi;
        const Real s = 0.5 * (1.0 + vh.z);
        const Real t2 = (1.0 - s) * std::sqrt(std::max<Real>(0.0, 1.0 - t1 * t1)) + s * r * sine_phi;
        const Vec3 nh = t1 * a + t2 * b + std::sqrt(std::max<Real>(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
        return normalize(Vec3{alpha * nh.x, alpha * nh.y, std::max<Real>(0.0, nh.z)});
    }

}  // namespace bolt::ggx
