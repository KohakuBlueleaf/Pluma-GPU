#pragma once
#include "bolt/core/colour.hpp"
#include "bolt/core/keyed.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace bolt::read2 {
    using Triangle3 = std::array<Vec3, 3>;
    BOLT_HOST_DEVICE inline bool normal_mass(Real x) {
#ifdef __CUDA_ARCH__
        return x >= std::numeric_limits<Real>::min() && x <= std::numeric_limits<Real>::max();
#else
        return std::isnormal(x);
#endif
    }
    struct AreaPoint {
        Vec3 delta;
        Real relative_pdf;  // area density times triangle area
    };

    // A full-support base for the two integrand candidates. In reciprocal-distance
    // barycentrics the solid angle Jacobian is proportional to 1/|sum u_i t_i|^3,
    // t_i the unit vertex directions. Split across the most opposed pair when
    // its dot product is negative to avoid cancellation along that edge.
    struct AreaBase {
        struct Piece {
            Triangle3 direction;
            Vec3 inverse;
            Real mass;
        };
        Piece pieces[3];
        int count = 0;
        Real total = 0;
    };

    BOLT_HOST_DEVICE inline AreaBase area_base(const Triangle3& v) {
        AreaBase base{};
        Real low = 0;
        int a = 0, b = 1;
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const Real product = length(v[i]) * length(v[j]);
            if (!(product > 0)) {
                return {};
            }
            const Real cosine = dot(v[i], v[j]) / product;
            if (cosine < low) {
                low = cosine;
                a = i;
                b = j;
            }
        }
        const int c = 3 - a - b;
        const auto add = [&](Vec3 p, Vec3 q, Vec3 r, Real fraction) {
            const Vec3 distances{length(p), length(q), length(r)};
            if (!(distances.x > 0 && distances.y > 0 && distances.z > 0)) {
                return false;
            }
            const Vec3 inv{1 / distances.x, 1 / distances.y, 1 / distances.z};
            const Real lo = std::min(inv.x, std::min(inv.y, inv.z)), hi = std::max(inv.x, std::max(inv.y, inv.z));
            if (!(normal_mass(lo * lo * lo) && normal_mass(hi * hi * hi))) {
                return false;
            }
            const Real mass = fraction * inv.x * inv.y * inv.z;
            base.total += mass;
            base.pieces[base.count++] = {{inv.x * p, inv.y * q, inv.z * r}, inv, mass};
            return normal_mass(mass) && std::isfinite(base.total);
        };
        if (low < 0) {
            const Vec3 axis = v[b] - v[a];
            if (dot(axis, v[c]) < 0) {
                const int old = a;
                a = b;
                b = old;
            }
            const Real x = dot(axis, v[a]), y = dot(axis, v[b]), z = dot(axis, v[c]);
            const Real u = x / (x - y), w = x / (x - z);
            if (!(u > 0 && u < 1 && w > 0 && (w < 1 || z == 0))) {
                return {};
            }
            const Vec3 p = (1 - u) * v[a] + u * v[b], q = (1 - w) * v[a] + w * v[c];
            if (!add(v[a], p, q, u * w) || !add(p, v[b], v[c], 1 - u) || (w < 1 && !add(p, v[c], q, u * (1 - w)))) {
                return {};
            }
        } else if (!add(v[a], v[b], v[c], 1)) {
            return {};
        }
        // Fall back before drawing if a piece takes less than one ulp at unit mass.
        for (int j = 0; j < base.count; ++j) {
            if (base.pieces[j].mass / base.total < std::numeric_limits<Real>::epsilon()) {
                return {};
            }
        }
        return base;
    }

    BOLT_HOST_DEVICE inline AreaPoint area_point(const Triangle3& v, const AreaBase& base, Real pick, Real u, Real t) {
        const Real r = std::sqrt(u);
        const Vec3 b{1 - r, r * (1 - t), r * t};
        if (!base.count) {
            return {b.x * v[0] + b.y * v[1] + b.z * v[2], 1};
        }
        pick *= base.total;
        int j = 0;
        while (j + 1 < base.count && pick >= base.pieces[j].mass) {
            pick -= base.pieces[j++].mass;
        }
        const auto& p = base.pieces[j];
        const Vec3 z = b.x * p.direction[0] + b.y * p.direction[1] + b.z * p.direction[2];
        const Real d = dot(b, p.inverse);
        // Relative area Jacobian on the piece: prod(inv_i)/d^3. Its mass
        // includes both prod(inv_i) and the fraction of the triangle.
        return {(1 / d) * z, d * d * d / base.total};
    }
}  // namespace bolt::read2

namespace bolt::read2 {
    // libstdc++'s three-argument hypot uses a scaled sum of squares.
    BOLT_HOST_DEVICE inline Real score_rgb(Colour c) {
        const Real a = std::max(std::abs(c.x), std::max(std::abs(c.y), std::abs(c.z)));
        if (!a)
            return 0;
        const Vec3 z{c.x / a, c.y / a, c.z / a};
        return a * std::sqrt(dot(z, z));
    }

    template <class P, class Kernel> BOLT_HOST_DEVICE inline bool sample_bin(P& p, Kernel kernel) {
        // On input the two targets and first value are the three vertices.
        const Triangle3 v{p.target[0] - p.origin, p.target[1] - p.origin, p.value[0] - p.origin};
        const Colour strength = p.value[1];
        const auto base = area_base(v);
        for (int i = 0; i < 2; ++i) {
            const auto at = 0x4152454100ULL + 3 * i;
            const auto draw = area_point(v, base, keyed_uniform(p.seed, p.source, p.bin, at),
                                         keyed_uniform(p.seed, p.source, p.bin, at + 1),
                                         keyed_uniform(p.seed, p.source, p.bin, at + 2));
            p.target[i] = p.origin + draw.delta;
            const Vec3 d = p.target[i] - p.origin;
            const Real r2 = dot(d, d);
            p.value[i] = {};
            if (!(r2 > 0))
                continue;
            const Real cosine = -dot(p.axis, (1 / std::sqrt(r2)) * d);
            if (cosine > 0)
                p.value[i] = (cosine / r2 / draw.relative_pdf) * strength * kernel(p.target[i]);
        }
        const Real a = score_rgb(p.value[0]), b = score_rgb(p.value[1]);
        if (!a && !b)
            return false;
        p.small = a < b ? 0 : 1;
        const Real ratio = std::min(a, b) / std::max(a, b);
        constexpr Real step = std::numeric_limits<Real>::epsilon() / 2;
        p.probability = std::ceil((ratio / (1 + ratio)) / step) * step;
        return true;
    }
}  // namespace bolt::read2
