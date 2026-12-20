#pragma once
#include "resident.hpp"

namespace bolt::resident {
    __device__ inline bool glass_volume(const answer_detail::Glass& glass, Real distance, Colour& volume) {
        bool retry = false;
        auto attenuate = [&](Real sigma) {
            // glibc/Arm expf reduces in 32 steps per octave. Direct double
            // exp rounded to float differs on about one in 2800 inputs.
            const Real power = -sigma * distance;
            if (power < -88 || power > 0) {
                retry = true;
                return Real(0);
            }
            const double z = double(power) * (double(0x1.71547652b82fep+0L) * 32);
            const double k = nearbyint(z), r = z - k;
            const double h = (double(0x1.c6af84b912394p-5L) / 32768) * r + (double(0x1.ebfce50fac4f3p-3L) / 1024);
            const double a = (double(0x1.62e42ff0c52d6p-1L) / 32) * r + 1;
            const double x = (h * (r * r) + a) * exp2(k / 32);
            const float v = float(x);
            retry |= fabs(x - double(v)) >= double(0.499999L) * (nextafterf(v, INFINITY) - v);
            return v;
        };
        volume = {attenuate(glass.sigma.x), attenuate(glass.sigma.y), attenuate(glass.sigma.z)};
        return !retry;
    }
    // Smooth dielectric, LIGHT transport. Keep the two independently rounded
    // tests for total reflection used by dielectric_interface and Fresnel.
    __device__ inline bool split_glass(const answer_detail::Glass& glass, const AnswerSurfaceInputs& s, Vec3 geometric,
                                       bool inside, Real distance, law::Draw (&out)[2]) {
        const Real ni = inside ? glass.ior : 1, nt = inside ? 1 : glass.ior;
        const Vec3 d = s.along, n = s.law.m;
        const Real c = -dot(d, n);
        out[0].direction = d + (2 * c) * n;
        Real eta = nt / ni, sin2 = (1 - c * c) / (eta * eta);
        Real f = 1;
        if (sin2 <= 1) {
            const Real ct = sqrtf(1 - sin2);
            out[1].direction = normalize((1 / eta) * d + (c / eta - ct) * n);
            const Real st2 = (1 - c * c) * (ni * ni) / (nt * nt);
            if (st2 <= 1) {
                const Real co = sqrtf(1 - st2);
                const Real rs = (ni * c - nt * co) / (ni * c + nt * co);
                const Real rp = (nt * c - ni * co) / (nt * c + ni * co);
                f = 0.5f * (rs * rs + rp * rp);
            }
        }
        Colour volume{1, 1, 1};
        if (inside) {
            if (!glass_volume(glass, distance, volume))
                return false;
        }
        out[0].weight = f * volume;
        out[1].weight = ((1 - f) * Colour{sqrtf(s.rho.x), sqrtf(s.rho.y), sqrtf(s.rho.z)}) * volume;
        if (s.shaded)
            for (auto& q : out)
                if ((dot(q.direction, geometric) > 0) != (dot(q.direction, n) > 0))
                    q.weight = {};
        return true;
    }
}  // namespace bolt::resident
