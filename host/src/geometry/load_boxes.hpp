#pragma once
#include "bolt/core/numerics.hpp"
#include "bolt/scene/types.hpp"
#include <algorithm>
#include <limits>
#include <cstdint>

namespace bolt::load {
    struct Interior {
        int owner = -1;
        std::uint64_t possible = 0;
    };
    // Only certify strict interiors. If even one other expanded box touches
    // the triangle, keep the full clip including all two-sided and gap tests.
    template <class Planes> std::vector<Interior> interiors(const Scene& s, const Planes& planes) {
        if (s.regions.empty() || s.regions.size() > 64 || s.triangles.size() < 256 || numerics().owned_sliver >= 1)
            return {};
        struct Box {
            Vec3 lo, hi;
        };
        std::vector<Box> boxes;
        const Real size = planes.front().front().size;
        // Allow for the canonical plane offset and rounding of the six
        // successive clips. Restrict to axis-aligned boxes and canonical normals.
        const Real pad = size * (4 * numerics().owner_face_plane + 128 * std::numeric_limits<Real>::epsilon());
        for (std::size_t j = 0; j < s.regions.size(); ++j) {
            const auto& r = s.regions[j];
            if (!r.is_box())
                return {};
            for (int a = 0; a < 3; ++a) {
                if (r.half[a] <= pad)
                    return {};
                for (int b = 0; b < 3; ++b) {
                    if (r.axis[a][b] != Real(a == b))
                        return {};
                }
                for (int f : {2 * a, 2 * a + 1}) {
                    const auto& p = planes[j][f];
                    if (std::abs(p.normal[a]) != 1 || p.normal[(a + 1) % 3] != 0 || p.normal[(a + 2) % 3] != 0)
                        return {};
                }
            }
            boxes.push_back({r.centre - r.half, r.centre + r.half});
        }
        std::vector<Interior> result(s.triangles.size());
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto& p = s.triangles[i].p;
            Vec3 lo{}, hi{};
            auto interval = [&](int a, Real& l, Real& h) {
                l = std::min({p[0][a], p[1][a], p[2][a]}) - pad;
                h = std::max({p[0][a], p[1][a], p[2][a]}) + pad;
            };
            interval(0, lo.x, hi.x);
            interval(1, lo.y, hi.y);
            interval(2, lo.z, hi.z);
            auto& slot = result[i];
            for (std::size_t j = 0; j < boxes.size(); ++j) {
                const auto& [l, h] = boxes[j];
                if (hi.x < l.x || lo.x > h.x || hi.y < l.y || lo.y > h.y || hi.z < l.z || lo.z > h.z)
                    continue;
                slot.possible |= std::uint64_t(1) << j;
                if (slot.owner >= 0 || lo.x <= l.x || hi.x >= h.x || lo.y <= l.y || hi.y >= h.y || lo.z <= l.z ||
                    hi.z >= h.z) {
                    continue;
                }
                slot.owner = static_cast<int>(j);
            }
            if (slot.possible & (slot.possible - 1))
                slot.owner = -1;
        }
        return result;
    }
}  // namespace bolt::load
