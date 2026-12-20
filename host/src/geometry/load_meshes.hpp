#pragma once
#include "load_options.hpp"
#include "bolt/geometry/slice.hpp"
#include "bolt/core/numerics.hpp"
#include <algorithm>
#include <limits>

namespace bolt::load {
    // Complex kit scenes append each mesh in one run. Keep views of the
    // runs until a region actually needs the mesh for a plane section.
    class Meshes {
        struct Run {
            int mesh;
            const Triangle* begin;
            const Triangle* end;
            Vec3 lo, hi;
        };
        std::vector<Run> runs;
        MeshIndex full;
        bool fast = false;

    public:
        explicit Meshes(const Scene& scene) {
            const auto& ts = scene.triangles;
            fast = enabled() && ts.size() >= 256;
            for (const auto& r : scene.regions) {
                if (!r.is_box())
                    fast = false;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        if (r.axis[i][j] != Real(i == j))
                            fast = false;
            }
            if (fast) {
                for (std::size_t i = 0; i < ts.size();) {
                    const auto first = i;
                    const int m = ts[i].mesh;
                    while (i < ts.size() && ts[i].mesh == m)
                        ++i;
                    if (m < 0)
                        continue;
                    if (!runs.empty() && runs.back().mesh >= m) {
                        fast = false;
                        break;
                    }
                    Vec3 l = ts[first].p[0], h = l;
                    for (auto j = first; j < i; ++j)
                        for (Vec3 p : ts[j].p) {
                            l = {std::min(l.x, p.x), std::min(l.y, p.y), std::min(l.z, p.z)};
                            h = {std::max(h.x, p.x), std::max(h.y, p.y), std::max(h.z, p.z)};
                        }
                    Real w = numerics().mesh_box_pad * std::max({h.x - l.x, h.y - l.y, h.z - l.z});
                    runs.push_back({m, ts.data() + first, ts.data() + i, l - Vec3{w, w, w}, h + Vec3{w, w, w}});
                }
            }
            if (!fast || checking())
                full = mesh_index(ts);
        }
        const MeshIndex& select(const Region& r, bool use_fast, MeshIndex& out) const {
            if (!fast || !use_fast)
                return full;
            const Vec3 lo = r.centre - r.half, hi = r.centre + r.half;
            const Real extent = 2 * std::max({r.half.x, r.half.y, r.half.z});
            for (const auto& run : runs) {
                const Vec3 l = run.lo, h = run.hi;
                const Real size =
                    std::max({extent, std::abs(r.centre.x), std::abs(r.centre.y), std::abs(r.centre.z), std::abs(l.x),
                              std::abs(l.y), std::abs(l.z), std::abs(h.x), std::abs(h.y), std::abs(h.z)});
                const Real margin =
                    128 * std::numeric_limits<Real>::epsilon() * size + extent * numerics().slice_on_plane;
                // No face can intersect a mesh wholly outside the box, or
                // strictly inside all six planes. Include tolerance contacts.
                if (h.x + margin < lo.x || h.y + margin < lo.y || h.z + margin < lo.z || l.x - margin > hi.x ||
                    l.y - margin > hi.y || l.z - margin > hi.z)
                    continue;
                if (l.x - margin > lo.x && l.y - margin > lo.y && l.z - margin > lo.z && h.x + margin < hi.x &&
                    h.y + margin < hi.y && h.z + margin < hi.z)
                    continue;
                out.meshes.push_back(run.mesh);
                out.triangles.emplace_back(run.begin, run.end);
                out.lo.push_back(l);
                out.hi.push_back(h);
            }
            return out;
        }
    };
}  // namespace bolt::load
