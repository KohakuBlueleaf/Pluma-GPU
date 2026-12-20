#ifdef BOLT_CUDA_READ
#include "src/kept/field_read/connect_scene.hpp"

#include <algorithm>
#include <limits>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/core/numerics.hpp"
#include "walks.hpp"

namespace bolt::read_connect {

    Scene::Scene(const Carrier& carrier) : storage(gpu_read::walk_geometry(carrier)) {
        // Share the walk's exact face lists and existing triangle BVHs.
        // Transmittance also needs the endpoint and strict interior margins.
        for (int i = 0; i < carrier.count(); ++i) {
            const auto& cell = carrier.cell(i);
            auto& c = storage.cells[i];
            const int end =
                i + 1 < carrier.count() ? storage.cells[i + 1].piece : static_cast<int>(storage.pieces.size());
            const Real tol = c.piece == end ? 0 : storage.pieces[c.piece].plane_tolerance;
            c.lends = c.lends && cell.rays.transmit && cell.abilities.has(Ability::PASSES_UNCHANGED) && tol >= 0;

            constexpr Real inf = std::numeric_limits<Real>::infinity();
            Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
            for (const auto& f : cell.geometry.faces) {
                for (Vec2 uv : f.polygon) {
                    const Vec3 p = cell.placement.to_world(f.point(uv));
                    lo = {std::min(p.x, lo.x), std::min(p.y, lo.y), std::min(p.z, lo.z)};
                    hi = {std::max(p.x, hi.x), std::max(p.y, hi.y), std::max(p.z, hi.z)};
                }
            }
            const Vec3 extent = hi - lo;
            const Real scale = Real(0.5) * std::max({extent.x, extent.y, extent.z});
            limits.push_back({tol, numerics().camera_inside * scale});
        }
    }
}  // namespace bolt::read_connect
#endif
