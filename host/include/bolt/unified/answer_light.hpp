#pragma once
#include "bolt/core/vec.hpp"
#include "answer_fog.hpp"
#include <algorithm>
#include <vector>

namespace bolt::answer_detail {
    // Optional placement data for private LIGHT sources. The ordinary
    // answer view carries 2D entry polygons, not these 3D fragment fans.
    struct Mask {
        Real factor = 0, cutoff = 0;
    };
    struct Glass {
        Real ior = 0;
        Vec3 sigma{};
    };
    struct Support : FogExport {
        bool extended = false;
        Glass glass;
        Mask mask;
        struct Fragment {
            int first, last, piece;
            Real area;
        };
        struct Patch {
            int first, last, side;
            Real area;
        };
        std::vector<Fragment> fragments;
        std::vector<Vec3> points;
        std::vector<int> leaving;
        std::vector<Patch> patches;

        // The extra LIGHT laws require one homogeneous material. An alpha
        // shell also needs a single RGBA texture and flat face triangles.
        template <class Scene, class Pieces>
        void classify(const Scene& scene, const Pieces& pcs, bool smooth_glass, bool diffuse) {
            const auto material = pcs.front().material;
            const auto& m = scene.materials[material];
            const auto& opacity = m.opacity;
            // Constant, purely absorbing two-sided sheets need just
            // the exact straight branch. No directional draw or diffuse row.
            if (extended && diffuse && !m.coat.present() && !m.normal.present() && m.base_texture < 0 && !m.rho.x &&
                !m.rho.y && !m.rho.z && opacity.mode == decltype(opacity.mode)::BLEND && opacity.texture < 0 &&
                opacity.factor > 0 && opacity.factor < 1 &&
                std::all_of(
                    pcs.begin(), pcs.end(),
                    [&](const auto& pc) {
                        const auto& tri = scene.triangles[pc.triangle];
                        return pc.material == material && pc.face < 0 && tri.material == material && tri.two_sided &&
                               !tri.smooth();
                    }))
                fog.sheet = opacity.factor;
            if (smooth_glass && !opacity.partial() &&
                std::all_of(pcs.begin(), pcs.end(), [&](const auto& pc) { return pc.material == material; }))
                glass = {m.ior, m.attenuation};
            // A flat two-sided mask on one interior plane may skip holes
            // directly to the exit. Restrict this law to diffuse cards.
            if (extended && diffuse && !m.coat.present() && !m.normal.present() &&
                opacity.mode == decltype(opacity.mode)::MASK && opacity.texture >= 0 &&
                opacity.texture == m.base_texture && scene.textures[opacity.texture].image.channels == 4 &&
                opacity.factor > 0 && std::all_of(pcs.begin(), pcs.end(), [&](const auto& pc) {
                    const auto& tri = scene.triangles[pc.triangle];
                    return pc.material == material && pc.face < 0 && pc.plane == pcs.front().plane && pc.two_sided &&
                           tri.material == material && !tri.smooth();
                }))
                mask = {opacity.factor, opacity.cutoff};
            if (diffuse && !m.coat.present() && !m.normal.present() && opacity.mode == decltype(opacity.mode)::MASK &&
                opacity.texture >= 0 && opacity.texture == m.base_texture &&
                scene.textures[opacity.texture].image.channels == 4 && opacity.factor > 0 &&
                std::all_of(pcs.begin(), pcs.end(), [&](const auto& pc) {
                    const auto& tri = scene.triangles[pc.triangle];
                    return pc.material == material && pc.face >= 0 && tri.material == pc.material && !tri.smooth();
                }))
                mask = {opacity.factor, opacity.cutoff};
        }
        void release_fragments() {
            Support empty;
            static_cast<FogExport&>(empty) = std::move(static_cast<FogExport&>(*this));
            empty.glass = glass;
            empty.mask = mask;
            *this = std::move(empty);
        }

        template <class PatchSet> void capture(const PatchSet& p) {
            leaving.resize(p.leaving_count());
            for (int i = 0; i < p.leaving_count(); ++i)
                leaving[i] = p.patch_of_leaving(i);
            for (const auto& patch : p.patches()) {
                Patch out{int(fragments.size()), 0, patch.side, 0};
                for (int index : patch.fragments) {
                    const auto& f = p.fragments()[index];
                    int first = int(points.size());
                    points.insert(points.end(), f.poly.begin(), f.poly.end());
                    fragments.push_back({first, int(points.size()), f.piece, f.area});
                    out.area += f.area;
                }
                out.last = int(fragments.size());
                patches.push_back(out);
            }
        }
    };

    // During this private export the LIGHT transport walk can ignore
    // the optional emitted value of a surface event.
    inline thread_local Support* light_export = nullptr;
    struct LightExport {
        Support* saved;
        explicit LightExport(Support& s) : saved(light_export) { light_export = &s; }
        ~LightExport() { light_export = saved; }
        LightExport(const LightExport&) = delete;
        LightExport& operator=(const LightExport&) = delete;
    };
}  // namespace bolt::answer_detail
