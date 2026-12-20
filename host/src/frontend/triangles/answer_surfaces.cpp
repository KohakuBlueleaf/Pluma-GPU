#include "bolt/core/gpu_fast.hpp"
// The immutable part of base_of / shading_normal_at / coat_of, local to one cell.
#include "surface_event.hpp"

#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "bolt/core/numerics.hpp"
#include "bolt/unified/answer_batch.hpp"

namespace bolt::detail {
    void export_answer_surfaces(const Scene& scene, const RegionContent& content, AnswerTables* tables) {
        const char* enabled = gpu_setting("BOLT_ANSWER_PIECES");
        if (!tables->covered || enabled == nullptr || std::strcmp(enabled, "1") != 0) {
            return;
        }
        auto out = std::make_shared<AnswerSurfaceTables>();
        const Numerics& n = numerics();
        out->params = {content.origin(), n.shading_bend_cosine, n.shading_raise_fraction, n.shading_raise_height};

        // A texture shared by colour and linear channels is stored only once. Filtering and sRGB decoding
        // are chosen by the reader of the channel, not by the image.
        std::unordered_map<int, int> textures, triangles;
        const auto texture = [&](int index) {
            if (index < 0) {
                return -1;
            }
            const auto [it, added] = textures.emplace(index, static_cast<int>(out->textures.size()));
            if (added) {
                const Texture& t = scene.textures[static_cast<std::size_t>(index)];
                const Image& im = t.image;
                out->textures.push_back(
                    {out->bytes.size(), im.width, im.height, im.channels, t.wrap_u, t.wrap_v, t.nearest});
                out->bytes.insert(out->bytes.end(), im.bytes.begin(), im.bytes.end());
            }
            return it->second;
        };
        out->pieces.reserve(content.pieces().size());
        for (const Piece& pc : content.pieces()) {
            const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
            const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
            const Material& own = scene.materials[static_cast<std::size_t>(t.material)];
            auto& p = out->pieces.emplace_back();
            p.two_sided = t.two_sided;
            p.rho = m.rho;
            p.gltf = m.gltf;
            p.mirror = m.mirror;
            p.metallic = m.metallic;
            p.roughness = m.roughness;
            p.ior = m.ior;
            // The formula samples the parent's base colour. base_of does so only if the piece's
            // material requests a texture, otherwise it returns that material's own constant.
            p.textured = m.base_texture >= 0;
            p.base_texture = texture(own.base_texture);
            p.normal_texture = texture(m.normal.texture);
            p.normal_scale = m.normal.scale;
            p.coated = m.coat.present();
            if (p.coated) {
                p.coat_factor = m.coat.factor;
                p.coat_roughness = m.coat.roughness;
                p.factor_texture = texture(m.coat.factor_texture);
                p.roughness_texture = texture(m.coat.roughness_texture);
            }
            if (p.base_texture < 0 && !t.smooth() && p.normal_texture < 0 && p.factor_texture < 0 &&
                p.roughness_texture < 0) {
                continue;
            }
            const auto [it, added] = triangles.emplace(pc.triangle, static_cast<int>(out->triangles.size()));
            p.triangle = it->second;
            if (added) {
                auto& parent = out->triangles.emplace_back();
                parent.smooth = t.smooth();
                for (int k = 0; k < 3; ++k) {
                    parent.p[k] = t.p[k];
                    parent.uv[k] = t.uv[k];
                    parent.normal[k] = t.normal[k];
                    parent.tangent[k] = t.tangent[k];
                    parent.tangent_w[k] = t.tangent_w[k];
                }
            }
        }
        if (!out->textures.empty()) {
            for (int i = 0; i < 256; ++i) {
                out->srgb.push_back(srgb_to_linear(i));
            }
        }
        tables->surface = std::move(out);
    }
}  // namespace bolt::detail
