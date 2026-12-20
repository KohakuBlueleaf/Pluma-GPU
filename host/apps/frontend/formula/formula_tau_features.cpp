// The features of the surfaces of a scene's triangles that tau's device law reads (docs: formula-tau-3): for each
// scene, how many triangles carry each, and the materials that hold them. Usage: formula_tau_features SCENE...
#include <cstdio>
#include <map>
#include <set>
#include <string>

#include "bolt/material/dielectric.hpp"
#include "bolt/scene/named_scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    for (int k = 1; k < argc; ++k) {
        const Scene scene = load_scene(argv[k], 480, 270);
        std::map<std::string, long> count;
        std::map<std::string, std::set<int>> materials;
        const auto add = [&](const char* what, int m) {
            ++count[what];
            materials[what].insert(m);
        };
        for (const Triangle& t : scene.triangles) {
            const Material& m = scene.materials[static_cast<std::size_t>(t.material)];
            add("triangles", t.material);
            if (m.base_texture >= 0)
                add("base texture", t.material);
            if (m.gltf && !(m.transmission > 0.0))
                add("metallic-roughness", t.material);
            if (m.gltf && m.transmission > 0.0 && is_smooth_dielectric(m))
                add("smooth glass", t.material);
            if (m.gltf && m.transmission > 0.0 && !is_smooth_dielectric(m))
                add("frosted dielectric", t.material);
            if (m.gltf && (m.attenuation.x != 0.0 || m.attenuation.y != 0.0 || m.attenuation.z != 0.0))
                add("attenuating glass", t.material);
            if (m.coat.present())
                add("clear coat", t.material);
            if (m.normal.present())
                add("normal map", t.material);
            if (m.opacity.partial())
                add("partly covered", t.material);
            if (m.mirror)
                add("mirror", t.material);
            if (t.smooth())
                add("smooth normals", t.material);
            if (m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0)
                add("emitting", t.material);
        }
        std::printf("%s: %zu materials, %zu textures, %zu media;", argv[k], scene.materials.size(),
                    scene.textures.size(), scene.media.size());
        for (const auto& [what, n] : count) {
            std::printf(" [%s: %ld triangles, %zu materials]", what.c_str(), n, materials[what].size());
        }
        std::printf("\n");
        for (const Texture& t : scene.textures) {
            (void)t;
        }
    }
    return 0;
}
