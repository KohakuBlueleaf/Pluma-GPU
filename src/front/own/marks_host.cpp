// What the kept pieces take of their triangles and materials, made by the threads here and sent to the device
// (SceneMarks, kept_pieces.hpp).
#include <algorithm>

#include "../walk/resident_inputs.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "kept_pieces.hpp"

namespace bolt::device_own {

    using device_walk::check;

    SceneMarks::SceneMarks(const Scene& scene) : triangle_(held_.stream), material_(held_.stream) {
        const std::size_t material_count = scene.materials.size();
        std::vector<MaterialMarks> materials;
        for (std::size_t i = 0; i < material_count; ++i) {
            const Material& m = scene.materials[i];
            const int partial = partly_covered(m);
            materials.push_back({(met_from_both_sides(m) ? device_walk::TWO_SIDED : 0) |
                                     (partial != 0 ? device_walk::PARTIAL : 0) | (partial == 2 ? device_walk::FINE : 0),
                                 m.emitted.x != 0.0f || m.emitted.y != 0.0f || m.emitted.z != 0.0f ? 1 : 0,
                                 material_content_hash(m, static_cast<int>(i))});
            reads_.push_back(device_walk::reads_parent(m) ? 1 : 0);
        }
        triangle_.allocate(scene.triangles.size() * sizeof(TriangleMarks));
        material_.allocate(material_count * sizeof(MaterialMarks));
        check(cudaMemcpyAsync(material_.data, materials.data(), material_count * sizeof(MaterialMarks),
                              cudaMemcpyHostToDevice, held_.stream),
              "the materials' marks up");
        held_.wait();
    }

    int SceneMarks::mark(const Scene& scene, std::size_t first, std::size_t last, TriangleMarks* to,
                         std::vector<int>& needed) const {
        int most = 0;
        for (std::size_t i = first; i < last; ++i) {
            const Triangle& t = scene.triangles[i];
            const bool parent = reads_[static_cast<std::size_t>(t.material)] != 0 || t.smooth();
            *to++ = {t.material, t.mesh, parent ? static_cast<int>(needed.size()) : -1, triangle_content_hash(t)};
            if (parent) {
                needed.push_back(static_cast<int>(i));
            }
            most = std::max(most, t.mesh + 1);
        }
        return most;
    }

}  // namespace bolt::device_own
