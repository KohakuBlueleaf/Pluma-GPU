// A scene's triangles on the NVIDIA GPU (CUDA), sent up once and read by every step of the ownership that runs
// there (plane groups, cut, surfaces given twice). Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <memory>

#include "bolt/scene/types.hpp"

namespace bolt {

    namespace device_own {
        class SceneMarks;
    }

    class DeviceTriangles {
    public:
        // In the device's memory: each triangle's three corners (3 Real each), and 1 where it is two-sided (an int a
        // triangle). `size`: the scene's largest |coordinate|.
        struct View {
            const void* corners;
            const void* two_sided;
            int count;
            Real size;
        };
        DeviceTriangles();
        ~DeviceTriangles();
        // The triangles of `scene`, packed and sent up by the first call (any thread; the later ones wait and share
        // them), which leaves a thread making their marks. One object holds one scene.
        View of(const Scene& scene);

        // The triangles' plane numbers (plane_groups), an int a triangle in the device's memory: the grouping
        // takes their room, fills it and says how many planes there are; null before that.
        void* plane_room();
        void planes_made(int planes);
        const void* planes() const;
        int plane_count() const;

        // The triangles' marks (optix/own/kept_pieces.hpp), after `of`, waited for: for the cut; then for the
        // sections, the last to read them, which take them: null after that.
        std::shared_ptr<device_own::SceneMarks> marks() const;
        std::shared_ptr<const device_own::SceneMarks> take_marks();

    private:
        struct Held;
        std::unique_ptr<Held> held_;
    };

}  // namespace bolt
