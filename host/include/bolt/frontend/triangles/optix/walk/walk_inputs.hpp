// What the device walks read of the scene, made once before the runs (as the structures are): each cell's region
// (its faces, its pieces with their triangles' corners, normals and texture coordinates where a point reads them, its
// in-face pieces and their grids), its entry pieces' polygons and groups, their locator, its faces as the starting
// lines read them, the in-entries' numbering over the cells, the scene's materials, textures and the GGX lobe's
// tables, in one block of the device's memory. Every run of device_walks or device_fields over the same cells, in the
// same order, reads it, and nothing else of the host's: the starting lines are planned and drawn on the device.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"

namespace bolt {

    namespace device_walk {
        struct ResidentInputs;
    }

    class WalkInputs {
    public:
        // The inputs of `cells` (their regions, geometries and entries, read now; their lines are not read), copied
        // to the device. Throws std::invalid_argument for a region device_walk_refusal refuses.
        explicit WalkInputs(const std::vector<DeviceWalkCell>& cells);
        ~WalkInputs();
        WalkInputs(const WalkInputs&) = delete;
        WalkInputs& operator=(const WalkInputs&) = delete;

        // The cells made; the device's memory held, in bytes; the time taken, in milliseconds of the host's clock.
        std::size_t cells() const;
        std::size_t bytes() const;
        Real setup_ms() const;
        // The arrays on the device and their places (private to frontend/triangles/optix).
        const device_walk::ResidentInputs& arrays() const;

    private:
        std::unique_ptr<device_walk::ResidentInputs> impl_;
    };

}  // namespace bolt
