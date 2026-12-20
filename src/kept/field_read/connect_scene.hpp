#pragma once

#include <memory>
#include "src/kept/relation/geometry.hpp"
#include "connect_types.hpp"

namespace bolt {
    class Carrier;
}

namespace bolt::read_connect {
    struct CellLimits {
        Real tolerance;  // endpoint plane exclusion
        Real inside;     // strict interior margin
    };

    struct SceneView {
        kept_gpu::Geometry g;
        const CellLimits* limits;
        int count;
    };

    struct Scene {
        kept_gpu::Storage storage{};
        std::vector<CellLimits> limits;
        explicit Scene(const Carrier& carrier);
        SceneView view() const { return {storage.view(), limits.data(), static_cast<int>(limits.size())}; }
    };

    struct Device {
        virtual ~Device() = default;
        virtual bool run(Records& records, unsigned char* flags) = 0;
        long long bytes = 0;
    };
    std::unique_ptr<Device> upload(const Scene& scene);
}  // namespace bolt::read_connect
