#pragma once
#include "backend/read/read2.hpp"
#include "backend/pencil/realisations.hpp"
#include "backend/pencil/surfaces.hpp"
#include "raster.hpp"
#include <future>

namespace bolt::read2 {
    struct Device;
    struct Raster {
        bool lamp = false, first_map = true;
        std::vector<Flat> flat;
        Adjacency adjacency;
        std::vector<int> unlent;
        decltype(PencilMap::triangle_index) index;
        std::shared_ptr<Device> device;
        std::unique_ptr<PencilWork> reference_work = std::make_unique<PencilWork>();
        void prepare(const Carrier&, bool faces);
        PencilMap build(const Carrier&, const Pencil&, PencilCounts*, CameraRegions* = nullptr);
    };
    std::future<Raster> prepare_lamp(const Carrier&);
#ifdef BOLT_READ2_CUDA
    void device_prepare(Raster&);
    bool device_view(Raster&, const View&, const std::vector<char>&, Real, PencilHit*, PencilCell*, int*,
                     PencilCounts&);
#endif
}  // namespace bolt::read2
