#pragma once

#include "src/kept/relation/geometry.hpp"
#include <memory>
#include <functional>
#include <unordered_map>

namespace bolt::channel_gpu {
    struct Bounds {
        Vec3 lo, hi;
    };
    struct Cone {
        Bounds coarse, hull, fine[16];
    };
    struct Piece {
        Vec3 origin, x, y, z;
        int cell, first, end;
        Real extent;
    };
    struct Twin {
        int entry, count, face;
    };
    struct Task {
        int piece, cone, entry;
    };
    struct Range {
        int start, count, cone, entry;
    };
    struct Input {
        std::unordered_map<const void*, const void*> pinned;
        std::vector<Range> ranges;
        int plan = 0, count = 0;
        kept_gpu::Storage geometry;
        std::vector<Vec3> vertices, points;
        std::vector<Cone> cones;
        std::vector<Piece> pieces;
        std::vector<Task> tasks;
        std::vector<Twin> twins;
        int entries;
    };
    struct Device {
        std::shared_ptr<void> owner;
        kept_gpu::Geometry view{};
        int ordinal;
        void validate() const;
    };
    std::shared_ptr<Device> build(const Input& input, bool custom, const std::function<void()>& submitted);
    void verify(const Device& device, const std::vector<kept_gpu::Bundle>& bundles, const std::vector<int>& listed);
}  // namespace bolt::channel_gpu
