#pragma once
#include "bolt/core/vec.hpp"
#include <cstdint>
#include <vector>

namespace bolt::answer_detail {
    struct FogBox {
        std::uint64_t signs;
        Vec3 centroid;
        int leaving;
    };
    struct Fog {
        Real sigma = 0;
        Vec3 albedo{};
        int planes = 0, first = 0, count = 0;
        bool solid = false, single_body = false;
        Real sheet = 0;
    };
    // Only the kept LIGHT export requests these rows. Other consumers
    // retain the base triangle contract for unsupported media.
    struct FogExport {
        Fog fog;
        std::vector<FogBox> boxes;

        template <class Patches> bool capture_fog(const Patches& p, int planes, bool solid) {
            if (p.medium_g() != 0 || !(p.sigma() > 0) || planes > 64)
                return false;
            const auto& keys = p.box_keys();
            const int first = int(p.patches().size() - keys.size());
            for (int b = 0; b < int(keys.size()); ++b) {
                const auto& box = p.patches()[first + b];
                if (!box.box || !box.uniform || int(keys[b].size()) != planes)
                    return false;
                std::uint64_t mask = 0;
                for (int k = 0; k < planes; ++k)
                    mask |= std::uint64_t(keys[b][k] != 0) << k;
                boxes.push_back({mask, box.centroid, p.leaving_first(first + b)});
            }
            fog = {p.sigma(), p.medium_albedo(), planes, 0, int(boxes.size()), solid};
            return true;
        }
    };
}  // namespace bolt::answer_detail
