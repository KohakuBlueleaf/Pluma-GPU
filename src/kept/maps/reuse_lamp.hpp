#pragma once
#include "backend/lamp/follow.hpp"
#include "lamp_log.hpp"

namespace bolt::read2 {
    // Ordinary sources precede the lattice in the ordered log. A pilot can
    // supply that prefix if its entire source plan is unchanged.
    inline bool identical_plans(const std::vector<lamp_detail::SourcePlan>& a,
                                const std::vector<lamp_detail::SourcePlan>& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
            return x.cell == y.cell && x.of == y.of && x.positions == y.positions && x.first == y.first &&
                   x.rest == y.rest && x.rays == y.rays;
        });
    }

    inline void release_crossings(LampSide& side) {
        for (auto& m : side.light_maps) {
            std::vector<std::vector<int>>().swap(m.map.crossing_first);
            std::vector<std::vector<PencilCrossing>>().swap(m.map.crossing_list);
        }
    }

    // The two pencils come from the same rule, source and keyed stream.
    // Only their requested resolution can have changed. The follower starts
    // from the named cell, not the raster distance or the surface id. Compare
    // the *effective* ordered crossing writes because raster and line maps
    // can describe the same crossing with slightly different coordinates.
    inline bool same_lamp_walk(const LampSide& pilot, const LampSide& final, lamp_detail::Follower& probe,
                               LampLog& log) {
        if (pilot.light_maps.size() != final.light_maps.size())
            return false;
        for (size_t k = 0; k < pilot.light_maps.size(); ++k) {
            const auto& left = pilot.light_maps[k];
            const auto& right = final.light_maps[k];
            const auto& a = left.map;
            const auto& b = right.map;
            if (left.cell != right.cell || left.pencil != right.pencil || left.source_pencil != right.source_pencil ||
                a.origin_cell != b.origin_cell || a.hits.size() != b.hits.size())
                return false;
            for (size_t w = 0; w < a.hits.size(); ++w) {
                const auto& v = b.pencil.views[w];
                const auto& u = a.pencil.views[w];
                if (v.width != u.width || v.height != u.height || v.keep || u.keep || v.shift_a != u.shift_a ||
                    v.shift_b != u.shift_b || w >= a.crossing_first.size() || w >= b.crossing_first.size())
                    return false;
                for (int j = 0; j < int(a.hits[w].size()); ++j) {
                    const auto cell = [](const PencilHit& h) { return h.kind == PencilHit::Kind::NONE ? -1 : h.cell; };
                    const int c = cell(a.hits[w][j]);
                    if (c != cell(b.hits[w][j]))
                        return false;
                    const int x = j % v.width, y = j / v.width;
                    const Vec3 origin = v.start(x, y), direction = v.direction(x, y);
                    const auto entry = probe.map_entry(c, origin, direction);
                    if (c >= 0 && entry.face < 0)
                        return false;
                    const Real limit = c < 0 ? std::numeric_limits<Real>::infinity() : entry.t;
                    log.flux.clear();
                    auto emit = [&](const PencilMap& map) {
                        const int first = map.crossing_first[w][j], end = map.crossing_first[w][j + 1];
                        if (first != end) {
                            const auto* list = map.crossing_list[w].data();
                            probe.cross_first(list + first, list + end, c, limit, direction, {1, 1, 1});
                        }
                    };
                    emit(a);
                    const auto n = log.flux.size();
                    emit(b);
                    if (log.flux.size() != 2 * n)
                        return false;
                    for (size_t i = 0; i < n; ++i)
                        if (log.flux[i].index != log.flux[n + i].index)
                            return false;
                }
            }
        }
        return true;
    }
}  // namespace bolt::read2
