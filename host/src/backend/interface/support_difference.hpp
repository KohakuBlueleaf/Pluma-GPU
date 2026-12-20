#pragma once
#include "plane_sets.hpp"

namespace bolt::interface_build {
    // Each subtraction replaces one polygon by its ordered children. Visiting
    // their subtrees depth first yields the same final order as repeated flat
    // maps. A disjoint cut is the identity, including for un-tidied polygons.
    inline ConvexSet difference(const ConvexSet& source, const ConvexSet& cuts) {
        struct Box {
            Vec2 lo, hi;
        };
        struct Work {
            Polygon p;
            std::size_t next;
        };
        std::vector<Box> boxes(cuts.size());
        for (std::size_t i = 0; i < cuts.size(); ++i)
            bounds(cuts[i], boxes[i].lo, boxes[i].hi);
        std::vector<Work> stack;
        ConvexSet result;
        for (const auto& p : source) {
            stack.push_back({p, 0});
            while (!stack.empty()) {
                auto item = std::move(stack.back());
                stack.pop_back();
                Vec2 lo, hi;
                bounds(item.p, lo, hi);
                auto i = item.next;
                while (i < cuts.size() && !boxes_overlap(lo, hi, boxes[i].lo, boxes[i].hi))
                    ++i;
                if (i == cuts.size()) {
                    result.push_back(std::move(item.p));
                    continue;
                }
                auto pieces = minus_convex(item.p, cuts[i]);
                for (auto j = pieces.rbegin(); j != pieces.rend(); ++j)
                    stack.push_back({std::move(*j), i + 1});
            }
        }
        return result;
    }
}  // namespace bolt::interface_build
