#pragma once
#include <exception>
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt::load {
    // Stable CSR membership in greedy plane order. Each job tests one
    // triangle against later members in that plane, in its own coordinates.
    inline void validate_planes(const Scene& s, const std::vector<int>& plane) {
        if (plane.empty())
            return;
        std::vector<int> end(*std::max_element(plane.begin(), plane.end()) + 1);
        for (int g : plane)
            ++end[g];
        int count = 0;
        for (int& e : end) {
            int n = e;
            e = count;
            count += n;
        }
        std::vector<int> ids(plane.size());
        for (std::size_t i = 0; i < ids.size(); ++i)
            ids[end[plane[i]]++] = static_cast<int>(i);
        std::exception_ptr failure;
        std::size_t first = ids.size();
#pragma omp parallel for schedule(dynamic, 128) if (ids.size() > 1024)
        for (std::size_t a = 0; a < ids.size(); ++a) {
            const int i = ids[a], stop = end[plane[i]];
            if (static_cast<int>(a) + 1 >= stop)
                continue;
            try {
                const auto& ta = s.triangles[i].p;
                const Frame f = triangle_frame(ta);
                auto project = [&](Vec3 p) { return Vec2{dot(p - ta[0], f.t1), dot(p - ta[0], f.t2)}; };
                const Polygon pa = counter_clockwise({project(ta[0]), project(ta[1]), project(ta[2])});
                Vec2 l, h;
                bounds(pa, l, h);
                for (int b = static_cast<int>(a) + 1; b < stop; ++b) {
                    const int j = ids[b];
                    const auto& tb = s.triangles[j].p;
                    const Vec2 x = project(tb[0]), y = project(tb[1]), z = project(tb[2]);
                    // Separated projected boxes cannot have positive intersection.
                    if (std::min({x.x, y.x, z.x}) > h.x || std::max({x.x, y.x, z.x}) < l.x ||
                        std::min({x.y, y.y, z.y}) > h.y || std::max({x.y, y.y, z.y}) < l.y)
                        continue;
                    if (dot(triangle_frame(tb).m, f.m) <= 0)
                        continue;
                    const Polygon pb = counter_clockwise({x, y, z});
                    if (area(intersect_convex(pa, pb)) >
                        numerics().surface_twice_overlap * std::min(area(pa), area(pb))) {
                        throw std::invalid_argument(
                            "scene " + s.name + ": triangles " + std::to_string(i) + " and " + std::to_string(j) +
                            " lie in one plane, face the same way and overlap: one surface given twice");
                    }
                }
            } catch (...) {
#pragma omp critical(bolt_load_errors)
                if (a < first) {
                    first = a;
                    failure = std::current_exception();
                }
            }
        }
        if (failure)
            std::rethrow_exception(failure);
    }
}  // namespace bolt::load
