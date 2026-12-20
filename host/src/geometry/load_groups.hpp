#pragma once
#include <array>
#include <cmath>
#include <vector>
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt::load {
    // The upstream greedy assignment only depends on leader order. A leader's
    // neighbours may be visited in any order, even twice, so probe directly
    // instead of copying and sorting the normal neighbourhood for every plane.
    inline std::vector<int> groups(const Scene& s) {
        const auto& triangles = s.triangles;
        const int n = static_cast<int>(triangles.size());
        const Real cell = numerics().plane_group_grid;
        const Real cosine = 1.0 - numerics().plane_group_normal;
        using Key = std::array<long, 3>;
        auto key = [&](Vec3 v) -> Key {
            return {std::lround(std::floor(v.x / cell)), std::lround(std::floor(v.y / cell)),
                    std::lround(std::floor(v.z / cell))};
        };
        std::vector<Vec3> normals(n);
        std::vector<Key> keys(n);
        Real scale = 0;
#pragma omp parallel for reduction(max : scale) if (n > 1024)
        for (int i = 0; i < n; ++i) {
            normals[i] = triangle_frame(triangles[i].p).m;
            keys[i] = key(normals[i]);
            for (Vec3 p : triangles[i].p)
                scale = std::max({scale, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
        }
        const Real tol = numerics().plane_group_distance * scale;
        std::size_t capacity = 1;
        while (capacity < 2 * triangles.size())
            capacity *= 2;
        std::vector<int> head(capacity, -1), next(n), group(n, -1);
        auto slot = [&](const Key& k) -> int& {
            std::size_t h = (k[0] * 73856093UL ^ k[1] * 19349663UL ^ k[2] * 83492791UL) & (capacity - 1);
            while (head[h] >= 0 && keys[head[h]] != k)
                h = (h + 1) & (capacity - 1);
            return head[h];
        };
        for (int i = 0; i < n; ++i) {
            int& h = slot(keys[i]);
            next[i] = h;
            h = i;
        }
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (group[i] >= 0)
                continue;
            group[i] = count;
            const Vec3 m = normals[i], o = triangles[i].p[0];
            for (Key k : {keys[i], key(-m)}) {
                for (long x = k[0] - 1; x <= k[0] + 1; ++x)
                    for (long y = k[1] - 1; y <= k[1] + 1; ++y)
                        for (long z = k[2] - 1; z <= k[2] + 1; ++z) {
                            for (int j = slot({x, y, z}); j > i; j = next[j]) {
                                if (group[j] >= 0 || std::abs(dot(normals[j], m)) < cosine)
                                    continue;
                                const auto& p = triangles[j].p;
                                if (std::abs(dot(p[0] - o, m)) <= tol && std::abs(dot(p[1] - o, m)) <= tol &&
                                    std::abs(dot(p[2] - o, m)) <= tol)
                                    group[j] = count;
                            }
                        }
            }
            ++count;
        }
        return group;
    }
}  // namespace bolt::load
