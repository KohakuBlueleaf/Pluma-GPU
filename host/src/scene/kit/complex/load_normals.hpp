#pragma once
#include "../../../geometry/load_options.hpp"
#include "../../../geometry/load_jobs.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/vertex_normals.hpp"
#include <functional>
#include <unordered_map>
#include <cstring>
#include <stdexcept>

namespace bolt::load {
    // Builder assigns a new mesh id to each shell and appends its faces
    // consecutively. No two jobs write the same triangle.
    inline void shade(Scene& scene, const std::vector<int>& curved) {
        struct Range {
            std::size_t begin, end;
        };
        std::vector<Range> jobs_by_mesh;
        std::size_t at = 0;
        for (int mesh : curved) {
            while (at < scene.triangles.size() && scene.triangles[at].mesh != mesh)
                ++at;
            if (at == scene.triangles.size()) {
                for (int m : curved)
                    smooth_shade(scene, m, 45.0);
                return;
            }
            const auto begin = at;
            while (at < scene.triangles.size() && scene.triangles[at].mesh == mesh)
                ++at;
            if (begin < at)
                jobs_by_mesh.push_back({begin, at});
        }
        const Real crease = std::cos(45.0 * PI / 180.0);
        jobs(jobs_by_mesh.size(), [&](std::size_t job) {
            const auto [start, end] = jobs_by_mesh[job];
            const int n = static_cast<int>(end - start);
            Triangle* tri = scene.triangles.data() + start;
            struct Vertex {
                Vec3 v;
                bool operator==(const Vertex& b) const { return v.x == b.v.x && v.y == b.v.y && v.z == b.v.z; }
            };
            struct Hash {
                std::size_t operator()(Vertex a) const {
                    std::hash<Real> h;
                    return h(a.v.x) ^ (h(a.v.y) << 1) ^ (h(a.v.z) << 2);
                }
            };
            std::unordered_map<Vertex, int, Hash> heads;
            heads.reserve(n);
            std::vector<int> next(3 * n);
            std::vector<Vec3> normal(n), face(n);
            // Reverse insertion keeps the exact incident-face summation order.
            for (int i = n - 1; i >= 0; --i) {
                const auto& p = tri[i].p;
                face[i] = cross(p[1] - p[0], p[2] - p[0]);
                normal[i] = normalize(face[i]);
                for (int k = 2; k >= 0; --k) {
                    int& head = heads.try_emplace(Vertex{p[k]}, -1).first->second;
                    next[3 * i + k] = head;
                    head = 3 * i + k;
                }
            }
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < 3; ++k) {
                    Vec3 sum{};
                    for (int j = heads.at(Vertex{tri[i].p[k]}); j >= 0; j = next[j])
                        if (dot(normal[j / 3], normal[i]) >= crease)
                            sum = sum + face[j / 3];
                    tri[i].normal[k] = normalize(sum);
                }
        });
        if (checking()) {
            Scene ref;
            ref.triangles = scene.triangles;
            for (int mesh : curved)
                smooth_shade(ref, mesh, 45.0);
            for (std::size_t i = 0; i < scene.triangles.size(); ++i) {
                const auto& a = ref.triangles[i].normal;
                const auto& b = scene.triangles[i].normal;
                if (std::memcmp(a.data(), b.data(), sizeof(a)))
                    throw std::runtime_error("smooth normal mismatch");
            }
        }
    }
}  // namespace bolt::load
