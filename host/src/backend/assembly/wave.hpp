#pragma once
#include "src/kept/assembly/proposals.cuh"
#include "template_array.hpp"
#include <vector>
#include <chrono>
#include <functional>
#include <stdexcept>

namespace bolt::assembly2 {
    struct Wave {
        std::vector<int> demand;
        double resizeMs = 0, fillMs = 0;
        struct Request {
            int parent, tr, tt, slot;
        };
        std::vector<Request> jobs;
        Decision policy{};
        std::vector<Zone> zones;
        std::vector<Wall> walls;
        std::vector<Real> units;
        std::vector<Root> roots;
        std::vector<Item> frontier;
        std::shared_ptr<int> codes;
        int terminals = 0;
        size_t leafCount() const { return codes ? size_t(terminals) : frontier.size(); }
        int code(int i) const { return codes ? codes.get()[i] : ~frontier[i].patch; }
        std::vector<Rays> stats;
        TemplateArray<Patch> patches;
        std::vector<Run> ranges;
        std::vector<int> invalid;
        std::function<void(const std::vector<Tile>&)> angles;
        int level = 0, slots = 0;
        std::function<void(int, int, int, Run&)> children;
        std::function<void(int)> reserve;
        std::function<void(const int*)> extend;
        // All occurrences of a local angular template share child geometry.
        // Materialize only splits requested somewhere in this level.
        void expand(const int* used) {
            int end = int(patches.size());
            ranges.resize(slots);
            jobs.clear();
            int required = end;
            for (int i = level; i < end; ++i) {
                Patch a = patches[i];
                for (int j = 0; j < a.radial * a.tangent; ++j) {
                    int k = a.slot + j;
                    if (!used[k])
                        continue;
                    int tr = j / a.tangent + 1, tt = j % a.tangent + 1;
                    jobs.push_back({i, tr, tt, k});
                    ranges[k] = {required, 0};
                    required += tr * tt;
                }
            }
            if (required > 10000000)
                throw std::runtime_error("assembly angular template budget exceeded");
            auto tick = std::chrono::steady_clock::now();
            reserve(required);
            auto ready = std::chrono::steady_clock::now();
            resizeMs += std::chrono::duration<double, std::milli>(ready - tick).count();
#pragma omp parallel for schedule(dynamic, 64)
            for (int i = 0; i < int(jobs.size()); ++i) {
                auto job = jobs[i];
                children(job.parent, job.tr, job.tt, ranges[job.slot]);
            }
            fillMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ready).count();
            level = end;
            slots = 0;
            for (int i = level; i < required; ++i) {
                auto& a = patches[i];
                a.slot = slots;
                slots += a.radial * a.tangent;
            }
        }
        void emulate() {
            for (int depth = 0; depth < 13; ++depth) {
                std::vector<int> used(slots);
                bool split = false;
                for (auto& x : frontier) {
                    if (x.patch < 0)
                        continue;
                    Rays r;
                    x.patch = policy.choose(roots[x.square], patches[x.patch], x.patch, r);
                    auto& n = stats[x.square];
                    n.visits += r.visits;
                    n.lines += r.lines;
                    n.finds += r.finds;
                    if (x.patch >= 0) {
                        ++used[x.patch];
                        split = true;
                    }
                }
                if (!split)
                    return;
                expand(used.data());
                std::vector<Item> next;
                for (auto x : frontier) {
                    if (x.patch < 0)
                        next.push_back(x);
                    else {
                        auto run = ranges[x.patch];
                        for (int i = 0; i < run.count; ++i)
                            next.push_back({x.square, run.first + i});
                    }
                }
                frontier.swap(next);
            }
            throw std::runtime_error("assembly wave depth exceeded");
        }
    };
    struct Device;
    void decide(Device*, Wave&);
}  // namespace bolt::assembly2
