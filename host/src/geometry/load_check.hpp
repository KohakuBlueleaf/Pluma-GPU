#pragma once
#include <chrono>
#include "load_options.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace bolt::load {
    struct Difference {
        bool same = true;
        Real worst = 0;
        void number(Real a, Real b) {
            same &= std::memcmp(&a, &b, sizeof a) == 0;
            worst = std::max(worst, std::abs(a - b));
        }
        void point(Vec3 a, Vec3 b) {
            number(a.x, b.x);
            number(a.y, b.y);
            number(a.z, b.z);
        }
        void compare(const Ownership& a, const Ownership& b) {
            number(a.unowned_area, b.unowned_area);
            auto values = [&](const auto& x, const auto& y) {
                same &= x.size() == y.size();
                for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i)
                    number(x[i], y[i]);
            };
            values(a.area, b.area);
            values(a.owned_area, b.owned_area);
            values(a.dropped_area, b.dropped_area);
            same &= a.cells.size() == b.cells.size();
            for (std::size_t c = 0; c < std::min(a.cells.size(), b.cells.size()); ++c) {
                same &= a.cells[c].size() == b.cells[c].size();
                for (std::size_t i = 0; i < std::min(a.cells[c].size(), b.cells[c].size()); ++i) {
                    const auto &p = a.cells[c][i], &q = b.cells[c][i];
                    same &= p.triangle == q.triangle && p.material == q.material && p.mesh == q.mesh &&
                            p.plane == q.plane && p.face == q.face && p.two_sided == q.two_sided &&
                            p.back_across == q.back_across;
                    number(p.area, q.area);
                    point(p.frame.m, q.frame.m);
                    point(p.frame.t1, q.frame.t1);
                    point(p.frame.t2, q.frame.t2);
                    for (int k = 0; k < 3; ++k) {
                        point(p.p[k], q.p[k]);
                        number(p.st[k].x, q.st[k].x);
                        number(p.st[k].y, q.st[k].y);
                    }
                }
            }
        }
        void report() const {
            std::fprintf(stderr, "FAST_LOAD_CHECK %s worst_abs=%.9g\n", same ? "PASS" : "FAIL", double(worst));
            if (!same)
                throw std::runtime_error("fast load mismatch");
        }
    };

    struct Session;
    inline thread_local Session* session = nullptr;
    struct Session {
        using Clock = std::chrono::steady_clock;
        Session* previous = session;
        Difference diff;
        Clock::time_point start{}, last{};
        double generate = 0, groups = 0, overlap = 0, clip = 0, mesh = 0;
        Session() {
            if (enabled()) {
                session = this;
                start = last = Clock::now();
            }
        }
        double lap() {
            const auto t = Clock::now();
            const auto dt = std::chrono::duration<double, std::milli>(t - last).count();
            last = t;
            return dt;
        }
        void merge(const Difference& other) {
            diff.same &= other.same;
            diff.worst = std::max(diff.worst, other.worst);
        }
        void finish() {
            if (session != this)
                return;
            const auto cells = lap();
            session = previous;
            std::fprintf(stderr,
                         "FAST_LOAD_TIMES generate_ms=%.3f groups_ms=%.3f overlap_ms=%.3f clip_ms=%.3f mesh_ms=%.3f "
                         "cells_ms=%.3f total_ms=%.3f check=%d\n",
                         generate, groups, overlap, clip, mesh, cells,
                         std::chrono::duration<double, std::milli>(last - start).count(), int(checking()));
            if (checking())
                diff.report();
        }
        ~Session() {
            if (session == this) {
                session = previous;
                if (checking())
                    std::fprintf(stderr, "FAST_LOAD_CHECK FAIL worst_abs=inf (load exception)\n");
            }
        }
    };
}  // namespace bolt::load
