#pragma once
#include "load_options.hpp"
#include "load_check.hpp"
#include "load_jobs.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"

namespace bolt::load {
    inline void compare_cells(Difference& d, const UnifiedScene& a, const UnifiedScene& b) {
        d.same &=
            a.pieces == b.pieces && a.kinds == b.kinds && a.emitters == b.emitters && a.cells.size() == b.cells.size();
        auto polygon = [&](const Polygon& p, const Polygon& q) {
            d.same &= p.size() == q.size();
            for (std::size_t k = 0; k < std::min(p.size(), q.size()); ++k) {
                d.number(p[k].x, q[k].x);
                d.number(p[k].y, q[k].y);
            }
        };
        auto sets = [&](const ConvexSet& p, const ConvexSet& q) {
            d.same &= p.size() == q.size();
            for (std::size_t k = 0; k < std::min(p.size(), q.size()); ++k)
                polygon(p[k], q[k]);
        };
        for (std::size_t c = 0; c < std::min(a.cells.size(), b.cells.size()); ++c) {
            const auto &x = a.cells[c], &y = b.cells[c];
            d.same &= x.declaration.content == y.declaration.content && x.geometry.K == y.geometry.K;
            d.point(x.placement.origin, y.placement.origin);
            const auto &p = x.geometry.faces, &q = y.geometry.faces;
            d.same &= p.size() == q.size();
            for (std::size_t k = 0; k < std::min(p.size(), q.size()); ++k) {
                d.point(p[k].origin, q[k].origin);
                d.point(p[k].eu, q[k].eu);
                d.point(p[k].ev, q[k].ev);
                d.same &= p[k].grid.nu == q[k].grid.nu && p[k].grid.nv == q[k].grid.nv && p[k].hand == q[k].hand;
                polygon(p[k].polygon, q[k].polygon);
                sets(p[k].blocked, q[k].blocked);
                sets(p[k].footprint, q[k].footprint);
            }
        }
    }
    template <class Make> void cells(UnifiedScene& out, std::size_t n, Make make) {
        if (!enabled()) {
            for (std::size_t i = 0; i < n; ++i)
                make(i, out, false);
            return;
        }
        std::vector<UnifiedScene> parts(n);
        jobs(n, [&](std::size_t i) { make(i, parts[i], true); });
        for (auto& p : parts) {
            out.cells.push_back(std::move(p.cells.front()));
            out.kinds.push_back(std::move(p.kinds.front()));
            out.pieces.push_back(p.pieces.front());
            out.emitters.push_back(p.emitters.front());
            out.regions.push_back(std::move(p.regions.front()));
        }
        if (checking()) {
            UnifiedScene ref;
            for (std::size_t i = 0; i < n; ++i)
                make(i, ref, false);
            Difference d;
            compare_cells(d, out, ref);
            if (session)
                session->merge(d);
            else if (!d.same)
                d.report();
        }
    }
}  // namespace bolt::load
