#pragma once
#include "bolt/backend/empty/table.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include <bit>

namespace bolt::assembly2 {
    // All decisions for a piece originate at its centroid. Precompute
    // signed distances and the parallel-plane predicate there once.
    struct Probes {
        struct Row {
            Vec3 normal;
            Real h;
            bool outside;
        };
        std::vector<Row> rows;
        Real eps = 0;
        std::uint64_t active = 0, ready = 0;
        // All rays in a tile have the same sign on each axis. Pack the
        // entry/exit plane distances once for all squares of this centroid.
        struct Slabs {
            Real x0[64], x1[64], y0[64], y1[64], z0[64], z1[64];
            std::uint64_t bits[64];
            int n;
            void add(const ReceiverIndex& index, Vec3 origin, int id, int r) {
                Vec3 lo = index.region_lo(r) - origin, hi = index.region_hi(r) - origin;
                x0[n] = id & 1 ? hi.x : lo.x;
                x1[n] = id & 1 ? lo.x : hi.x;
                y0[n] = id & 2 ? hi.y : lo.y;
                y1[n] = id & 2 ? lo.y : hi.y;
                z0[n] = id & 4 ? hi.z : lo.z;
                z1[n] = id & 4 ? lo.z : hi.z;
                bits[n++] = 1ull << r;
            }
            std::uint64_t intersect(Vec3 w) const {
                std::uint64_t result = 0;
#pragma omp simd reduction(| : result)
                for (int i = 0; i < n; ++i) {
                    const Real a = std::max(x0[i] / w.x, std::max(y0[i] / w.y, z0[i] / w.z));
                    const Real b = std::min(x1[i] / w.x, std::min(y1[i] / w.y, z1[i] / w.z));
                    result |= ((b >= 0) & (a <= b)) ? bits[i] : 0;
                }
                return result;
            }
        };
        void select(const Interface& itf, const std::vector<int>& regions) {
            if (rows.empty() || itf.regions.size() > 64)
                return;
            active = 0;
            for (int r : regions)
                active |= 1ull << r;
        }
        // Reject whole sets of regions for a centroid with the same conservative
        // signed speed tiles as ReceiverIndex. The remaining slab tests are exact.
        std::uint64_t mask(const Interface& itf, const ReceiverIndex& index, Vec3 origin, Vec3 w, bool& exact) {
            int id = 0;
            for (int axis = 0; axis < 3; ++axis) {
                Real v = std::fabs(w[axis]);
                if (!(v <= 1))
                    return active;
                if (w[axis] < 0)
                    id |= 1 << axis;
                if (v >= Real(.5))
                    id |= 8 << axis;
            }
            // Each worker visits one centroid at a time. The ready bits
            // belong to that centroid and force a refill at the next one.
            static thread_local Slabs tiles[64];
            auto& tile = tiles[id];
            if (!(ready & (1ull << id))) {
                tile.n = 0;
                for (int r = 0; r < int(itf.regions.size()); ++r)
                    if (index.covers_tile(r, origin, id))
                        tile.add(index, origin, id, r);
                ready |= 1ull << id;
            }
            if (!w.x || !w.y || !w.z)
                return active;
            exact = true;
            return tile.intersect(w) & active;
        }
        void prepare(const Interface& itf, Vec3 centre) {
            eps = numerics().strata_plane_reach;
            rows.reserve(itf.face_total());
            for (const auto& region : itf.regions)
                for (int f = 0; f < region.face_count(); ++f) {
                    auto pl = region.plane(f);
                    Vec3 delta = pl.point - centre;
                    Real h = dot(delta, pl.normal);
                    rows.push_back({pl.normal, h, h < -eps * length(delta)});
                }
        }
        int first(const Interface& itf, const ReceiverIndex& index, const std::vector<int>& regions, Vec3 origin,
                  Vec3 w) {
            int best = -1;
            Real distance = INFINITY;
            auto* q = query_counts();
            if (q)
                ++q->first_face.traces;
            const bool filter = !q && itf.regions.size() <= 64 && regions.size() > 2;
            bool exact = false;
            auto remaining = filter ? mask(itf, index, origin, w, exact) : 0;
            for (std::size_t j = 0; filter ? remaining != 0 : j < regions.size(); ++j) {
                int r;
                if (filter) {
                    r = std::countr_zero(remaining);
                    remaining &= remaining - 1;
                } else
                    r = regions[j];
                if (q)
                    ++q->first_face.nodes;
                if (!exact && !index.ray_meets_box(r, origin, w))
                    continue;
                Real enter = 0, leave = INFINITY;
                int face = -1;
                const int begin = itf.face_start[r], end = itf.face_start[r + 1];
                for (int i = begin; i < end; ++i) {
                    if (q)
                        ++q->first_face.tests;
                    const auto& p = rows[i];
                    Real dn = dot(w, p.normal);
                    if (std::fabs(dn) <= eps) {
                        if (p.outside) {
                            face = -1;
                            break;
                        }
                    } else if (dn < 0) {
                        if (p.h / dn > enter) {
                            enter = p.h / dn;
                            face = i - begin;
                        }
                    } else
                        leave = std::min(leave, p.h / dn);
                    if (!q && (enter >= leave || enter >= distance))
                        break;
                }
                if (face >= 0 && enter < leave && enter < distance) {
                    distance = enter;
                    best = r * 64 + face;
                }
            }
            return best;
        }
    };
}  // namespace bolt::assembly2
