#include <algorithm>
#include <array>
#include <cmath>
#include <map>

#include "../assembly_parallel.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "plane_sets.hpp"

namespace bolt {

    namespace {

        // The length (in the scene's units) along which two sets of polygons of one face share
        // edges: pairs of edges on one line (to tol in (s, t)) overlapping by more than tol.
        Real shared_boundary(const ConvexSet& a, const ConvexSet& b, const PlaneCoords& pc, Real tol) {
            Real total = 0.0;
            for (const Polygon& pa : a) {
                for (std::size_t i = 0; i < pa.size(); ++i) {
                    const Vec2 p1 = pa[i], p2 = pa[(i + 1) % pa.size()];
                    const Vec2 e = p2 - p1;
                    const Real len = std::sqrt(dot(e, e));
                    if (len <= tol) {
                        continue;
                    }
                    const Vec2 u = (1.0 / len) * e;
                    for (const Polygon& pb : b) {
                        for (std::size_t j = 0; j < pb.size(); ++j) {
                            const Vec2 q1 = pb[j], q2 = pb[(j + 1) % pb.size()];
                            if (std::fabs(cross(u, q1 - p1)) > tol || std::fabs(cross(u, q2 - p1)) > tol) {
                                continue;
                            }
                            const Real a0 = dot(u, q1 - p1), a1 = dot(u, q2 - p1);
                            const Real lo = std::max<Real>(0.0, std::min(a0, a1));
                            const Real hi = std::min(len, std::max(a0, a1));
                            if (hi - lo > tol) {
                                total += length(pc.point(p1 + hi * u) - pc.point(p1 + lo * u));
                            }
                        }
                    }
                }
            }
            return total;
        }

    }  // namespace

    namespace {

        // `across` false: the pieces of one (cell, face, part) that share an edge; true: the pieces
        // of one (cell, face) of DIFFERENT parts that share an edge.
        std::vector<std::vector<Neighbour>> neighbours_of(const Interface& itf, bool across) {
            std::vector<std::vector<Neighbour>> out(itf.pieces.size());
            // The pieces of one (cell, face, part), by base cell.
            std::map<std::array<int, 3>, std::vector<int>> groups;
            for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
                const PositionPiece& q = itf.pieces[p];
                groups[{q.cell, q.face, across ? 0 : q.part}].push_back(p);
            }
            // Each piece occurs in exactly one group. Within a group the
            // original pair traversal and neighbour sort stay in order.
            std::vector<const decltype(groups)::value_type*> jobs;
            for (const auto& group : groups)
                jobs.push_back(&group);
            assembly_parallel::run(jobs.size(), [&](std::size_t i) {
                const auto& [key, members] = *jobs[i];
                const int fi = itf.face_index(key[0], key[1]);
                const int nu = itf.face_nu[fi];
                const PlaneCoords pc = itf.plane(key[0], key[1]);
                std::map<int, std::vector<int>> by_cell;
                for (const int p : members) {
                    by_cell[itf.pieces[p].iu + nu * itf.pieces[p].iv].push_back(p);
                }
                for (const int a : members) {
                    const PositionPiece& pa = itf.pieces[a];
                    Vec2 alo, ahi;
                    set_bounds(pa.polygons, alo, ahi);
                    for (int dv = -1; dv <= 1; ++dv) {
                        for (int du = -1; du <= 1; ++du) {
                            const int iu = pa.iu + du, iv = pa.iv + dv;
                            if (iu < 0 || iu >= nu || iv < 0 || iv >= itf.face_nv[fi]) {
                                continue;
                            }
                            const auto it = by_cell.find(iu + nu * iv);
                            if (it == by_cell.end()) {
                                continue;
                            }
                            for (const int b : it->second) {
                                if (b == a || (across && itf.pieces[b].part == pa.part)) {
                                    continue;
                                }
                                const PositionPiece& pb = itf.pieces[b];
                                Vec2 blo, bhi;
                                set_bounds(pb.polygons, blo, bhi);
                                const Real ext = std::max({ahi.x - alo.x, ahi.y - alo.y, bhi.x - blo.x, bhi.y - blo.y});
                                const Real tol = numerics().neighbour_edge * ext;
                                if (alo.x > bhi.x + tol || blo.x > ahi.x + tol || alo.y > bhi.y + tol ||
                                    blo.y > ahi.y + tol) {
                                    continue;
                                }
                                const Real shared = shared_boundary(pa.polygons, pb.polygons, pc, tol);
                                if (shared > 0.0) {
                                    out[a].push_back({b, shared});
                                }
                            }
                        }
                    }
                    std::sort(out[a].begin(), out[a].end(),
                              [](const Neighbour& x, const Neighbour& y) { return x.piece < y.piece; });
                }
            });
            return out;
        }

    }  // namespace

    std::vector<std::vector<Neighbour>> piece_neighbours(const Interface& itf) {
        return neighbours_of(itf, false);
    }

    std::vector<std::vector<Neighbour>> piece_neighbours_across(const Interface& itf) {
        return neighbours_of(itf, true);
    }

}  // namespace bolt
