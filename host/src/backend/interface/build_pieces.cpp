#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

#include "../assembly_parallel.hpp"
#include "build_stages.hpp"
#include "plane_sets.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt::interface_build {

    namespace {

        // The share of the smaller piece's area two pieces must have in common to be the same
        // piece (a structural number, not a rounding threshold: pieces of a common part are
        // identical or share no area).
        constexpr Real TWIN_SHARE = 0.5;

        // Does segment ab run through the rectangle [x0, x1] x [y0, y1] over a positive
        // length (more than 1e-12 of the rectangle's longer side; Liang-Barsky)?
        bool segment_meets(Vec2 a, Vec2 b, Real x0, Real x1, Real y0, Real y1) {
            Real t0 = 0.0, t1 = 1.0;
            const Vec2 d = b - a;
            const Real p[4] = {-d.x, d.x, -d.y, d.y};
            const Real q[4] = {a.x - x0, x1 - a.x, a.y - y0, y1 - a.y};
            for (int i = 0; i < 4; ++i) {
                if (p[i] == 0.0) {
                    if (q[i] < 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real r = q[i] / p[i];
                if (p[i] < 0.0) {
                    t0 = std::max(t0, r);
                } else {
                    t1 = std::min(t1, r);
                }
            }
            const Real len = std::sqrt(dot(d, d));
            return (t1 - t0) * len > numerics().cut_meets_leaf * std::max(x1 - x0, y1 - y0);
        }

        // The length of the segment ab inside a convex counter-clockwise polygon (Cyrus-Beck).
        Real length_inside(Vec2 a, Vec2 b, const Polygon& poly) {
            Real t0 = 0.0, t1 = 1.0;
            const Vec2 d = b - a;
            for (std::size_t i = 0; i < poly.size(); ++i) {
                const Vec2 v = poly[i], w = poly[(i + 1) % poly.size()];
                const Vec2 n{-(w.y - v.y), w.x - v.x};
                const Real nd = dot(n, d), na = dot(n, a - v);
                if (nd == 0.0) {
                    if (na < 0.0) {
                        return 0.0;
                    }
                    continue;
                }
                const Real t = -na / nd;
                if (nd > 0.0) {
                    t0 = std::max(t0, t);
                } else {
                    t1 = std::min(t1, t);
                }
            }
            return std::max<Real>(0.0, t1 - t0) * std::sqrt(dot(d, d));
        }

        // A cut line of the other side's face carried to this face's (s, t): the line through
        // the images of two of its points, its side by the image of a point of its inside, and
        // the stretch's ends.
        FaceCut carried_cut(const FaceCut& l, const PlaneCoords& from, const PlaneCoords& to) {
            const auto image = [&](Vec2 v) { return to.coords(from.point(v)); };
            const Vec2 t{-l.line.n.y, l.line.n.x};
            const Vec2 p1 = image(l.line.q), p2 = image(l.line.q + t), inside = image(l.line.q + l.line.n);
            Vec2 n{-(p2.y - p1.y), p2.x - p1.x};
            if (dot(n, inside - p1) < 0.0) {
                n = -1.0 * n;
            }
            const Real len = std::sqrt(dot(n, n));
            return {{(1.0 / len) * n, p1}, image(l.a), image(l.b)};
        }

        // One grid cell of the other cell's face on a shared part, in this face's (s, t).
        struct OtherCell {
            Polygon square;
            Vec2 lo, hi;
            Real world_area = 0.0;
        };

        Polygon grid_square(int nu, int nv, int iu, int iv) {
            const Real x0 = static_cast<Real>(iu) / nu, x1 = static_cast<Real>(iu + 1) / nu;
            const Real y0 = static_cast<Real>(iv) / nv, y1 = static_cast<Real>(iv + 1) / nv;
            return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        }

    }  // namespace

    void pieces(Interface& itf, const std::vector<std::vector<FaceCut>>& cuts) {
        const int R = static_cast<int>(itf.regions.size());
        // Pieces: each grid cell of each face intersected with each part's open support.
        // The work is one (face, part): its pieces are made apart from every other's (they read the
        // faces, the parts and the cuts and write nothing shared), in parallel, and appended in the
        // order of the faces and parts, so that the numbering of the pieces is the serial one.
        struct Task {
            int c, f, pid;
        };
        struct Result {
            std::vector<PositionPiece> pieces;
            std::vector<int> cells;
            std::vector<DroppedPiece> dropped;
            long grid_cells = 0;
        };
        std::vector<Task> tasks;
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                for (const int pid : itf.face_parts[itf.face_index(c, f)]) {
                    tasks.push_back({c, f, pid});
                }
            }
        }
        std::vector<Result> results(tasks.size());
        std::exception_ptr failure;
        const long task_count = static_cast<long>(tasks.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (long t = 0; t < task_count; ++t) {
            try {
                const int c = tasks[static_cast<std::size_t>(t)].c, f = tasks[static_cast<std::size_t>(t)].f,
                          pid = tasks[static_cast<std::size_t>(t)].pid;
                Result& res = results[static_cast<std::size_t>(t)];
                const int fi = itf.face_index(c, f);
                const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
                const PlaneCoords pc = itf.plane(c, f);
                {
                    const Part& p = itf.parts[pid];
                    const ConvexSet open =
                        (p.cell_a == c && p.face_a == f) ? p.open : carry(p.open, itf.plane(p.cell_a, p.face_a), pc);
                    Vec2 lo, hi;
                    set_bounds(open, lo, hi);
                    // The contact classes of the part's open support, in this face's (s, t)
                    // (one class: the open support): a piece lies in one of them.
                    std::vector<ConvexSet> classes;
                    if (p.classes.empty()) {
                        classes.push_back(open);
                    } else if (p.cell_a == c && p.face_a == f) {
                        classes = p.classes;
                    } else {
                        for (const ConvexSet& k : p.classes) {
                            classes.push_back(carry(k, itf.plane(p.cell_a, p.face_a), pc));
                        }
                    }
                    // Common pieces: the other cell's leaves over the part, and its lines,
                    // in this face's (s, t).
                    std::vector<OtherCell> others;
                    std::vector<FaceCut> other_cuts;
                    if (p.shared) {
                        const bool is_a = p.cell_a == c && p.face_a == f;
                        const int oc = is_a ? p.cell_b : p.cell_a, of = is_a ? p.face_b : p.face_a;
                        const int ofi = itf.face_index(oc, of);
                        const PlaneCoords po = itf.plane(oc, of);
                        const int onu = itf.face_nu[ofi], onv = itf.face_nv[ofi];
                        const ConvexSet open_o = carry(open, pc, po);
                        Vec2 olo, ohi;
                        set_bounds(open_o, olo, ohi);
                        for (int ov = interval_of(olo.y, onv); ov <= interval_of(ohi.y, onv); ++ov) {
                            for (int ou = interval_of(olo.x, onu); ou <= interval_of(ohi.x, onu); ++ou) {
                                OtherCell o;
                                const Polygon sq = grid_square(onu, onv, ou, ov);
                                o.square = carry(ConvexSet{sq}, po, pc)[0];
                                bounds(o.square, o.lo, o.hi);
                                o.world_area = area(sq) * face_scale(po);
                                others.push_back(std::move(o));
                            }
                        }
                        for (const FaceCut& l : cuts[ofi]) {
                            other_cuts.push_back(carried_cut(l, po, pc));
                        }
                    }
                    const int u0 = interval_of(lo.x, nu), u1 = interval_of(hi.x, nu);
                    const int v0 = interval_of(lo.y, nv), v1 = interval_of(hi.y, nv);
                    for (int iv = v0; iv <= v1; ++iv) {
                        for (int iu = u0; iu <= u1; ++iu) {
                            {
                                const Real x0 = static_cast<Real>(iu) / nu, x1 = static_cast<Real>(iu + 1) / nu;
                                const Real y0 = static_cast<Real>(iv) / nv, y1 = static_cast<Real>(iv + 1) / nv;
                                const Real cell_st = 1.0 / static_cast<Real>(nu * nv);
                                const Polygon cell = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
                                res.grid_cells += 1;
                                // The share and the other cell's grid cell it lies in (M3): the
                                // whole share when one grid cell of the other cell covers it, else
                                // its part in each grid cell that meets it; a contact class at a
                                // time (M1).
                                struct Sub {
                                    ConvexSet set;
                                    const OtherCell* other = nullptr;
                                };
                                std::vector<Sub> subs;
                                for (const ConvexSet& klass : classes) {
                                    const ConvexSet in = intersect(klass, ConvexSet{cell});
                                    if (classes.size() > 1 && !(area(in) > 0.0)) {
                                        continue;
                                    }
                                    if (others.empty()) {
                                        subs.push_back({in, nullptr});
                                    } else {
                                        const Real whole = area(in);
                                        std::vector<Sub> parts;
                                        std::vector<Real> part_area;
                                        for (const OtherCell& o : others) {
                                            if (!boxes_overlap({x0, y0}, {x1, y1}, o.lo, o.hi)) {
                                                continue;
                                            }
                                            ConvexSet part = intersect(in, ConvexSet{o.square});
                                            const Real a = area(part);
                                            if (a > 0.0) {
                                                parts.push_back({std::move(part), &o});
                                                part_area.push_back(a);
                                            }
                                        }
                                        if (parts.size() == 1 &&
                                            part_area[0] >= whole - numerics().piece_sliver * cell_st) {
                                            subs.push_back({in, parts[0].other});
                                        } else {
                                            for (std::size_t q = 0; q < parts.size(); ++q) {
                                                subs.push_back(std::move(parts[q]));
                                            }
                                        }
                                    }
                                }
                                std::vector<PositionPiece> found;
                                for (const Sub& sub : subs) {
                                    // The share divided by the whole of every cut line whose stretch
                                    // meets this grid cell (and, with common pieces, the other cell's
                                    // lines whose stretch meets the other cell's grid cell): groups by
                                    // side; components in each group.
                                    std::vector<ConvexSet> groups{sub.set};
                                    const auto cut_by = [&](const FaceCut& l) {
                                        std::vector<ConvexSet> next;
                                        for (const ConvexSet& gset : groups) {
                                            ConvexSet plus, minus_side;
                                            for (const Polygon& poly : gset) {
                                                Polygon a1 = clip(poly, l.line);
                                                Polygon a2 = clip(poly, l.line.flipped());
                                                if (signed_area(a1) > 0.0) {
                                                    plus.push_back(std::move(a1));
                                                }
                                                if (signed_area(a2) > 0.0) {
                                                    minus_side.push_back(std::move(a2));
                                                }
                                            }
                                            if (!plus.empty()) {
                                                next.push_back(std::move(plus));
                                            }
                                            if (!minus_side.empty()) {
                                                next.push_back(std::move(minus_side));
                                            }
                                        }
                                        groups = std::move(next);
                                    };
                                    for (const FaceCut& l : cuts[fi]) {
                                        if (segment_meets(l.a, l.b, x0, x1, y0, y1)) {
                                            cut_by(l);
                                        }
                                    }
                                    if (sub.other != nullptr) {
                                        const Real side = std::max(sub.other->hi.x - sub.other->lo.x,
                                                                   sub.other->hi.y - sub.other->lo.y);
                                        for (const FaceCut& l : other_cuts) {
                                            if (length_inside(l.a, l.b, sub.other->square) >
                                                numerics().cut_meets_leaf * side) {
                                                cut_by(l);
                                            }
                                        }
                                    }
                                    std::vector<ConvexSet> comps;
                                    for (const ConvexSet& gset : groups) {
                                        for (ConvexSet& cs : components(gset)) {
                                            comps.push_back(std::move(cs));
                                        }
                                    }
                                    // A piece is one connected component of the share; the
                                    // components of one grid cell ordered by their canonical key.
                                    // Both sides must use the smaller leaf's area, even when
                                    // one side required no clipping. Coverage is asymmetric.
                                    const Real cell_world = cell_st * face_scale(pc);
                                    const Real floor_world =
                                        sub.other != nullptr
                                            ? numerics().piece_sliver * std::min(cell_world, sub.other->world_area)
                                            : numerics().piece_sliver * cell_world;
                                    for (const ConvexSet& part : comps) {
                                        const Real a = area(part);
                                        if (a <= 0.0) {
                                            continue;
                                        }
                                        if (a * face_scale(pc) < floor_world) {
                                            res.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                            continue;
                                        }
                                        // Weigh exactly the surviving support, not the pre-cleanup polygons.
                                        ConvexSet poly = canonical(part, numerics().piece_polygon_sliver * a);
                                        if (poly.empty()) {
                                            res.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                            continue;
                                        }
                                        const Real retained = area(poly) * face_scale(pc);
                                        found.push_back({c, f, pid, iu, iv, std::move(poly), retained});
                                    }
                                }
                                std::sort(found.begin(), found.end(),
                                          [](const PositionPiece& x, const PositionPiece& y) {
                                              return centroid_key(x.polygons) < centroid_key(y.polygons);
                                          });
                                for (PositionPiece& piece : found) {
                                    res.cells.push_back(iu + nu * iv);
                                    res.pieces.push_back(std::move(piece));
                                }
                            }
                        }
                    }
                }
            } catch (...) {
#pragma omp critical(bolt_pieces_failure)
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        for (long t = 0; t < task_count; ++t) {
            Result& res = results[static_cast<std::size_t>(t)];
            const int fi = itf.face_index(tasks[static_cast<std::size_t>(t)].c, tasks[static_cast<std::size_t>(t)].f);
            itf.counts.grid_cells += res.grid_cells;
            for (const DroppedPiece& d : res.dropped) {
                itf.dropped.push_back(d);
            }
            for (std::size_t i = 0; i < res.pieces.size(); ++i) {
                itf.grid[fi][res.cells[i]].push_back(static_cast<int>(itf.pieces.size()));
                itf.pieces.push_back(std::move(res.pieces[i]));
            }
        }
    }

    void twins(Interface& itf) {
        itf.twin.assign(itf.pieces.size(), -1);
        std::vector<std::vector<int>> by_part(itf.parts.size());
        for (int i = 0; i < static_cast<int>(itf.pieces.size()); ++i) {
            by_part[itf.pieces[i].part].push_back(i);
        }
        // A piece and its twin both belong to this part, including the area write.
        assembly_parallel::run(itf.parts.size(), [&](std::size_t pid) {
            const Part& p = itf.parts[pid];
            if (!p.shared) {
                return;
            }
            const PlaneCoords pa = itf.plane(p.cell_a, p.face_a), pb = itf.plane(p.cell_b, p.face_b);
            std::vector<int> side_a, side_b;
            for (const int i : by_part[pid]) {
                (itf.pieces[i].cell == p.cell_a ? side_a : side_b).push_back(i);
            }
            std::vector<ConvexSet> b_in_a;
            std::vector<Vec2> blo, bhi;
            for (const int j : side_b) {
                b_in_a.push_back(carry(itf.pieces[j].polygons, pb, pa));
                Vec2 lo, hi;
                set_bounds(b_in_a.back(), lo, hi);
                blo.push_back(lo);
                bhi.push_back(hi);
            }
            for (const int i : side_a) {
                Vec2 alo, ahi;
                set_bounds(itf.pieces[i].polygons, alo, ahi);
                for (std::size_t jj = 0; jj < side_b.size(); ++jj) {
                    if (!boxes_overlap(alo, ahi, blo[jj], bhi[jj])) {
                        continue;
                    }
                    const int j = side_b[jj];
                    const Real common = area(intersect(itf.pieces[i].polygons, b_in_a[jj])) * face_scale(pa);
                    // Two pieces are the same piece or share no area (touching along an
                    // edge): half of the smaller one's area separates the two cases.
                    if (common < TWIN_SHARE * std::min(itf.pieces[i].area, itf.pieces[j].area)) {
                        continue;
                    }
                    if (itf.twin[i] >= 0 || itf.twin[j] >= 0) {
                        throw std::logic_error("common pieces: a piece of part " + std::to_string(pid) +
                                               " has two twins");
                    }
                    itf.twin[i] = j;
                    itf.twin[j] = i;
                }
            }
            for (const int i : by_part[pid]) {
                if (itf.twin[i] < 0) {
                    throw std::logic_error("common pieces: piece " + std::to_string(i) + " of part " +
                                           std::to_string(pid) + " has no twin");
                }
            }
            for (const int i : side_a) {
                itf.pieces[itf.twin[i]].area = itf.pieces[i].area;
            }
        });
    }

}  // namespace bolt::interface_build
