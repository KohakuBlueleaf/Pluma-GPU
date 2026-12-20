#include <exception>
#include <algorithm>
#include <array>
#include <cmath>

#include "../assembly_parallel.hpp"
#include "build_stages.hpp"
#include "plane_sets.hpp"
#include "support_difference.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt::interface_build {

    Polygon face_polygon(const Interface& itf, const std::vector<AssemblyCell>& cells, int cell, int face) {
        return cells[cell].face_polygons.empty() ? face_polygon_st(itf.regions[cell], face)
                                                 : cells[cell].face_polygons[face];
    }

    namespace {
        // A small area relative to a large host is not evidence of a sliver.
        // In world units a boundary perturbation d sweeps approximately d times
        // the perimeter. polygon_vertex_merge is twice the vertex error in a
        // unit face coordinate (numerics.cpp). Measure edges from differences,
        // not by subtracting world positions. Keep the area settings as caps.
        Real vertex_error(const PlaneCoords& face) {
            return Real(0.5) * numerics().polygon_vertex_merge *
                   std::sqrt(dot(face.eu, face.eu) + dot(face.ev, face.ev));
        }

        bool resolved(const Polygon& poly, const PlaneCoords& face, Real delta, Real cap) {
            const Real a = area(poly) * face_scale(face);
            if (!(a > 0))
                return false;
            if (a > cap)
                return true;
            Real perimeter = 0;
            Vec2 previous = poly.back();
            for (Vec2 v : poly) {
                const Vec2 edge = v - previous;
                perimeter += length(edge.x * face.eu + edge.y * face.ev);
                previous = v;
            }
            return a > perimeter * delta;
        }
    }  // namespace

    void shared_parts(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        // Shared parts: coplanar faces of opposite normals, their polygons intersected. The
        // candidates are found by plane: faces sorted by their offset along a canonical
        // sign of their normal, each tested only against faces of the other sign within a
        // window of 1e-5 of the scene's size (a superset of the exact test's reach); the
        // pairs are then tested exactly in the order of the regions and faces.
        {
            struct Plane {
                Real offset;
                int sign, c, f;
            };
            std::vector<Plane> planes;
            const Vec3 generic{1.0, 0.6180339887498949, 0.3819660112501051};
            Real scale = 0.0;
            for (int c = 0; c < R; ++c) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = itf.regions[c].face(f);
                    const int sign = dot(rf.normal, generic) >= 0.0 ? 1 : -1;
                    planes.push_back({sign * dot(rf.origin, rf.normal), sign, c, f});
                    scale = std::max({scale, length(rf.eu), length(rf.ev), std::fabs(rf.origin.x),
                                      std::fabs(rf.origin.y), std::fabs(rf.origin.z)});
                }
            }
            std::sort(planes.begin(), planes.end(), [](const Plane& x, const Plane& y) { return x.offset < y.offset; });
            const Real window = numerics().shared_plane_window * scale;
            std::vector<std::array<int, 4>> pairs;
            for (std::size_t i = 0; i < planes.size(); ++i) {
                for (std::size_t j = i + 1; j < planes.size() && planes[j].offset - planes[i].offset <= window; ++j) {
                    const Plane& x = planes[i];
                    const Plane& y = planes[j];
                    if (x.sign == y.sign || x.c == y.c) {
                        continue;
                    }
                    if (x.c < y.c) {
                        pairs.push_back({x.c, y.c, x.f, y.f});
                    } else {
                        pairs.push_back({y.c, x.c, y.f, x.f});
                    }
                }
            }
            std::sort(pairs.begin(), pairs.end());
            itf.counts.face_pairs += static_cast<long>(pairs.size());
            const auto contact = [&](std::size_t i) -> Part {
                const auto [c, c2, f, g] = pairs[i];
                const RegionFace fa = itf.regions[c].face(f);
                const PlaneCoords pa = itf.plane(c, f);
                const Real size = std::max(length(fa.eu), length(fa.ev));
                const RegionFace fb = itf.regions[c2].face(g);
                if (dot(fa.normal, fb.normal) > -1.0 + numerics().shared_normal_opposite) {
                    return {};
                }
                const Real gap = dot(fb.origin - fa.origin, fa.normal);
                const Real sz = std::max(size, std::max(length(fb.eu), length(fb.ev)));
                if (std::fabs(gap) > numerics().shared_plane_gap * sz) {
                    return {};
                }
                // The two faces' polygons intersected, in face a's (s, t).
                Polygon b;
                for (const Vec2 st : face_polygon(itf, cells, c2, g)) {
                    b.push_back(pa.coords(fb.point(st)));
                }
                Polygon shared = intersect_convex(face_polygon(itf, cells, c, f), counter_clockwise(b));
                const PlaneCoords pb = itf.plane(c2, g);
                const Real cap = numerics().shared_part_area * std::max(face_scale(pa), face_scale(pb));
                if (!resolved(shared, pa, std::max(vertex_error(pa), vertex_error(pb)), cap)) {
                    return {};
                }
                Part p;
                p.shared = true;
                p.cell_a = c;
                p.face_a = f;
                p.cell_b = c2;
                p.face_b = g;
                p.region = {shared};
                return p;
            };
            // Bound scratch even if many faces share the same offset. Commit
            // contacts in sorted pair order so every subsequent ID is stable.
            const bool parallel = assembly_parallel::enabled();
            const std::size_t chunk = parallel ? 4096 : 1;
            std::vector<Part> results(std::min(chunk, pairs.size()));
            for (std::size_t start = 0; start < pairs.size(); start += chunk) {
                const auto count = std::min(chunk, pairs.size() - start);
                assembly_parallel::run(count, [&](std::size_t i) { results[i] = contact(start + i); }, parallel);
                for (std::size_t i = 0; i < count; ++i) {
                    Part& p = results[i];
                    if (!p.shared)
                        continue;
                    const int id = static_cast<int>(itf.parts.size());
                    itf.face_parts[itf.face_index(p.cell_a, p.face_a)].push_back(id);
                    itf.face_parts[itf.face_index(p.cell_b, p.face_b)].push_back(id);
                    itf.parts.push_back(std::move(p));
                }
            }
        }
    }

    void exposed_parts(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        // Exposed parts: each face minus its shared parts.
        // (Its own shared parts, in the order they were made.)
        // Each face sees only the preceding shared parts. Append the
        // exposed parts after the jobs finish in cell and face order.
        std::vector<std::vector<Part>> exposed(R);
        assembly_parallel::run(R, [&](int c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const PlaneCoords pc = itf.plane(c, f);
                ConvexSet rest{face_polygon(itf, cells, c, f)};
                const auto& own = itf.face_parts[itf.face_index(c, f)];
                for (const int k : own) {
                    const Part& sp = itf.parts[k];
                    if (sp.cell_a == c && sp.face_a == f) {
                        rest = minus(rest, sp.region);
                    } else if (sp.cell_b == c && sp.face_b == f) {
                        rest = minus(rest, carry(sp.region, itf.plane(sp.cell_a, sp.face_a), pc));
                    }
                }
                const Real cap = numerics().exposed_part_area * face_scale(pc);
                if (area(rest) <= numerics().exposed_part_area &&
                    std::none_of(rest.begin(), rest.end(),
                                 [&](const Polygon& poly) { return resolved(poly, pc, vertex_error(pc), cap); })) {
                    continue;
                }
                Part p;
                p.cell_a = c;
                p.face_a = f;
                p.region = std::move(rest);
                exposed[c].push_back(std::move(p));
            }
        });
        // Each shared part was registered exactly once on each of its two faces.
        itf.counts.shared_scanned += 2 * static_cast<long>(itf.parts.size());
        itf.counts.subtractions += 2 * static_cast<long>(itf.parts.size());
        for (auto& list : exposed) {
            for (auto& p : list) {
                itf.face_parts[itf.face_index(p.cell_a, p.face_a)].push_back(static_cast<int>(itf.parts.size()));
                itf.parts.push_back(std::move(p));
            }
        }
    }

    void open_supports(Interface& itf, const std::vector<AssemblyCell>& cells, const ClassMerger& merger) {
        // Open supports: each part minus the blocked set of side a's face; then divided by
        // the two sides' footprints into contact classes (section 3, M1): neither side's,
        // a's only, b's only, both. A class below `piece_sliver` of the open support
        // (rounding at a footprint's edge) does not exist and is reported as dropped; when
        // one class is left the open support is one class and `classes` stays empty.
        // The difference of two sets: the host's, or (BOLT_GPU_ASSEMBLY2) the one of the device assembly.
        const auto subtract = assembly2::enabled() ? difference : minus;
        // A part needs no other's: a thread a part for its classes; the classes of all parts joined in one
        // batch (merger) or a thread a part; then what each drops listed in the parts' order.
        const int part_count = static_cast<int>(itf.parts.size());
        std::vector<std::vector<DroppedPiece>> dropped(itf.parts.size());
        // The classes of a part with two or more, and those too small to exist.
        std::vector<std::vector<ConvexSet>> classes(itf.parts.size()), lost(itf.parts.size());
        std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1) if (part_count > 1)
        for (int pid = 0; pid < part_count; ++pid) {
            try {
                Part& p = itf.parts[static_cast<std::size_t>(pid)];
                const PlaneCoords pc = itf.plane(p.cell_a, p.face_a);
                const std::vector<ConvexSet>& given = cells[p.cell_a].blocked;
                p.open = subtract(p.region, given.empty() ? ConvexSet{} : given[p.face_a]);
                p.area = area(p.region) * face_scale(pc);
                p.open_area = area(p.open) * face_scale(pc);
                const std::vector<ConvexSet>& own = cells[p.cell_a].footprint;
                ConvexSet fa = own.empty() ? ConvexSet{} : intersect(own[p.face_a], p.region);
                ConvexSet fb;
                if (p.shared) {
                    const std::vector<ConvexSet>& other = cells[p.cell_b].footprint;
                    if (!other.empty()) {
                        fb = intersect(carry(other[p.face_b], itf.plane(p.cell_b, p.face_b), pc), p.region);
                    }
                }
                if (fa.empty() && fb.empty()) {
                    continue;
                }
                std::vector<ConvexSet> all;
                all.push_back(subtract(subtract(p.open, fa), fb));
                all.push_back(subtract(intersect(p.open, fa), fb));
                all.push_back(subtract(intersect(p.open, fb), fa));
                all.push_back(intersect(intersect(p.open, fa), fb));
                const Real open_cells = area(p.open);
                std::vector<ConvexSet> kept;
                std::vector<ConvexSet> slivers;
                for (ConvexSet& c : all) {
                    const Real a = area(c);
                    if (a > numerics().piece_sliver * open_cells) {
                        kept.push_back(std::move(c));
                    } else if (a > 0.0) {
                        slivers.push_back(std::move(c));
                    }
                }
                if (kept.size() < 2) {
                    continue;
                }
                classes[static_cast<std::size_t>(pid)] = std::move(kept);
                lost[static_cast<std::size_t>(pid)] = std::move(slivers);
            } catch (...) {
#pragma omp critical(open_supports_failure)
                failure = std::current_exception();
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        std::vector<ConvexSet*> joined;
        for (std::vector<ConvexSet>& of_part : classes) {
            for (ConvexSet& c : of_part) {
                joined.push_back(&c);
            }
        }
        if (!(merger && merger(joined))) {
            const int set_count = static_cast<int>(joined.size());
#pragma omp parallel for schedule(dynamic, 1) if (set_count > 1)
            for (int k = 0; k < set_count; ++k) {
                *joined[static_cast<std::size_t>(k)] = merge_convex(std::move(*joined[static_cast<std::size_t>(k)]));
            }
        }
        for (int pid = 0; pid < part_count; ++pid) {
            const std::size_t at = static_cast<std::size_t>(pid);
            if (classes[at].empty()) {
                continue;
            }
            Part& p = itf.parts[at];
            const PlaneCoords pc = itf.plane(p.cell_a, p.face_a);
            const int fi = itf.face_index(p.cell_a, p.face_a);
            for (const ConvexSet& c : lost[at]) {
                Vec2 lo, hi;
                set_bounds(c, lo, hi);
                dropped[at].push_back({p.cell_a, p.face_a, pid, interval_of(0.5 * (lo.x + hi.x), itf.face_nu[fi]),
                                       interval_of(0.5 * (lo.y + hi.y), itf.face_nv[fi]), area(c) * face_scale(pc)});
            }
            p.classes = std::move(classes[at]);
        }
        for (const std::vector<DroppedPiece>& of_part : dropped) {
            itf.dropped.insert(itf.dropped.end(), of_part.begin(), of_part.end());
        }
    }

}  // namespace bolt::interface_build
