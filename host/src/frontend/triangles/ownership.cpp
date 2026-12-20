#include "bolt/frontend/triangles/ownership.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/geometry/region.hpp"

#include "../../geometry/load_options.hpp"
#include "../../geometry/load_boxes.hpp"
#include "../../geometry/load_check.hpp"
#include "../../geometry/load_overlap.hpp"
#include "../../geometry/load_groups.hpp"

namespace bolt {

    namespace {

        // The share of a triangle's area that no region may own: a surface in the empty space, or
        // lying in a region's face and looking into it with no region across (section 2, A3), is
        // more than this of the triangle and the scene is refused. Below it the area is a strip
        // of the cut's own rounding (a regions file made in single precision) and is reported.
        // A share of the triangle, not a length: the kind's own threshold.
        constexpr Real UNOWNED_SHARE = 1e-3;

        // The signed distance of the local point l beyond face f's plane (outward
        // positive).
        Real beyond(const Region& r, int f, const Local& l) {
            if (!r.is_box()) {
                const RegionPlane& p = r.planes[static_cast<std::size_t>(f)];
                return dot(p.normal, Vec3{l[0], l[1], l[2]} - p.point);
            }
            const int a = f / 2;
            return ((f % 2 == 1) ? l[a] : -l[a]) - r.half[a];
        }

        // A face as the two cells that share it see it: ONE plane. A face is shared by exactly two cells, so whether a
        // triangle lies in its plane is one fact about the triangle and the plane, and both regions must reach the same
        // answer bit for bit. The regions' own planes of one face differ by the rounding of the file (two boxes written
        // 2.7 and 2.6999998), so each face carries the plane of the CANONICAL member of its group of faces across (the
        // faces_across relation, closed transitively: the group's least (region, face)) and the sign that turns the
        // canonical normal into this face's outward one. The signed distance of a point to the face is then
        // sign x dot(canonical normal, p - canonical point): the same number from both sides up to the sign, which is
        // exact. A face with no face across is its own group (exposed: the empty space owns nothing and needs no twin).
        struct FacePlane {
            Vec3 normal, point;
            Real sign = 1.0;
            // The size S of the coordinates of the scene (0: unknown, the triangle's and the plane's own: see
            // coordinate_size): one number for every face, so that triangles of one modelled offset are all in or all
            // out of a plane and the two cells of a face have the same tolerance.
            Real size = 0.0;
        };
        using RegionPlanes = std::vector<FacePlane>;

        // The largest |coordinate| of the triangles' corners (as plane_groups takes it).
        Real triangles_size(const Scene& s) {
            Real size = 0.0;
            const std::size_t n = s.triangles.size();
#pragma omp parallel for schedule(static) reduction(max : size) if (n > 1024)
            for (std::size_t i = 0; i < n; ++i) {
                for (const Vec3& p : s.triangles[i].p) {
                    size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                }
            }
            return size;
        }

        std::vector<RegionPlanes> canonical_planes(const Scene& scene, const TrianglesSize& size_of = {}) {
            const std::vector<Region>& regions = scene.regions;
            const FacesAcross across = faces_across(regions);
            // S of the scene: the triangles' size, and the largest |coordinate| of the regions' planes' points.
            Real size = size_of ? size_of(scene) : triangles_size(scene);
            for (const Region& r : regions) {
                for (int f = 0; f < r.face_count(); ++f) {
                    const Vec3 q = r.plane(f).point;
                    size = std::max({size, std::abs(q.x), std::abs(q.y), std::abs(q.z)});
                }
            }
            std::vector<std::size_t> first(regions.size() + 1, 0);
            for (std::size_t r = 0; r < regions.size(); ++r) {
                first[r + 1] = first[r] + static_cast<std::size_t>(regions[r].face_count());
            }
            std::vector<std::size_t> parent(first.back());
            for (std::size_t k = 0; k < parent.size(); ++k) {
                parent[k] = k;
            }
            auto root = [&](std::size_t k) {
                while (parent[k] != k) {
                    parent[k] = parent[parent[k]];
                    k = parent[k];
                }
                return k;
            };
            for (std::size_t r = 0; r < regions.size(); ++r) {
                for (int f = 0; f < regions[r].face_count(); ++f) {
                    for (const auto& [b, g] : across[r][static_cast<std::size_t>(f)]) {
                        const std::size_t x = root(first[r] + static_cast<std::size_t>(f));
                        const std::size_t y = root(first[static_cast<std::size_t>(b)] + static_cast<std::size_t>(g));
                        parent[std::max(x, y)] = std::min(x, y);
                    }
                }
            }
            std::vector<RegionPlanes> out(regions.size());
            for (std::size_t r = 0; r < regions.size(); ++r) {
                for (int f = 0; f < regions[r].face_count(); ++f) {
                    const Region::Plane own = regions[r].plane(f);
                    FacePlane fp{own.normal, own.point, 1.0, size};
                    const std::size_t id = root(first[r] + static_cast<std::size_t>(f));
                    if (id != first[r] + static_cast<std::size_t>(f)) {
                        // The canonical member's region and face.
                        const std::size_t cr = static_cast<std::size_t>(
                            std::upper_bound(first.begin(), first.end(), id) - first.begin() - 1);
                        const Region::Plane c = regions[cr].plane(static_cast<int>(id - first[cr]));
                        // Two faces are one plane for the classification only where their planes agree to the rounding
                        // of the data (the tolerance of "lies in the plane": a face written 2.7 here and 2.6999998
                        // there): the faces-across relation is far coarser (a fraction of the region's scale), and two
                        // planes a modelled gap apart (a block 10 micrometres above its pedestal) are two planes, each
                        // cell classifying against its own. A chain of faces across may also drift from the canonical
                        // one: a member that is not within the tolerance of it keeps its own.
                        if (std::abs(dot(own.point - c.point, c.normal)) <= numerics().owner_face_plane * size) {
                            fp = {c.normal, c.point, dot(own.normal, c.normal) >= 0.0 ? Real(1.0) : Real(-1.0), size};
                        }
                    }
                    out[r].push_back(fp);
                }
            }
            return out;
        }

        // The planes of one region alone (each face its own group): for a caller that has the region and no scene.
        RegionPlanes own_planes(const Region& r) {
            RegionPlanes out;
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane p = r.plane(f);
                out.push_back({p.normal, p.point, 1.0, 0.0});
            }
            return out;
        }

        // The signed distance of the world point v beyond face f's plane (outward positive), in world coordinates.
        Real face_distance(const FacePlane& p, Vec3 v) {
            return p.sign * dot(p.normal, v - p.point);
        }

        // The size S of the coordinates the distance of triangle p to a face's plane is computed from: the scene's
        // largest |coordinate| (the cube of side 2 S that holds the triangles and the regions' planes: what the entry's
        // derivation assumes and what the plane grouping takes), the same for every face of the scene, so that the two
        // cells of a face have one tolerance and the triangles of one modelled offset are classified alike. Without a
        // scene (face_lying_in of a region alone) the largest |coordinate| of the triangle's corners and the plane's
        // point: the numbers the difference p - point is made of.
        Real coordinate_size(const FacePlane& plane, const std::array<Vec3, 3>& p) {
            if (plane.size > 0.0) {
                return plane.size;
            }
            Real size = std::max({std::abs(plane.point.x), std::abs(plane.point.y), std::abs(plane.point.z)});
            for (const Vec3& v : p) {
                size = std::max({size, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
            }
            return size;
        }

        // The tolerance of a distance of triangle p to a face's plane: numerics' owner_face_plane times the size of
        // the coordinates the distance is computed from. The entry is a bound of the ROUNDING of such a distance
        // relative to that size, so it does not grow with the triangle (a long triangle's distance is no less exact
        // than a short one's) nor with the region. A surface within the tolerance of a face's plane lies in it; one
        // farther is a surface of the cell, however large. Valid where the tolerance is below the region's
        // half-thickness (own_scene refuses a triangle that lies within it of a face of a thinner region: the planes
        // of its faces are then not told apart).
        Real plane_tol(const FacePlane& plane, const std::array<Vec3, 3>& p) {
            return numerics().owner_face_plane * coordinate_size(plane, p);
        }

        // Half the region's thickness: the least distance from its centre to a face's plane.
        Real half_thickness(const Region& r) {
            Real least = std::numeric_limits<Real>::infinity();
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane plane = r.plane(f);
                least = std::min(least, dot(plane.normal, plane.point - r.centre));
            }
            return least;
        }

        // The face of the region (its planes) whose plane holds the whole triangle (the least such face when an edge
        // of the region holds it in two), or -1; *tol the tolerance of that face.
        int face_holding(const RegionPlanes& planes, const std::array<Vec3, 3>& p, Real* tol) {
            for (std::size_t f = 0; f < planes.size(); ++f) {
                const Real t = plane_tol(planes[f], p);
                bool all = true;
                for (int k = 0; k < 3 && all; ++k) {
                    all = std::abs(face_distance(planes[f], p[k])) <= t;
                }
                if (all) {
                    *tol = t;
                    return static_cast<int>(f);
                }
            }
            return -1;
        }

        // Whether the triangle lies wholly beyond one of the region's planes, by more than twice the tolerance of the
        // clipping (the second one for the rounding of the points the earlier planes cut): the clipping to the region
        // then leaves nothing of it.
        bool wholly_beyond(const Region& r, const RegionPlanes& planes, const std::array<Vec3, 3>& p) {
            const Local l[3] = {region_local(r, p[0]), region_local(r, p[1]), region_local(r, p[2])};
            for (int f = 0; f < r.face_count(); ++f) {
                const Real far = 2 * plane_tol(planes[static_cast<std::size_t>(f)], p);
                if (beyond(r, f, l[0]) > far && beyond(r, f, l[1]) > far && beyond(r, f, l[2]) > far) {
                    return true;
                }
            }
            return false;
        }

        // The polygon clipped to the inside of face f's plane: points within tol of the
        // plane are inside and are never cut. Sets *cut when a corner lay outside.
        std::vector<Vec3> clip(const std::vector<Vec3>& poly, const Region& r, int f, Real tol, bool* cut) {
            std::vector<Vec3> out;
            const std::size_t n = poly.size();
            std::vector<Real> d(n);
            for (std::size_t k = 0; k < n; ++k) {
                d[k] = beyond(r, f, region_local(r, poly[k]));
                if (d[k] > tol) {
                    *cut = true;
                }
            }
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t j = (k + 1) % n;
                if (d[k] <= tol) {
                    out.push_back(poly[k]);
                }
                if ((d[k] < -tol && d[j] > tol) || (d[k] > tol && d[j] < -tol)) {
                    out.push_back(poly[k] + (d[k] / (d[k] - d[j])) * (poly[j] - poly[k]));
                }
            }
            return out;
        }

    }  // namespace

    std::vector<int> plane_groups(const Scene& s) {
        guard::CellScope scope;
        Real size = 0.0;
        for (const Triangle& t : s.triangles) {
            for (const Vec3& p : t.p) {
                size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
        }
        const Real tol = numerics().plane_group_distance * size;
        const std::size_t n = s.triangles.size();
        std::vector<int> group(n, -1);
        std::vector<Frame> frames(n);
#pragma omp parallel if (n > 1024)
        {
            {
                guard::CellScope cell;
#pragma omp for schedule(static)
                for (std::size_t i = 0; i < n; ++i) {
                    frames[i] = triangle_frame(s.triangles[i].p);
                }
            }
            guard::flush();
        }
        // Candidates by normal: |m_i . m_j| >= 1 - plane_group_normal puts m_j within
        // sqrt(2 plane_group_normal) of m_i or of -m_i, so the cells of a grid of
        // plane_group_grid (larger) next to theirs hold every candidate; the greedy
        // rule over them is the one over all pairs (the same groups).
        const Real cell = numerics().plane_group_grid;
        const auto index = [&](Real x) { return static_cast<std::int64_t>(std::floor(x / cell)); };
        // The cell's three numbers in one: 21 bits each, more than 2 / plane_group_grid needs in either type.
        const auto key = [](std::int64_t x, std::int64_t y, std::int64_t z) {
            constexpr std::int64_t HALF = std::int64_t(1) << 20;
            return static_cast<std::uint64_t>(x + HALF) << 42 | static_cast<std::uint64_t>(y + HALF) << 21 |
                   static_cast<std::uint64_t>(z + HALF);
        };
        // The triangles of a cell, by the offset of their first corner along the cell's own normal: those of one plane
        // lie next to each other.
        struct Normals {
            Vec3 m;
            // Its triangles: those of `offsets` from begin to end.
            std::size_t begin = 0, end = 0;
        };
        std::unordered_map<std::uint64_t, int> number_of;
        number_of.reserve(n);
        std::vector<Normals> normals;
        std::vector<int> cell_of(n);
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3 m = frames[i].m;
            const auto [at, made] =
                number_of.try_emplace(key(index(m.x), index(m.y), index(m.z)), static_cast<int>(normals.size()));
            if (made) {
                normals.push_back({m});
            }
            cell_of[i] = at->second;
            ++normals[static_cast<std::size_t>(at->second)].end;
        }
        std::size_t total = 0;
        for (Normals& c : normals) {
            c.begin = total;
            total += c.end;
            c.end = c.begin;
        }
        std::vector<std::pair<Real, int>> offsets(n);
        for (std::size_t i = 0; i < n; ++i) {
            Normals& c = normals[static_cast<std::size_t>(cell_of[i])];
            offsets[c.end++] = {dot(s.triangles[i].p[0], c.m), static_cast<int>(i)};
        }
        const auto at_offset = [&](std::size_t i) { return offsets.begin() + static_cast<std::ptrdiff_t>(i); };
#pragma omp parallel for schedule(dynamic, 64) if (n > 1024)
        for (std::size_t k = 0; k < normals.size(); ++k) {
            std::sort(at_offset(normals[k].begin), at_offset(normals[k].end));
        }
        // The largest distance of two corners: the diagonal of the cube of side 2 size.
        const Real diagonal = 2 * std::sqrt(Real(3)) * size;
        int count = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (group[i] >= 0) {
                continue;
            }
            group[i] = count;
            const Vec3 m = frames[i].m, o = s.triangles[i].p[0];
            const auto take = [&](std::size_t j) {
                if (j <= i || group[j] >= 0 || std::abs(dot(frames[j].m, m)) < 1.0 - numerics().plane_group_normal) {
                    return;
                }
                bool in = true;
                for (const Vec3& p : s.triangles[j].p) {
                    in = in && std::abs(dot(p - o, m)) <= tol;
                }
                if (in) {
                    group[j] = count;
                }
            };
            for (const Vec3 v : {m, -1.0 * m}) {
                for (std::int64_t a = index(v.x) - 1; a <= index(v.x) + 1; ++a) {
                    for (std::int64_t b = index(v.y) - 1; b <= index(v.y) + 1; ++b) {
                        for (std::int64_t d = index(v.z) - 1; d <= index(v.z) + 1; ++d) {
                            const auto it = number_of.find(key(a, b, d));
                            if (it == number_of.end()) {
                                continue;
                            }
                            // A corner within tol of the plane of i has an offset within this of o's (the normals
                            // differ by v - c.m; the second tol is for the rounding of the offsets).
                            const Normals& c = normals[static_cast<std::size_t>(it->second)];
                            const Real at = dot(o, c.m), window = 2 * tol + diagonal * length(v - c.m);
                            for (auto q = std::lower_bound(at_offset(c.begin), at_offset(c.end),
                                                           std::pair<Real, int>{at - window, -1});
                                 q != at_offset(c.end) && q->first <= at + window; ++q) {
                                take(static_cast<std::size_t>(q->second));
                            }
                        }
                    }
                }
            }
            ++count;
        }
        return group;
    }

    namespace {

        // refuse_invalid with the scene's plane_groups.
        void refuse_invalid(const Scene& s, const std::vector<int>& plane, const TwiceCheck& none_twice = {}) {
            guard::CellScope scope;
            for (std::size_t m = 0; m < s.materials.size(); ++m) {
                const Colour r = s.materials[m].rho;
                for (const Real v : {r.x, r.y, r.z}) {
                    if (!(v >= 0.0 && v < 1.0)) {
                        throw std::invalid_argument("scene " + s.name + ": material " + std::to_string(m) +
                                                    " has an albedo outside [0, 1) (" + std::to_string(v) + ")");
                    }
                }
            }
            if (none_twice && none_twice(s, plane)) {
                return;
            }
            if (plane.empty() && !s.triangles.empty()) {
                refuse_invalid(s, load::enabled() ? load::groups(s) : plane_groups(s));
                return;
            }
            // The load path's own check of the planes (BOLT_FAST_LOAD): the same refusals.
            if (load::enabled()) {
                return load::validate_planes(s, plane);
            }
            // The triangles plane after plane, each plane's in their order: those of plane g from first_of[g].
            const int planes = plane.empty() ? 0 : *std::max_element(plane.begin(), plane.end()) + 1;
            std::vector<std::size_t> first_of(static_cast<std::size_t>(planes) + 1, 0);
            for (const int g : plane) {
                ++first_of[static_cast<std::size_t>(g) + 1];
            }
            for (std::size_t g = 0; g < static_cast<std::size_t>(planes); ++g) {
                first_of[g + 1] += first_of[g];
            }
            std::vector<int> members(plane.size());
            {
                std::vector<std::size_t> next = first_of;
                for (std::size_t i = 0; i < plane.size(); ++i) {
                    members[next[static_cast<std::size_t>(plane[i])]++] = static_cast<int>(i);
                }
            }
            // The box of every triangle, grown so that two triangles of one plane whose boxes are apart do not overlap
            // in it, whichever of the two normals the plane is taken with.
            struct Box {
                std::array<Real, 3> lo, hi;
            };
            const std::size_t n = s.triangles.size();
            std::vector<Box> box(n);
            Real size = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto& p = s.triangles[i].p;
                box[i] = {{std::min({p[0].x, p[1].x, p[2].x}), std::min({p[0].y, p[1].y, p[2].y}),
                           std::min({p[0].z, p[1].z, p[2].z})},
                          {std::max({p[0].x, p[1].x, p[2].x}), std::max({p[0].y, p[1].y, p[2].y}),
                           std::max({p[0].z, p[1].z, p[2].z})}};
                for (std::size_t k = 0; k < 3; ++k) {
                    size = std::max({size, std::abs(box[i].lo[k]), std::abs(box[i].hi[k])});
                }
            }
            const Real grown = 2 * numerics().plane_group_distance * size;
            for (Box& b : box) {
                for (std::size_t k = 0; k < 3; ++k) {
                    b.lo[k] -= grown;
                    b.hi[k] += grown;
                }
            }
            auto overlap = [&](int a, int b) {
                const auto& ta = s.triangles[static_cast<std::size_t>(a)].p;
                const auto& tb = s.triangles[static_cast<std::size_t>(b)].p;
                const Frame fa = triangle_frame(ta);
                if (dot(triangle_frame(tb).m, fa.m) <= 0.0) {
                    return false;  // facing the other way: each just behind its plane
                }
                auto flat = [&](const std::array<Vec3, 3>& t) {
                    Polygon q;
                    for (const Vec3& v : t) {
                        q.push_back({dot(v - ta[0], fa.t1), dot(v - ta[0], fa.t2)});
                    }
                    return counter_clockwise(q);
                };
                const Polygon pa = flat(ta), pb = flat(tb);
                return area(intersect_convex(pa, pb)) > numerics().surface_twice_overlap * std::min(area(pa), area(pb));
            };
            // The pairs of each plane whose boxes meet, by a sweep along the longest side of the plane's box; of those
            // that overlap, the first by its plane and then by its triangles. The planes are sorted, and then the
            // places of the sweeps are swept, by several threads: a plane may hold most of the triangles.
            std::vector<std::size_t> axis_of(static_cast<std::size_t>(planes), 0);
            using Twice = std::pair<int, std::pair<int, int>>;
            const Twice none{planes, {-1, -1}};
            Twice first = none;
#pragma omp parallel if (n > 1024)
            {
                {
                    guard::CellScope cell;
#pragma omp for schedule(dynamic, 64)
                    for (int g = 0; g < planes; ++g) {
                        const auto begin = members.begin() + static_cast<std::ptrdiff_t>(first_of[g]),
                                   end = members.begin() + static_cast<std::ptrdiff_t>(first_of[g + 1]);
                        Box all = box[static_cast<std::size_t>(*begin)];
                        for (auto at = begin; at != end; ++at) {
                            const Box& b = box[static_cast<std::size_t>(*at)];
                            for (std::size_t k = 0; k < 3; ++k) {
                                all.lo[k] = std::min(all.lo[k], b.lo[k]);
                                all.hi[k] = std::max(all.hi[k], b.hi[k]);
                            }
                        }
                        std::size_t axis = 0;
                        for (std::size_t k = 1; k < 3; ++k) {
                            if (all.hi[k] - all.lo[k] > all.hi[axis] - all.lo[axis]) {
                                axis = k;
                            }
                        }
                        axis_of[static_cast<std::size_t>(g)] = axis;
                        std::sort(begin, end, [&](int a, int b) {
                            const Real x = box[static_cast<std::size_t>(a)].lo[axis],
                                       y = box[static_cast<std::size_t>(b)].lo[axis];
                            return x < y || (x == y && a < b);
                        });
                    }
                    Twice mine = none;
#pragma omp for schedule(dynamic, 256)
                    for (std::size_t a = 0; a < n; ++a) {
                        const int g = plane[static_cast<std::size_t>(members[a])];
                        if (g > mine.first) {
                            continue;
                        }
                        const std::size_t axis = axis_of[static_cast<std::size_t>(g)],
                                          end = first_of[static_cast<std::size_t>(g) + 1];
                        const Box& ba = box[static_cast<std::size_t>(members[a])];
                        for (std::size_t b = a + 1; b < end; ++b) {
                            const Box& bb = box[static_cast<std::size_t>(members[b])];
                            if (bb.lo[axis] > ba.hi[axis]) {
                                break;
                            }
                            bool apart = false;
                            for (std::size_t k = 0; k < 3; ++k) {
                                apart = apart || bb.lo[k] > ba.hi[k] || ba.lo[k] > bb.hi[k];
                            }
                            const std::pair<int, int> pair = std::minmax({members[a], members[b]});
                            if (!apart && Twice{g, pair} < mine && overlap(pair.first, pair.second)) {
                                mine = {g, pair};
                            }
                        }
                    }
#pragma omp critical(refuse_invalid_first)
                    first = std::min(first, mine);
                }
                guard::flush();
            }
            if (first.first < planes) {
                throw std::invalid_argument("scene " + s.name + ": triangles " + std::to_string(first.second.first) +
                                            " and " + std::to_string(first.second.second) +
                                            " lie in one plane, face the same way and overlap: one "
                                            "surface given twice");
            }
        }

    }  // namespace

    void refuse_invalid(const Scene& s) {
        refuse_invalid(s, plane_groups(s));
    }

    void refuse_overlapping_regions(const Scene& s) {
        const std::size_t count = s.regions.size();
        // Each region as the planes of its faces (outward normal n, offset d = n . point), its
        // scale and the box of its corners.
        struct Planes {
            std::vector<Vec3> n;
            std::vector<Real> d;
            Real scale = 0.0;
            Vec3 lo{}, hi{};
        };
        std::vector<Planes> all(count);
        for (std::size_t i = 0; i < count; ++i) {
            const Region& r = s.regions[i];
            Planes& pl = all[i];
            pl.scale = region_scale(r);
            bool first = true;
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane plane = r.plane(f);
                pl.n.push_back(plane.normal);
                pl.d.push_back(dot(plane.normal, plane.point));
                for (const Vec3& v : r.polygon(f)) {
                    pl.lo = first ? v : Vec3{std::min(pl.lo.x, v.x), std::min(pl.lo.y, v.y), std::min(pl.lo.z, v.z)};
                    pl.hi = first ? v : Vec3{std::max(pl.hi.x, v.x), std::max(pl.hi.y, v.y), std::max(pl.hi.z, v.z)};
                    first = false;
                }
            }
        }
        for (std::size_t a = 0; a < count; ++a) {
            for (std::size_t b = a + 1; b < count; ++b) {
                const Planes& A = all[a];
                const Planes& B = all[b];
                const Real scale = std::max(A.scale, B.scale);
                const Real on = numerics().region_corner_distance * scale;
                // Boxes of the corners that do not overlap by more than rounding: no volume.
                if (!(A.lo.x < B.hi.x - on && B.lo.x < A.hi.x - on && A.lo.y < B.hi.y - on && B.lo.y < A.hi.y - on &&
                      A.lo.z < B.hi.z - on && B.lo.z < A.hi.z - on)) {
                    continue;
                }
                // The intersection of two convex regions is the convex polyhedron of all the
                // planes: its corners are the points where three planes meet and every plane
                // holds (to rounding). It has a positive volume iff its corners span space.
                std::vector<Vec3> n = A.n;
                std::vector<Real> d = A.d;
                n.insert(n.end(), B.n.begin(), B.n.end());
                d.insert(d.end(), B.d.begin(), B.d.end());
                std::vector<Vec3> corners;
                for (std::size_t i = 0; i < n.size(); ++i) {
                    for (std::size_t j = i + 1; j < n.size(); ++j) {
                        const Vec3 nij = cross(n[i], n[j]);
                        for (std::size_t k = j + 1; k < n.size(); ++k) {
                            const Real det = dot(n[k], nij);
                            if (!(std::abs(det) > numerics().region_corner_determinant)) {
                                continue;
                            }
                            const Vec3 x =
                                (1.0 / det) * (d[i] * cross(n[j], n[k]) + d[j] * cross(n[k], n[i]) + d[k] * nij);
                            bool holds = true;
                            for (std::size_t p = 0; p < n.size() && holds; ++p) {
                                holds = dot(n[p], x) - d[p] <= on;
                            }
                            if (holds) {
                                corners.push_back(x);
                            }
                        }
                    }
                }
                if (corners.size() < 4) {
                    continue;
                }
                // The largest tetrahedron the corners make, by the farthest corner from the
                // first, the farthest from that line, then the farthest from that plane.
                const Vec3 p0 = corners[0];
                Vec3 p1 = p0, p2 = p0;
                Real best = 0.0;
                for (const Vec3& c : corners) {
                    if (length(c - p0) > best) {
                        best = length(c - p0);
                        p1 = c;
                    }
                }
                best = 0.0;
                for (const Vec3& c : corners) {
                    const Real v = length(cross(p1 - p0, c - p0));
                    if (v > best) {
                        best = v;
                        p2 = c;
                    }
                }
                Real volume = 0.0;
                for (const Vec3& c : corners) {
                    volume = std::max<Real>(volume, std::abs(dot(c - p0, cross(p1 - p0, p2 - p0))) / 6.0);
                }
                const Real small = std::min(A.scale, B.scale);
                if (volume > numerics().region_overlap_volume * small * small * small) {
                    const auto named = [&](std::size_t i) {
                        return "region " + std::to_string(i) + " (" + s.regions[i].name + ")";
                    };
                    throw std::invalid_argument("scene " + s.name + ": " + named(a) + " and " + named(b) +
                                                " overlap in a positive volume: two intersecting volumes are not a "
                                                "legal framing (every surface point has one owner); regions may "
                                                "touch in a face");
                }
            }
        }
    }

    namespace {

        // The question of the cut (CutScene) from the regions' canonical planes.
        CutScene cut_scene(const Scene& s, const std::vector<RegionPlanes>& planes,
                           const std::vector<Real>& thickness) {
            CutScene out{s, {}, {}, 0.0, numerics().owned_sliver, UNOWNED_SHARE};
            for (std::size_t ri = 0; ri < s.regions.size(); ++ri) {
                const Region& r = s.regions[ri];
                out.tolerance = numerics().owner_face_plane * planes[ri].front().size;
                out.regions.push_back(
                    {static_cast<int>(out.faces.size()), r.face_count(), !(out.tolerance < thickness[ri])});
                for (int f = 0; f < r.face_count(); ++f) {
                    const FacePlane& shared = planes[ri][static_cast<std::size_t>(f)];
                    CutFace face{shared.normal, shared.point, r.centre, {}, r.face(f).normal, shared.sign, 1.0, 0.0};
                    if (r.is_box()) {
                        face.along = r.axis[static_cast<std::size_t>(f / 2)];
                        face.turn = f % 2 == 1 ? 1.0 : -1.0;
                        face.half = r.half[f / 2];
                    } else {
                        face.base = r.planes[static_cast<std::size_t>(f)].point;
                        face.along = r.planes[static_cast<std::size_t>(f)].normal;
                    }
                    out.faces.push_back(face);
                }
            }
            return out;
        }

    }  // namespace

    // `fast`: the load path of BOLT_FAST_LOAD (the planes grouped by load::groups, a triangle strictly inside one
    // region and clear of the others' boxes owned whole without the clipping).
    static Ownership own_scene_made(const Scene& s, const PlaneGrouper& grouper, const CutMaker& cut_maker,
                                    const TwiceCheck& none_twice, const TrianglesSize& size_of, bool fast) {
        refuse_overlapping_regions(s);
        guard::CellScope scope;
        // The cut asked for outside, beside the grouping.
        TriangleCut given;
        std::vector<RegionPlanes> planes;
        std::vector<Real> thickness;
        const auto measure = [&]() {
            planes = canonical_planes(s, size_of);
            for (const Region& r : s.regions) {
                thickness.push_back(half_thickness(r));
            }
        };
        std::future<bool> giving;
        if (cut_maker && !s.regions.empty()) {
            giving = std::async(std::launch::async, [&]() {
                measure();
                return cut_maker(cut_scene(s, planes, thickness), given);
            });
        }
        std::vector<int> plane;
        if (!(grouper && grouper(s, plane))) {
            plane = fast ? load::groups(s) : plane_groups(s);
        }
        if (fast && load::session) {
            load::session->groups = load::session->lap();
        }
        refuse_invalid(s, plane, none_twice);
        if (fast && load::session) {
            load::session->overlap = load::session->lap();
        }
        const bool asked = giving.valid(), made = asked && giving.get();
        if (!asked) {
            measure();
        }
        if (plane.empty() && !(made && given.keep)) {
            plane = fast ? load::groups(s) : plane_groups(s);
        }
        Ownership own;
        own.cells.resize(s.regions.size());
        // The pieces of two-sided triangles that lie in a face: the triangle, the region and index of the piece, the
        // side it is (turned over: the back of the triangle's front) and its polygon in the triangle's plane.
        struct Side {
            std::size_t triangle, region, index;
            bool flipped;
            Polygon poly;
        };
        std::vector<Side> sides;
        const std::size_t n = s.triangles.size();
        if (!given.accounted) {
            own.owned_area.assign(n, 0.0);
            own.area.assign(n, 0.0);
            own.dropped_area.assign(n, 0.0);
        }
        // Runs of triangles, each cut by one thread; the runs are put together in the triangles' order.
        struct Cut {
            std::vector<std::pair<std::size_t, Piece>> pieces;  // the region and the piece
            std::vector<std::pair<std::size_t, Side>> sides;    // the place in `pieces` and the side
            std::exception_ptr failure;
        };
        // The piece `part` of triangle i in region ri, whose side it owns lies in `face` (-1: in none).
        const auto piece_of = [&](std::size_t i, std::size_t ri, int face, const Frame& frame,
                                  const std::array<Vec3, 3>& part, Real a) {
            const Triangle& tri = s.triangles[i];
            const Region& r = s.regions[ri];
            Piece pc;
            pc.triangle = static_cast<int>(i);
            pc.p = part;
            pc.frame = frame;
            pc.material = tri.material;
            // A two-sided surface in a face is one-sided here (the side that looks
            // out of r); anywhere else both sides are the cell's.
            pc.two_sided = tri.two_sided && face < 0;
            pc.mesh = tri.mesh;
            pc.plane = plane[i];
            pc.face = face;
            pc.area = a;
            if (face >= 0) {
                for (int k = 0; k < 3; ++k) {
                    pc.st[k] = face_coords(r, face, region_local(r, part[k]));
                }
            }
            return pc;
        };
        // The piece in the triangle's own plane coordinates, for the other side's cover (below).
        const auto side_polygon = [&](const Triangle& tri, const Frame& front, const std::array<Vec3, 3>& part) {
            Polygon poly;
            for (const Vec3& v : part) {
                poly.push_back({dot(v - tri.p[0], front.t1), dot(v - tri.p[0], front.t2)});
            }
            return counter_clockwise(poly);
        };
        const auto interior = fast && !made ? load::interiors(s, planes) : std::vector<load::Interior>{};
        const auto cut_triangle = [&](std::size_t i, Cut& out) {
            const Triangle& tri = s.triangles[i];
            const Frame front = triangle_frame(tri.p);
            own.area[i] = triangle_area(tri.p);
            if (!interior.empty() && interior[i].owner >= 0 && own.area[i] > numerics().owned_sliver * own.area[i]) {
                // Strictly inside one cell and clear of every other: the whole triangle is its piece.
                own.owned_area[i] = own.area[i];
                out.pieces.push_back({static_cast<std::size_t>(interior[i].owner),
                                      piece_of(i, static_cast<std::size_t>(interior[i].owner), -1, front, tri.p,
                                               own.area[i])});
                return;
            }
            for (std::size_t ri = 0; ri < s.regions.size(); ++ri) {
                const Region& r = s.regions[ri];
                // A region too thin for the tolerance refuses the triangles in its faces' planes, near or far.
                const bool thin = !(plane_tol(planes[ri].front(), tri.p) < thickness[ri]);
                if (!thin && wholly_beyond(r, planes[ri], tri.p)) {
                    continue;
                }
                if (!thin && !interior.empty() && !(interior[i].possible & (std::uint64_t(1) << ri))) {
                    continue;
                }
                Real tol = 0.0;
                const int face = face_holding(planes[ri], tri.p, &tol);
                if (face >= 0 && !(tol < thickness[ri])) {
                    char numbers[96];
                    std::snprintf(numbers, sizeof numbers, "%.3e) of a face of region ", static_cast<double>(tol));
                    char half[48];
                    std::snprintf(half, sizeof half, "%.3e", static_cast<double>(thickness[ri]));
                    throw std::invalid_argument(
                        "scene " + s.name + ": triangle " + std::to_string(i) +
                        " lies within the rounding of its "
                        "coordinates (" +
                        numbers + std::to_string(ri) + " (" + r.name + "), whose half-thickness is " + half +
                        ": the planes of its faces are not told apart at this size of the coordinates");
                }
                // A surface in a face's plane belongs to the cell its front looks out of; a
                // two-sided one is two one-sided surfaces, its back the one that belongs to
                // the cell its front looks into: for r, the side that looks out of r.
                bool flipped = false;
                if (face >= 0 && dot(front.m, r.face(face).normal) < 0.0) {
                    if (!tri.two_sided) {
                        continue;  // it looks into r: it belongs to the cell across the
                                   // face
                    }
                    flipped = true;
                }
                // The side r owns: the triangle as it is, or turned over (corners 1 and 2
                // swapped: its normal is then the face's outward one).
                const std::array<Vec3, 3> side = flipped ? std::array<Vec3, 3>{tri.p[0], tri.p[2], tri.p[1]} : tri.p;
                const Frame frame = flipped ? triangle_frame(side) : front;
                // The test against the region is made after the clipping to it: a surface in
                // the extended plane of a face that lies outside the region owns nothing here.
                std::vector<Vec3> poly(side.begin(), side.end());
                bool cut = false;
                for (int f = 0; f < r.face_count() && poly.size() >= 3; ++f) {
                    if (f != face) {
                        poly = clip(poly, r, f, plane_tol(planes[ri][static_cast<std::size_t>(f)], tri.p), &cut);
                    }
                }
                if (poly.size() < 3) {
                    continue;
                }
                std::vector<std::array<Vec3, 3>> parts;
                if (!cut) {
                    parts.push_back(side);
                } else {
                    for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                        parts.push_back({poly[0], poly[k], poly[k + 1]});
                    }
                }
                for (const auto& part : parts) {
                    const Real a = triangle_area(part);
                    if (a <= numerics().owned_sliver * own.area[i]) {
                        own.dropped_area[i] += a;
                        continue;
                    }
                    own.owned_area[i] += a;
                    out.pieces.push_back({ri, piece_of(i, ri, face, frame, part, a)});
                    if (face >= 0 && tri.two_sided) {
                        out.sides.push_back(
                            {out.pieces.size() - 1, {i, ri, 0, flipped, side_polygon(tri, front, part)}});
                    }
                }
            }
        };
        if (made) {
            own.owned_area = std::move(given.owned_area);
            own.dropped_area = std::move(given.dropped_area);
            // The place of each piece in its cell, then the pieces by several threads.
            std::vector<std::size_t> place(given.pieces.size()), count(s.regions.size(), 0);
            for (std::size_t k = 0; k < given.pieces.size(); ++k) {
                const CutPiece& c = given.pieces[k];
                const std::size_t ri = static_cast<std::size_t>(c.region), i = static_cast<std::size_t>(c.triangle);
                place[k] = count[ri]++;
                if (c.face >= 0 && s.triangles[i].two_sided) {
                    const Triangle& tri = s.triangles[i];
                    sides.push_back({i, ri, place[k], c.flipped != 0, side_polygon(tri, triangle_frame(tri.p), c.p)});
                }
            }
#pragma omp parallel for if (n > 1024)
            for (std::size_t i = 0; i < own.area.size(); ++i) {
                own.area[i] = triangle_area(s.triangles[i].p);
            }
            if (given.keep) {
                own.kept = given.keep(plane);
                for (std::size_t ri = 0; ri < own.kept->some.size(); ++ri) {
                    const KeptPieces::Some& some = own.kept->some[ri];
                    for (std::size_t k = 0; k < some.pieces.size(); ++k) {
                        const Piece& pc = some.pieces[k];
                        const Triangle& tri = s.triangles[static_cast<std::size_t>(pc.triangle)];
                        if (pc.face >= 0 && tri.two_sided) {
                            const Frame front = triangle_frame(tri.p);
                            sides.push_back({static_cast<std::size_t>(pc.triangle), ri, k,
                                             dot(pc.frame.m, front.m) < 0.0, side_polygon(tri, front, pc.p)});
                        }
                    }
                }
            } else {
                // Room for each cell's pieces, a thread a cell: the first writing of that much memory takes long.
#pragma omp parallel if (given.pieces.size() > 1024)
                {
                    {
                        guard::CellScope cell;
#pragma omp for schedule(dynamic, 1) nowait
                        for (std::size_t ri = 0; ri < count.size(); ++ri) {
                            own.cells[ri].resize(count[ri]);
                        }
                    }
                    guard::flush();
                }
#pragma omp parallel if (n > 1024)
                {
                    {
                        guard::CellScope cell;
#pragma omp for schedule(static)
                        for (std::size_t k = 0; k < given.pieces.size(); ++k) {
                            const CutPiece& c = given.pieces[k];
                            const std::array<Vec3, 3>& p = s.triangles[static_cast<std::size_t>(c.triangle)].p;
                            const Frame frame =
                                triangle_frame(c.flipped != 0 ? std::array<Vec3, 3>{p[0], p[2], p[1]} : p);
                            own.cells[static_cast<std::size_t>(c.region)][place[k]] =
                                piece_of(static_cast<std::size_t>(c.triangle), static_cast<std::size_t>(c.region),
                                         c.face, frame, c.p, c.area);
                        }
                    }
                    guard::flush();
                }
            }
        }
        constexpr std::size_t RUN = 1024;
        std::vector<Cut> cuts(made ? 0 : (n + RUN - 1) / RUN);
#pragma omp parallel if (cuts.size() > 1)
        {
            {
                guard::CellScope cell;
#pragma omp for schedule(dynamic, 1)
                for (std::size_t c = 0; c < cuts.size(); ++c) {
                    try {
                        for (std::size_t i = c * RUN; i < std::min(n, (c + 1) * RUN); ++i) {
                            cut_triangle(i, cuts[c]);
                        }
                    } catch (...) {
                        cuts[c].failure = std::current_exception();
                    }
                }
            }
            guard::flush();
        }
        for (Cut& c : cuts) {
            if (c.failure) {
                std::rethrow_exception(c.failure);
            }
            std::size_t side = 0;
            for (std::size_t k = 0; k < c.pieces.size(); ++k) {
                auto& [region, piece] = c.pieces[k];
                own.cells[region].push_back(std::move(piece));
                if (side < c.sides.size() && c.sides[side].first == k) {
                    c.sides[side].second.index = own.cells[region].size() - 1;
                    sides.push_back(std::move(c.sides[side++].second));
                }
            }
            c = {};
        }
        // The other side of a two-sided surface lying in a face: a piece's side that faces its own cell's interior is
        // the OTHER orientation's piece in the cell across. A piece whose other side is covered (to UNOWNED_SHARE) by
        // the pieces of the opposite orientation of the same triangle in other regions has it owned across; one
        // covered in part is refused (the other side is in part in the empty space: A3, per side).
        std::vector<std::pair<int, int>> across;
        for (const Side& a : sides) {
            Real covered = 0.0;
            for (const Side& b : sides) {
                if (b.triangle == a.triangle && b.region != a.region && b.flipped != a.flipped) {
                    covered += area(intersect_convex(a.poly, b.poly));
                }
            }
            const Real mine = area(a.poly);
            if (covered >= (1.0 - UNOWNED_SHARE) * mine) {
                if (own.kept) {
                    KeptPieces::Some& some = own.kept->some[a.region];
                    some.pieces[a.index].back_across = true;
                    across.push_back({static_cast<int>(a.region), some.place[a.index]});
                } else {
                    own.cells[a.region][a.index].back_across = true;
                }
            } else if (covered > UNOWNED_SHARE * mine) {
                throw std::invalid_argument("scene " + s.name + ": the other side of the two-sided triangle " +
                                            std::to_string(a.triangle) + " lying in a face of region " +
                                            std::to_string(a.region) + " (" + s.regions[a.region].name +
                                            ") is owned by the cell across over " + std::to_string(covered / mine) +
                                            " of the piece only: the rest of that side is in the empty space (A3)");
            }
        }
        if (own.kept) {
            own.kept->mark_back_across(across);
        }
        // Every surface point has an owner (A3): a triangle of which a share above
        // UNOWNED_SHARE is owned by no cell is refused, saying where it lies.
        const std::size_t count_regions = s.regions.size();
        own.unowned_area = given.unowned_sum;
        own.dropped_sum = given.dropped_sum;
        for (std::size_t i = 0; i < own.area.size(); ++i) {
            own.dropped_sum += own.dropped_area[i];
            const Real gap = own.area[i] - own.owned_area[i] - own.dropped_area[i];
            if (!(gap > 0.0)) {
                continue;
            }
            own.unowned_area += gap;
            if (gap <= UNOWNED_SHARE * own.area[i]) {
                continue;
            }
            const Triangle& tri = s.triangles[i];
            const Frame frame = triangle_frame(tri.p);
            std::string where;
            for (std::size_t ri = 0; ri < count_regions; ++ri) {
                const Region& r = s.regions[ri];
                Real tol = 0.0;
                const int face = face_holding(planes[ri], tri.p, &tol);
                if (face >= 0) {
                    where += std::string(where.empty() ? "" : ", ") + "region " + std::to_string(ri) + " (" + r.name +
                             ") face " + std::to_string(face) +
                             (dot(frame.m, r.face(face).normal) < 0.0 ? " (it looks into the region)"
                                                                      : " (it looks out of the region)");
                }
            }
            throw std::invalid_argument(
                "scene " + s.name + ": triangle " + std::to_string(i) + " has " + std::to_string(gap) +
                " of its area " + std::to_string(own.area[i]) +
                " owned by no cell: a surface in the empty space, or lying in a region's face and "
                "looking into the region with no region across, belongs to the empty space, which "
                "owns none (A3); regions whose planes hold it: " +
                (where.empty() ? std::string("none") : where) +
                ". The regions must enclose the surface (a region's face may lie in a surface "
                "only where the surface looks out of the region, or a region lies across)");
        }
        return own;
    }

    Ownership own_scene(const Scene& s, const PlaneGrouper& grouper, const CutMaker& cut_maker,
                        const TwiceCheck& none_twice, const TrianglesSize& size_of) {
        Ownership own = own_scene_made(s, grouper, cut_maker, none_twice, size_of, load::enabled());
        if (load::checking()) {
            // BOLT_FAST_LOAD_CHECK: the same again by the host's own way, compared.
            load::Difference diff;
            diff.compare(own, own_scene_made(s, {}, {}, {}, size_of, false));
            if (load::session) {
                load::session->merge(diff);
            } else {
                diff.report();
            }
        }
        return own;
    }

    namespace {

        // The canonical planes of a scene's regions, kept per thread for the scene last asked: face_lying_in and
        // point_owner_count are asked once a particle's event, and the planes depend on the regions alone. The key is
        // the regions' storage, their count and a sum of their numbers (a scene built in the place of another with the
        // same storage changes the sum).
        const std::vector<RegionPlanes>& scene_planes(const Scene& s) {
            struct Cache {
                const Region* data = nullptr;
                std::size_t count = 0, triangles = 0;
                const Triangle* triangle_data = nullptr;
                Real sum = 0;
                std::vector<RegionPlanes> planes;
            };
            static thread_local Cache cache;
            Real sum = 0;
            for (const Region& r : s.regions) {
                sum += 3.0 * r.centre.x + 5.0 * r.centre.y + 7.0 * r.centre.z + 11.0 * r.half.x + 13.0 * r.half.y +
                       17.0 * r.half.z + 19.0 * static_cast<Real>(r.planes.size());
            }
            if (!s.triangles.empty()) {
                const std::size_t n = s.triangles.size();
                for (const std::size_t k : {std::size_t(0), n / 2, n - 1}) {
                    const Vec3 p = s.triangles[k].p[0];
                    sum += 23.0 * p.x + 29.0 * p.y + 31.0 * p.z;
                }
            }
            if (cache.data != s.regions.data() || cache.count != s.regions.size() || cache.sum != sum ||
                cache.triangle_data != s.triangles.data() || cache.triangles != s.triangles.size()) {
                cache.planes = canonical_planes(s);
                cache.data = s.regions.data();
                cache.count = s.regions.size();
                cache.sum = sum;
                cache.triangle_data = s.triangles.data();
                cache.triangles = s.triangles.size();
            }
            return cache.planes;
        }

        int lying_in(const Region& r, const RegionPlanes& planes, const std::array<Vec3, 3>& p) {
            Real tol = 0.0;
            const int f = face_holding(planes, p, &tol);
            return (f >= 0 && dot(triangle_frame(p).m, r.face(f).normal) > 0.0) ? f : -1;
        }

    }  // namespace

    int face_lying_in(const Region& r, const std::array<Vec3, 3>& p) {
        guard::CellScope scope;
        return lying_in(r, own_planes(r), p);
    }

    int face_lying_in(const Scene& s, int region, const std::array<Vec3, 3>& p) {
        guard::CellScope scope;
        return lying_in(s.regions[static_cast<std::size_t>(region)], scene_planes(s)[static_cast<std::size_t>(region)],
                        p);
    }

    int point_owner_count(const Scene& s, int i, Vec3 p, int* owner) {
        guard::CellScope scope;
        const Triangle& tri = s.triangles[static_cast<std::size_t>(i)];
        const Frame frame = triangle_frame(tri.p);
        const std::vector<RegionPlanes>& planes = scene_planes(s);
        int count = 0;
        for (std::size_t ri = 0; ri < s.regions.size(); ++ri) {
            const Region& r = s.regions[ri];
            bool outside = false, inside = true;
            int on_face = -1, on_count = 0;
            for (int f = 0; f < r.face_count(); ++f) {
                const FacePlane& plane = planes[ri][static_cast<std::size_t>(f)];
                const Real tol = plane_tol(plane, tri.p);
                const Real d = face_distance(plane, p);
                if (d > tol) {
                    outside = true;
                } else if (d >= -tol) {
                    inside = false;
                    on_face = f;
                    ++on_count;
                }
            }
            if (outside) {
                continue;
            }
            if (inside) {
                ++count;
                *owner = static_cast<int>(ri);
                continue;
            }
            Real tol = 0.0;
            const int face = face_holding(planes[ri], tri.p, &tol);
            if (on_count != 1 || face != on_face) {
                return -1;
            }
            // Its front looks out of r, or it is two-sided and its back does.
            if (dot(frame.m, r.face(face).normal) > 0.0 || tri.two_sided) {
                ++count;
                *owner = static_cast<int>(ri);
            }
        }
        return count;
    }

}  // namespace bolt
