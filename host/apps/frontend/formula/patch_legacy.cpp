// The original builder's part A of a formula cell's patch shape, VERBATIM from formula_patches.cpp of the pinned
// snapshot (build_shape, up to the parts of the faces' entry pieces), kept so that the check can hold the host's
// refactored part A (patch_clip.hpp) and the device's against it. It is the code before formula-2 with nothing changed
// but its frame: a function that returns part A.
#include "patch_legacy.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace detail {

        namespace {

            std::string key_of(int piece, const std::vector<char>& signs) {
                std::string s(reinterpret_cast<const char*>(&piece), sizeof(int));
                s.append(signs.begin(), signs.end());
                return s;
            }

            std::string entry_key(int piece, int entry) {
                std::string s(reinterpret_cast<const char*>(&piece), sizeof(int));
                s.append(reinterpret_cast<const char*>(&entry), sizeof(int));
                return s;
            }

            struct UnionFind {
                std::vector<int> parent;
                explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
                int find(int a) {
                    while (parent[static_cast<std::size_t>(a)] != a) {
                        parent[static_cast<std::size_t>(a)] =
                            parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
                        a = parent[static_cast<std::size_t>(a)];
                    }
                    return a;
                }
                void join(int a, int b) {
                    a = find(a);
                    b = find(b);
                    if (a != b) {
                        parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
                    }
                }
            };

        }  // namespace

        std::unique_ptr<ShapeA> legacy_shape_a(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                               const CellEntries& entries) {
            auto out = std::make_unique<ShapeA>();
            PatchShape& S = out->shape;
            const int K = geometry.K;
            S.K = K;
            Real scale = 0.0f;
            for (const FaceGeometry& f : geometry.faces) {
                scale = std::max({scale, length(f.eu), length(f.ev)});
            }
            const Real tol = numerics().plane_group_distance * scale;

            // The lattice: the planes of the faces' position grids.
            const auto add_plane = [&](Vec3 n, Vec3 through) {
                n = normalize(n);
                const Real d = dot(n, through);
                for (const Plane3& q : S.planes) {
                    const Real c = dot(n, q.n);
                    if (std::abs(c) >= 1.0f - numerics().plane_group_normal &&
                        std::abs(d - (c > 0.0f ? q.d : -q.d)) <= tol) {
                        return;
                    }
                }
                S.planes.push_back({n, d});
            };
            for (const FaceGeometry& f : geometry.faces) {
                Vec2 lo, hi;
                bounds(f.polygon, lo, hi);
                const Vec3 n = f.normal();
                for (int j = 1; j < f.grid.nu; ++j) {
                    const Real s = lo.x + (hi.x - lo.x) * static_cast<Real>(j) / f.grid.nu;
                    add_plane(cross(f.ev, n), f.point({s, lo.y}));
                }
                for (int j = 1; j < f.grid.nv; ++j) {
                    const Real t = lo.y + (hi.y - lo.y) * static_cast<Real>(j) / f.grid.nv;
                    add_plane(cross(f.eu, n), f.point({lo.x, t}));
                }
            }

            // The fragments. A surface in no face: clipped by the lattice planes that cross it.
            // A part of a clip whose area is a sliver of the triangle's (owned_sliver: below
            // the rounding of the area it is part of) is no fragment of its own: the polygon
            // stays whole, with its larger part, so that no state of a vanishing measure is
            // made where a plane passes through a corner.
            S.crossing.assign(pieces.size(), {});
            S.piece_fragments.assign(pieces.size(), {});
            std::vector<std::vector<char>> box_signs;
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                const Piece& pc = pieces[j];
                if (pc.face >= 0) {
                    continue;
                }
                std::vector<int>& cross_list = S.crossing[j];
                for (std::size_t k = 0; k < S.planes.size(); ++k) {
                    Real lo = S.planes[k].value(pc.p[0]), hi = lo;
                    for (int c = 1; c < 3; ++c) {
                        const Real v = S.planes[k].value(pc.p[static_cast<std::size_t>(c)]);
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                    if (lo < -tol && hi > tol) {
                        cross_list.push_back(static_cast<int>(k));
                    }
                }
                const Poly3 whole{pc.p[0], pc.p[1], pc.p[2]};
                const Real sliver = numerics().owned_sliver * poly_area(whole);
                std::vector<std::pair<Poly3, std::vector<char>>> parts;
                parts.push_back({whole, {}});
                for (const int k : cross_list) {
                    std::vector<std::pair<Poly3, std::vector<char>>> next;
                    for (const auto& [poly, signs] : parts) {
                        Poly3 half[2] = {clip_poly(poly, S.planes[static_cast<std::size_t>(k)], true),
                                         clip_poly(poly, S.planes[static_cast<std::size_t>(k)], false)};
                        const Real part[2] = {half[0].empty() ? Real(0.0f) : poly_area(half[0]),
                                              half[1].empty() ? Real(0.0f) : poly_area(half[1])};
                        if (part[0] <= sliver || part[1] <= sliver) {
                            std::vector<char> s = signs;
                            s.push_back(part[0] >= part[1] ? 1 : -1);
                            next.push_back({poly, std::move(s)});
                            continue;
                        }
                        for (int h = 0; h < 2; ++h) {
                            std::vector<char> s = signs;
                            s.push_back(h == 0 ? 1 : -1);
                            next.push_back({std::move(half[h]), std::move(s)});
                        }
                    }
                    parts = std::move(next);
                }
                for (auto& [poly, signs] : parts) {
                    Fragment f;
                    f.piece = static_cast<int>(j);
                    f.poly = std::move(poly);
                    f.area = poly_area(f.poly);
                    if (!(f.area > 0.0f)) {
                        continue;
                    }
                    f.centroid = poly_centroid(f.poly);
                    f.normal = pc.frame.m;
                    const int index = static_cast<int>(S.fragments.size());
                    S.by_signs[key_of(static_cast<int>(j), signs)] = index;
                    S.piece_fragments[j].push_back(index);
                    S.signs.push_back(signs);
                    std::vector<char> box;
                    for (const Plane3& pl : S.planes) {
                        box.push_back(pl.value(f.centroid) >= -tol ? 1 : -1);
                    }
                    box_signs.push_back(std::move(box));
                    S.fragments.push_back(std::move(f));
                }
            }
            // A surface lying in a face: cut by the face's entry pieces.
            std::vector<std::vector<int>> entry_pieces(geometry.faces.size());
            for (std::size_t e = 0; e < entries.pieces.size(); ++e) {
                entry_pieces[static_cast<std::size_t>(entries.pieces[e].face)].push_back(static_cast<int>(e));
            }
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                const Piece& pc = pieces[j];
                if (pc.face < 0) {
                    continue;
                }
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const Polygon tri = counter_clockwise({pc.st[0], pc.st[1], pc.st[2]});
                const Real sliver = numerics().owned_sliver * area(tri);
                for (const int e : entry_pieces[static_cast<std::size_t>(pc.face)]) {
                    for (const Polygon& cell : entries.pieces[static_cast<std::size_t>(e)].polygons) {
                        const Polygon part = intersect_convex(tri, cell);
                        const Real a2 = part.size() >= 3 ? area(part) : 0.0f;
                        if (!(a2 > sliver)) {
                            // No part, or a sliver of the triangle's area (rounding of the clip
                            // at an entry piece's border): no fragment, so no state of a measure
                            // no line can reach.
                            S.dropped_slivers += a2 > 0.0f ? 1 : 0;
                            continue;
                        }
                        Fragment f;
                        f.piece = static_cast<int>(j);
                        f.entry_piece = e;
                        f.st = part;
                        for (const Vec2& s : part) {
                            f.poly.push_back(face.point(s));
                        }
                        f.area = a2 * face.scale();
                        f.centroid = poly_centroid(f.poly);
                        f.normal = pc.frame.m;
                        S.by_entry[entry_key(static_cast<int>(j), e)].push_back(static_cast<int>(S.fragments.size()));
                        // (a surface lying in a face: its fragments, over all entry pieces, by piece)
                        S.piece_fragments[j].push_back(static_cast<int>(S.fragments.size()));
                        S.by_piece[e].push_back(static_cast<int>(S.fragments.size()));
                        S.signs.push_back({});
                        box_signs.push_back({});
                        S.fragments.push_back(std::move(f));
                    }
                }
            }

            // The patches: fragments of one box (entry piece), side and material that share an
            // edge and whose normals lie within the crease angle. The sweep along x stops at the
            // largest reach any pair of the group can have, not at the reach of the pair in hand
            // (a later fragment of a longer edge reaches farther).
            const Real crease_cosine = std::sqrt(1.0f - 1.0f / (static_cast<Real>(K) * K));
            std::map<std::vector<int>, std::vector<int>> groups;
            for (std::size_t i = 0; i < S.fragments.size(); ++i) {
                const Fragment& f = S.fragments[i];
                const Piece& pc = pieces[static_cast<std::size_t>(f.piece)];
                for (const int side : {1, -1}) {
                    // The back of a one-sided piece has no patch (a surface lying in a face is one-sided here: the
                    // back of a two-sided scene surface is a piece of its own). A TWO-SIDED piece has both, a
                    // surface lying in a face included: for a transmitting or partly covered surface the back is
                    // the inside of the body, met by the cell's own lines, and without a patch there nothing
                    // arriving from the inside is held.
                    if (side < 0 && !pc.two_sided) {
                        continue;
                    }
                    std::vector<int> key = {pc.face >= 0 ? 1 : 0, pc.material, side, pc.face >= 0 ? f.entry_piece : 0};
                    for (const char s : box_signs[i]) {
                        key.push_back(s);
                    }
                    groups[key].push_back(static_cast<int>(i));
                }
            }
            for (const auto& [key, members] : groups) {
                const int side = key[2];
                const std::size_t n = members.size();
                std::vector<Vec3> lo(n), hi(n);
                Real longest = 0.0f;
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = S.fragments[static_cast<std::size_t>(members[m])].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y), std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y), std::max(hi[m].z, v.z)};
                    }
                    longest = std::max(longest, poly_extent(poly));
                }
                const Real reach_most = numerics().component_edge * longest;
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return lo[a].x < lo[b].x; });
                UnionFind uf(n);
                for (std::size_t a = 0; a < n; ++a) {
                    const std::size_t ia = order[a];
                    const Fragment& fa = S.fragments[static_cast<std::size_t>(members[ia])];
                    for (std::size_t b = a + 1; b < n; ++b) {
                        const std::size_t ib = order[b];
                        if (lo[ib].x > hi[ia].x + reach_most) {
                            break;
                        }
                        const Fragment& fb = S.fragments[static_cast<std::size_t>(members[ib])];
                        const Real reach =
                            numerics().component_edge * std::max(poly_extent(fa.poly), poly_extent(fb.poly));
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach || lo[ib].z > hi[ia].z + reach ||
                            hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (polys_share_edge(fa.poly, fb.poly, reach, reach)) {
                            uf.join(static_cast<int>(ia), static_cast<int>(ib));
                        }
                    }
                }
                std::map<int, int> patch_of_root;
                for (std::size_t m = 0; m < n; ++m) {
                    const int root = uf.find(static_cast<int>(m));
                    auto it = patch_of_root.find(root);
                    if (it == patch_of_root.end()) {
                        it = patch_of_root.emplace(root, static_cast<int>(S.patches.size())).first;
                        Patch p;
                        p.side = side;
                        S.patches.push_back(std::move(p));
                    }
                    Patch& p = S.patches[static_cast<std::size_t>(it->second)];
                    const int fi = members[m];
                    p.fragments.push_back(fi);
                    S.fragments[static_cast<std::size_t>(fi)].patch[side > 0 ? 0 : 1] = it->second;
                }
            }

            // The connected surfaces: every fragment of one material and one side (of one
            // face for a surface lying in a face) against its neighbours by an edge, over the
            // whole cell; two patches of one surface are the neighbours of the reconstruction.
            UnionFind surfaces(S.patches.size());
            // The graph of the patches that share an edge of their fragments (one side, one
            // material, the crease rule): what the supports follow, never nearness.
            S.adjacent.assign(S.patches.size(), {});
            std::map<std::vector<int>, std::vector<std::pair<int, int>>> classes;  // key -> (fragment, side)
            for (std::size_t i = 0; i < S.fragments.size(); ++i) {
                const Piece& pc = pieces[static_cast<std::size_t>(S.fragments[i].piece)];
                for (const int side : {1, -1}) {
                    if (S.fragments[i].patch[side > 0 ? 0 : 1] >= 0) {
                        classes[{pc.face, pc.material, side}].push_back({static_cast<int>(i), side});
                    }
                }
            }
            for (const auto& [key, members] : classes) {
                const std::size_t n = members.size();
                std::vector<Vec3> lo(n), hi(n);
                Real longest = 0.0f;
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = S.fragments[static_cast<std::size_t>(members[m].first)].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y), std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y), std::max(hi[m].z, v.z)};
                    }
                    longest = std::max(longest, poly_extent(poly));
                }
                const Real reach_most = numerics().component_edge * longest;
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return lo[a].x < lo[b].x; });
                for (std::size_t a = 0; a < n; ++a) {
                    const std::size_t ia = order[a];
                    const Fragment& fa = S.fragments[static_cast<std::size_t>(members[ia].first)];
                    for (std::size_t b = a + 1; b < n; ++b) {
                        const std::size_t ib = order[b];
                        if (lo[ib].x > hi[ia].x + reach_most) {
                            break;
                        }
                        const Fragment& fb = S.fragments[static_cast<std::size_t>(members[ib].first)];
                        const Real reach =
                            numerics().component_edge * std::max(poly_extent(fa.poly), poly_extent(fb.poly));
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach || lo[ib].z > hi[ia].z + reach ||
                            hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (polys_share_edge(fa.poly, fb.poly, reach, reach)) {
                            const int side = members[ia].second;
                            const int pa = fa.patch[side > 0 ? 0 : 1], pb = fb.patch[side > 0 ? 0 : 1];
                            surfaces.join(pa, pb);
                            if (pa != pb) {
                                S.adjacent[static_cast<std::size_t>(pa)].push_back(pb);
                                S.adjacent[static_cast<std::size_t>(pb)].push_back(pa);
                            }
                        }
                    }
                }
            }
            for (std::vector<int>& a : S.adjacent) {
                std::sort(a.begin(), a.end());
                a.erase(std::unique(a.begin(), a.end()), a.end());
            }

            out->surface.resize(S.patches.size());
            for (std::size_t q = 0; q < S.patches.size(); ++q) {
                out->surface[q] = surfaces.find(static_cast<int>(q));
            }
            return out;
        }

    }  // namespace detail

}  // namespace bolt
