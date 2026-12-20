#include "bolt/geometry/slice.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {
        bool before(Vec3 a, Vec3 b) {
            if (a.x != b.x) {
                return a.x < b.x;
            }
            if (a.y != b.y) {
                return a.y < b.y;
            }
            return a.z < b.z;
        }
    }  // namespace

    std::vector<Segment> slice_mesh(const std::vector<Triangle>& triangles, int mesh, const PlaneCoords& plane,
                                    int side) {
        const Vec3 n = plane.unit_normal();
        const Real tol = numerics().slice_on_plane * std::max(length(plane.eu), length(plane.ev));
        auto distance = [&](Vec3 p) {
            const Real d = dot(p - plane.origin, n);
            return std::fabs(d) <= tol ? 0.0 : d;
        };
        auto below = [&](Real d) { return side > 0 ? d <= 0.0 : d < 0.0; };
        // The crossing of an edge, computed from its end points in one fixed order so that
        // the two triangles of an edge give the same point to the bit.
        auto crossing = [&](Vec3 a, Vec3 b) {
            if (before(b, a)) {
                std::swap(a, b);
            }
            const Real da = distance(a), db = distance(b);
            const Real t = da / (da - db);
            return plane.coords(a + t * (b - a));
        };
        std::vector<Segment> out;
        for (const Triangle& tri : triangles) {
            if (tri.mesh != mesh) {
                continue;
            }
            bool low[3];
            int n_low = 0;
            for (int i = 0; i < 3; ++i) {
                low[i] = below(distance(tri.p[i]));
                n_low += low[i] ? 1 : 0;
            }
            if (n_low == 0 || n_low == 3) {
                continue;
            }
            Vec2 ends[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3;
                if (low[i] != low[j]) {
                    ends[k++] = crossing(tri.p[i], tri.p[j]);
                }
            }
            if (ends[0].x == ends[1].x && ends[0].y == ends[1].y) {
                continue;
            }
            // The section's inside lies left of the direction (plane normal) x (mesh normal).
            const Vec3 outward = cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0]);
            const Vec3 along = cross(n, outward);
            const Vec3 e = plane.point(ends[1]) - plane.point(ends[0]);
            if (dot(e, along) < 0.0) {
                std::swap(ends[0], ends[1]);
            }
            out.push_back({ends[0], ends[1]});
        }
        return out;
    }

    MeshIndex mesh_index(const std::vector<Triangle>& triangles) {
        std::set<int> ids;
        for (const Triangle& t : triangles) {
            if (t.mesh >= 0) {
                ids.insert(t.mesh);
            }
        }
        MeshIndex index;
        index.meshes.assign(ids.begin(), ids.end());
        index.triangles.resize(index.meshes.size());
        std::vector<int> slot_of;
        for (std::size_t k = 0; k < index.meshes.size(); ++k) {
            const int m = index.meshes[k];
            if (m >= static_cast<int>(slot_of.size())) {
                slot_of.resize(m + 1, -1);
            }
            slot_of[m] = static_cast<int>(k);
        }
        for (const Triangle& t : triangles) {
            if (t.mesh >= 0) {
                index.triangles[slot_of[t.mesh]].push_back(t);
            }
        }
        for (const std::vector<Triangle>& ts : index.triangles) {
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
            for (const Triangle& t : ts) {
                for (const Vec3 p : t.p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            const Real w = numerics().mesh_box_pad * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
            index.lo.push_back(lo - Vec3{w, w, w});
            index.hi.push_back(hi + Vec3{w, w, w});
        }
        return index;
    }

    bool box_meets(const MeshIndex& index, std::size_t k, Vec3 lo, Vec3 hi) {
        const Vec3 a = index.lo[k], b = index.hi[k];
        return a.x <= hi.x && lo.x <= b.x && a.y <= hi.y && lo.y <= b.y && a.z <= hi.z && lo.z <= b.z;
    }

    ConvexSet blocked_set(const MeshIndex& index, const PlaneCoords& plane) {
        return blocked_set(index, plane, {-INFINITY, -INFINITY, -INFINITY}, {INFINITY, INFINITY, INFINITY});
    }

    ConvexSet blocked_set(const MeshIndex& index, const PlaneCoords& plane, Vec3 box_lo, Vec3 box_hi) {
        const Vec3 n = plane.unit_normal();
        const Real tol = numerics().slice_on_plane * std::max(length(plane.eu), length(plane.ev));
        ConvexSet out;
        for (std::size_t k = 0; k < index.meshes.size(); ++k) {
            if (!box_meets(index, k, box_lo, box_hi)) {
                continue;
            }
            // A mesh whose box lies wholly beyond the plane's tolerance on one side has
            // every vertex there: no section at +0 or -0.
            Real lo = INFINITY, hi = -INFINITY;
            for (int c = 0; c < 8; ++c) {
                const Vec3 p{(c & 1) ? index.hi[k].x : index.lo[k].x, (c & 2) ? index.hi[k].y : index.lo[k].y,
                             (c & 4) ? index.hi[k].z : index.lo[k].z};
                const Real d = dot(p - plane.origin, n);
                lo = std::min(lo, d);
                hi = std::max(hi, d);
            }
            if (lo > tol || hi < -tol) {
                continue;
            }
            const int m = index.meshes[k];
            const std::vector<Segment> up = slice_mesh(index.triangles[k], m, plane, 1);
            if (up.empty()) {
                continue;
            }
            const std::vector<Segment> down = slice_mesh(index.triangles[k], m, plane, -1);
            if (down.empty()) {
                continue;
            }
            ConvexSet both = intersect(trapezoids(up), trapezoids(down));
            for (Polygon& p : both) {
                out.push_back(std::move(p));
            }
        }
        return out;
    }

    ConvexSet blocked_set(const std::vector<Triangle>& triangles, const PlaneCoords& plane) {
        std::set<int> meshes;
        for (const Triangle& t : triangles) {
            if (t.mesh >= 0) {
                meshes.insert(t.mesh);
            }
        }
        ConvexSet out;
        for (const int m : meshes) {
            const std::vector<Segment> up = slice_mesh(triangles, m, plane, 1);
            if (up.empty()) {
                continue;
            }
            const std::vector<Segment> down = slice_mesh(triangles, m, plane, -1);
            if (down.empty()) {
                continue;
            }
            ConvexSet both = intersect(trapezoids(up), trapezoids(down));
            for (Polygon& p : both) {
                out.push_back(std::move(p));
            }
        }
        return out;
    }

}  // namespace bolt
