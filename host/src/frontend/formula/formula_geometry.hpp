// Plain geometry of the formula kind (private to frontend/formula): convex polygons in
// space, a triangle's lattice of points, a ray against a triangle, and a bounding-volume
// tree over triangles. No material, no law.
#pragma once

#include "bolt/xport/access.hpp"
#include <array>
#include <utility>
#include <vector>

#include "bolt/core/vec.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    namespace detail {

        using Poly3 = std::vector<Vec3>;

        // The plane n . x = d.
        struct Plane3 {
            Vec3 n;
            Real d = 0.0;
            Real value(Vec3 x) const { return dot(n, x) - d; }
        };

        // The part of a convex polygon where the plane's value is at least 0 (`above`) or at
        // most 0; empty when fewer than 3 vertices are left.
        Poly3 clip_poly(const Poly3& p, const Plane3& plane, bool above);
        // Area, and the area-weighted centroid, of a convex polygon.
        Real poly_area(const Poly3& p);
        Vec3 poly_centroid(const Poly3& p);
        // The longest edge of a polygon.
        Real poly_extent(const Poly3& p);
        // Two convex polygons share an edge: two edges lie on one line (every end within
        // `distance` of the other's line) and overlap along it by more than `length`.
        bool polys_share_edge(const Poly3& a, const Poly3& b, Real distance, Real length);

        // The point of the triangle (a, b, c) at the square point (u, v) of the area-preserving
        // map of the unit square onto it.
        Vec3 triangle_map(Vec3 a, Vec3 b, Vec3 c, Real u, Real v);
        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v);

        // The barycentric weights (corner 0, 1, 2) of the point x of the plane of triangle p.
        Vec3 barycentric(const std::array<Vec3, 3>& p, Vec3 x);

        // The ray o + t d against the triangle p: true with t if it meets the closed triangle at
        // t > 0 strictly (the plain test in reals).
        bool ray_triangle(Vec3 o, Vec3 d, const std::array<Vec3, 3>& p, Real& t);

        // A tree over triangles that returns the nearest one met for t > 0 strictly,
        // skipping the triangles of one plane (the plane of the surface a line leaves).
        class TriangleTree {
            friend struct xport::Access;
        public:
            // `members` index `triangles` and `plane`, which must outlive the tree; a box
            // only culls, never decides.
            TriangleTree(const std::vector<std::array<Vec3, 3>>& triangles, const std::vector<int>& plane,
                         std::vector<int> members);

            // The member met first by o + t d, 0 < t < *t, skipping the plane skip_plane
            // (-1: none): its index, or -1; *t becomes its distance.
            int nearest(Vec3 o, Vec3 d, int skip_plane, Real* t) const;

            // Every member met by o + t d for 0 < t < tmax (strictly), as (t, member) in
            // increasing t.
            void all_hits(Vec3 o, Vec3 d, Real tmax, std::vector<std::pair<Real, int>>* out) const;

            // Same ordered crossings at two positions, sharing one traversal.
            using Layers = std::vector<std::pair<Real, int>>;
            struct EntrySample {
                Vec3 origin;
                RayExit exit;
                bool leaves;
                Layers hits;
            };
            // A parallel view at the actual quadrature positions. Test the leaf box only
            // for accepted fragments, without traversing a tree per position.
            void raster_entries(Vec3 d, std::vector<EntrySample>& samples) const;
            bool empty() const { return nodes_.empty(); }
            void paired_hits(const std::array<Vec3, 2>& origins, Vec3 d, const std::array<Real, 2>& limits,
                             std::array<Layers, 2>& out) const;

        private:
            struct Node {
                Vec3 lo, hi;
                int first = 0, count = 0, second = 0;
            };
            int build(int begin, int end);

            const std::vector<std::array<Vec3, 3>>* triangles_;
            const std::vector<int>* plane_;
            std::vector<int> members_;
            std::vector<Node> nodes_;
        };

    }  // namespace detail

}  // namespace bolt
