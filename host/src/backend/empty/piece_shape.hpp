#pragma once
#include <algorithm>
#include <cmath>
#include "bolt/backend/interface/interface.hpp"
namespace bolt {
    namespace {

        // A piece's area centroid in its face's (s, t), and the largest distance of a point of
        // the piece from that centroid along each coordinate (`reach`: the box's farther side, an
        // axis each): the bound of a linear function's deviation over the piece is
        // |g_s| reach.x + |g_t| reach.y (its extreme is at a vertex, inside the box).
        struct PieceShape {
            Vec2 centre{0.0, 0.0};
            Vec2 reach{0.0, 0.0};
        };

        inline PieceShape shape_of(const PositionPiece& piece) {
            PieceShape out;
            Real weight = 0.0;
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& poly : piece.polygons) {
                Real twice = 0.0;
                Vec2 m{0.0, 0.0};
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                    const Real cr = u.x * v.y - v.x * u.y;
                    twice += cr;
                    m = m + cr * (u + v);
                    lo = {std::min(lo.x, u.x), std::min(lo.y, u.y)};
                    hi = {std::max(hi.x, u.x), std::max(hi.y, u.y)};
                }
                if (twice != 0.0) {
                    const Real a = std::abs(0.5 * twice);
                    out.centre = out.centre + a * ((1.0 / (3.0 * twice)) * m);
                    weight += a;
                }
            }
            if (weight > 0.0) {
                out.centre = (1.0 / weight) * out.centre;
                out.reach = {std::max(out.centre.x - lo.x, hi.x - out.centre.x),
                             std::max(out.centre.y - lo.y, hi.y - out.centre.y)};
            }
            return out;
        }

    }  // namespace

}  // namespace bolt
