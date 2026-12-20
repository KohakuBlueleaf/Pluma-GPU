// The grids of a region's in-face pieces (in_face_grid.hpp).
#include "in_face_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace bolt::device_walk {

    namespace {

        constexpr Real EPSILON = std::numeric_limits<Real>::epsilon();
        constexpr Real LARGEST = std::numeric_limits<Real>::max();
        // The unit roundoff u and gamma_n = n u / (1 - n u): the bound of n roundings' relative error.
        constexpr Real U = EPSILON / 2;
        constexpr Real GAMMA3 = 3 * U / (1 - 3 * U);
        constexpr Real GAMMA4 = 4 * U / (1 - 4 * U);

        // How far outside its corners' bounds (along either coordinate) a point can pass point_in_triangle_2d of
        // the piece, or infinity: with w the bounds' larger side, an edge's computed cross product is within
        // GAMMA3 2 w (w + d) of the exact one at a point d outside the bounds, so a point it passes has barycentric
        // coordinates above -GAMMA3 2 w (w + d) / |2A| and lies within d <= kappa (w + d) of the bounds,
        // kappa = 4 GAMMA3 w^2 / |2A|; |2A| is the computed area less its own bound GAMMA4 2 w^2. Doubled for the
        // rounding of this bound itself.
        Real reach_outside(Vec2 c0, Vec2 c1, Vec2 c2) {
            const Real w = std::max(std::max({c0.x, c1.x, c2.x}) - std::min({c0.x, c1.x, c2.x}),
                                    std::max({c0.y, c1.y, c2.y}) - std::min({c0.y, c1.y, c2.y}));
            const Real ax = c1.x - c0.x, ay = c1.y - c0.y, bx = c2.x - c0.x, by = c2.y - c0.y;
            const Real area = std::fabs(ax * by - ay * bx) - GAMMA4 * 2 * w * w;
            if (!(area > 0)) {
                return std::numeric_limits<Real>::infinity();
            }
            const Real kappa = 4 * GAMMA3 * w * w / area;
            if (!(kappa < 1)) {
                return std::numeric_limits<Real>::infinity();
            }
            return 2 * kappa * w / (1 - kappa);
        }

        // The cells along one side: about sqrt(n side / other side), within 1..n (a side of no length: 1, or n if
        // the other has none either but the side has length).
        int cells_along(int n, Real side, Real other) {
            if (!(side > 0)) {
                return 1;
            }
            if (!(other > 0)) {
                return n;
            }
            const Real r = std::floor(std::sqrt(static_cast<Real>(n) * side / other));
            return r < 1 ? 1 : (r > static_cast<Real>(n) ? n : static_cast<int>(r));
        }

    }  // namespace

    int grid_cell(Real x, Real lo, Real scale, int n) {
        const Real c = std::floor((x - lo) * scale);
        if (!(c > 0)) {
            return 0;
        }
        return c > static_cast<Real>(n - 1) ? n - 1 : static_cast<int>(c);
    }

    InFaceGrids in_face_grids(const std::vector<std::vector<std::array<Vec2, 3>>>& in_face) {
        InFaceGrids out;
        out.grids.resize(in_face.size());
        out.start.push_back(0);
        int k0 = 0;
        for (std::size_t f = 0; f < in_face.size(); ++f) {
            const std::vector<std::array<Vec2, 3>>& here = in_face[f];
            const int n = static_cast<int>(here.size());
            InGrid& g = out.grids[f];
            g.first = static_cast<int>(out.start.size()) - 1;
            // The bounds of the pieces' corners and their largest side.
            Real lx = LARGEST, ly = LARGEST, hx = -LARGEST, hy = -LARGEST, side = 0;
            for (const std::array<Vec2, 3>& st : here) {
                const Real px = std::min({st[0].x, st[1].x, st[2].x}), qx = std::max({st[0].x, st[1].x, st[2].x}),
                           py = std::min({st[0].y, st[1].y, st[2].y}), qy = std::max({st[0].y, st[1].y, st[2].y});
                lx = std::min(lx, px);
                hx = std::max(hx, qx);
                ly = std::min(ly, py);
                hy = std::max(hy, qy);
                side = std::max({side, qx - px, qy - py});
            }
            if (n == 0) {
                g = {{0, 0}, {0, 0}, {-LARGEST, -LARGEST}, {LARGEST, LARGEST}, 1, 1, g.first};
                out.start.push_back(static_cast<int>(out.at.size()));
                continue;
            }
            const Real wide = hx - lx, high = hy - ly;
            g.nu = cells_along(n, wide, high);
            g.nv = cells_along(n, high, wide);
            g.lo = {lx, ly};
            g.scale = {g.nu > 1 ? static_cast<Real>(g.nu) / wide : Real(0),
                       g.nv > 1 ? static_cast<Real>(g.nv) / high : Real(0)};
            // Points this near the bounds keep the edge tests' products finite: the grid is read there.
            const Real extent = std::max({wide, high, side});
            const Real near = extent > 1 ? LARGEST / (8 * extent) : LARGEST / 8;
            g.near_lo = {lx - near, ly - near};
            g.near_hi = {hx + near, hy + near};
            // Each piece into the cells its bounds, widened by its reach outside them, meet (a counting sort keeps
            // the face's order within a cell).
            const int cells = g.nu * g.nv;
            std::vector<int> range(static_cast<std::size_t>(n) * 4);
            std::vector<int> count(static_cast<std::size_t>(cells) + 1, 0);
            for (int j = 0; j < n; ++j) {
                const std::array<Vec2, 3>& st = here[static_cast<std::size_t>(j)];
                const Real reach = reach_outside(st[0], st[1], st[2]);
                int* r = &range[static_cast<std::size_t>(j) * 4];
                if (std::isinf(reach)) {
                    r[0] = 0;
                    r[1] = g.nu - 1;
                    r[2] = 0;
                    r[3] = g.nv - 1;
                } else {
                    r[0] = grid_cell(std::min({st[0].x, st[1].x, st[2].x}) - reach, g.lo.x, g.scale.x, g.nu);
                    r[1] = grid_cell(std::max({st[0].x, st[1].x, st[2].x}) + reach, g.lo.x, g.scale.x, g.nu);
                    r[2] = grid_cell(std::min({st[0].y, st[1].y, st[2].y}) - reach, g.lo.y, g.scale.y, g.nv);
                    r[3] = grid_cell(std::max({st[0].y, st[1].y, st[2].y}) + reach, g.lo.y, g.scale.y, g.nv);
                }
                for (int v = r[2]; v <= r[3]; ++v) {
                    for (int u = r[0]; u <= r[1]; ++u) {
                        ++count[static_cast<std::size_t>(u + g.nu * v) + 1];
                    }
                }
            }
            for (int c = 0; c < cells; ++c) {
                count[static_cast<std::size_t>(c) + 1] += count[static_cast<std::size_t>(c)];
            }
            const std::size_t base = out.at.size();
            out.at.resize(base + static_cast<std::size_t>(count[static_cast<std::size_t>(cells)]));
            std::vector<int> next(count.begin(), count.end() - 1);
            for (int j = 0; j < n; ++j) {
                const int* r = &range[static_cast<std::size_t>(j) * 4];
                for (int v = r[2]; v <= r[3]; ++v) {
                    for (int u = r[0]; u <= r[1]; ++u) {
                        out.at[base + static_cast<std::size_t>(next[static_cast<std::size_t>(u + g.nu * v)]++)] =
                            k0 + j;
                    }
                }
            }
            for (int c = 0; c < cells; ++c) {
                out.start.push_back(static_cast<int>(base) + count[static_cast<std::size_t>(c) + 1]);
            }
            k0 += n;
        }
        return out;
    }

}  // namespace bolt::device_walk
