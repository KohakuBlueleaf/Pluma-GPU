#include "bolt/unified/answer_export.hpp"
#include "bolt/core/solve_fast.hpp"
#include "formula_patches.hpp"
#include "src/front/cells/formula/patch_clip.hpp"

#include "bolt/frontend/formula/formula_constants.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <cmath>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/slope_limit.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/unified/build_field.hpp"

namespace bolt {

    namespace detail {

        namespace {
            using formula_constants::SLOPE_EIGENVALUE_FLOOR;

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


            // The vertices of the convex hull of the points (Andrew's monotone chain on their coordinates in the
            // patch's plane, `at`: the offsets from its centroid along t1 and t2), as the points themselves: exact for
            // the coordinates given (a point inside the hull or on one of its edges is dropped; the points that
            // coincide to the rounding of their coordinates, 4 eps of the largest, are one). A point or a segment gives
            // its one or its two ends.
            std::vector<Vec3> convex_hull(const std::vector<Vec3>& points, Vec3 centroid, const Frame& frame) {
                struct Point {
                    Real x, y;
                    std::size_t index;
                };
                std::vector<Point> q;
                Real extent = 0.0;
                for (std::size_t k = 0; k < points.size(); ++k) {
                    const Vec3 d = points[k] - centroid;
                    q.push_back({dot(d, frame.t1), dot(d, frame.t2), k});
                    extent = std::max({extent, std::abs(q.back().x), std::abs(q.back().y)});
                }
                std::sort(q.begin(), q.end(),
                          [](const Point& a, const Point& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
                const Real same = 4.0 * std::numeric_limits<Real>::epsilon() * extent;
                std::vector<Point> unique;
                for (const Point& p : q) {
                    if (unique.empty() || std::abs(p.x - unique.back().x) > same ||
                        std::abs(p.y - unique.back().y) > same) {
                        unique.push_back(p);
                    }
                }
                std::vector<Vec3> out;
                if (unique.size() <= 2) {
                    for (const Point& p : unique) {
                        out.push_back(points[p.index]);
                    }
                    return out;
                }
                const auto turn = [](const Point& o, const Point& a, const Point& b) {
                    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
                };
                std::vector<Point> chain(2 * unique.size());
                std::size_t n = 0;
                for (std::size_t k = 0; k < unique.size(); ++k) {  // the lower hull
                    while (n >= 2 && !(turn(chain[n - 2], chain[n - 1], unique[k]) > 0.0)) {
                        --n;
                    }
                    chain[n++] = unique[k];
                }
                for (std::size_t k = unique.size() - 1, lower = n + 1; k-- > 0;) {  // the upper hull
                    while (n >= lower && !(turn(chain[n - 2], chain[n - 1], unique[k]) > 0.0)) {
                        --n;
                    }
                    chain[n++] = unique[k];
                }
                --n;  // the first point is the last
                for (std::size_t k = 0; k < n; ++k) {
                    out.push_back(points[chain[k].index]);
                }
                return out;
            }

        }  // namespace

        namespace {

            // The unit eigenvector of the larger eigenvalue l1 of the symmetric 2 x 2 [[a00, a01], [a01, a11]]: (l1 -
            // a11, a01) and (a01, l1 - a00) are both multiples of it, and each one is the difference of two nearly
            // equal numbers where the other is not (a01 a rounding off zero beside l1 = a11 makes the first a vector of
            // rounding, and the slope along the wrong axis): the one of the larger norm is taken; a stencil with no
            // preferred direction (both zero) has the axis t1.
            Vec2 principal_axis(Real a00, Real a01, Real a11, Real l1) {
                Vec2 e1{l1 - a11, a01};
                const Vec2 alternative{a01, l1 - a00};
                if (alternative.x * alternative.x + alternative.y * alternative.y > e1.x * e1.x + e1.y * e1.y) {
                    e1 = alternative;
                }
                const Real n1 = std::sqrt(e1.x * e1.x + e1.y * e1.y);
                if (!(n1 > 0.0)) {
                    return Vec2{1.0, 0.0};
                }
                return Vec2{e1.x / n1, e1.y / n1};
            }

            // The least-squares slope over the offsets d_r (in the patch's two axes) of the neighbours
            // whose values differ from the patch's by the values v_r: g = A^-1 sum d_r v_r, A the sum
            // of d d^T, which is g = sum c_r v_r with c_r = A^-1 d_r; by the symmetric 2 x 2's
            // eigenvectors, a direction whose eigenvalue is below SLOPE_EIGENVALUE_FLOOR of the
            // largest has no neighbours along it (its coefficient is 0). A neighbour off the axes is
            // counted by its own offset in both.
            std::vector<std::array<Real, 2>> fit_coefficients(const std::vector<std::array<Real, 2>>& d) {
                Real a00 = 0.0, a01 = 0.0, a11 = 0.0;
                for (const auto& o : d) {
                    a00 += o[0] * o[0];
                    a01 += o[0] * o[1];
                    a11 += o[1] * o[1];
                }
                std::vector<std::array<Real, 2>> out(d.size(), std::array<Real, 2>{0.0, 0.0});
                const Real tr = a00 + a11, det = a00 * a11 - a01 * a01;
                const Real disc = std::sqrt(std::max<Real>(0.0, 0.25 * tr * tr - det));
                const Real l1 = 0.5 * tr + disc, l2 = 0.5 * tr - disc;
                if (!(l1 > 0.0)) {
                    return out;
                }
                const Vec2 e1 = principal_axis(a00, a01, a11, l1);
                const Vec2 e2{-e1.y, e1.x};
                for (std::size_t r = 0; r < d.size(); ++r) {
                    const Real b1 = e1.x * d[r][0] + e1.y * d[r][1];
                    out[r][0] += e1.x * b1 / l1;
                    out[r][1] += e1.y * b1 / l1;
                    if (l2 > SLOPE_EIGENVALUE_FLOOR * l1) {
                        const Real b2 = e2.x * d[r][0] + e2.y * d[r][1];
                        out[r][0] += e2.x * b2 / l2;
                        out[r][1] += e2.y * b2 / l2;
                    }
                }
                return out;
            }

            using Vec3a = std::array<Real, 3>;

            // a . g <= c
            struct HalfSpace3 {
                Vec3a a;
                Real c;
            };

            Real dot3(const Vec3a& x, const Vec3a& y) {
                return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
            }

            // THE PROJECTION IN THE METRIC OF THE FIT, written at its count. The slope g (a vector of `dim` = 2 or 3
            // components, in the span of the `rank` orthonormal directions u_i, the eigenvectors of A = sum d d^T of
            // the stencil with eigenvalue lambda_i above the floor) nearest to g0 in the metric A, (g - g0)^T A (g -
            // g0) = sum_i lambda_i (u_i . (g - g0))^2, among those with a . g <= c for every half-space of `all`; the
            // set contains 0 (every c is not negative), so it is not empty, and the objective is strictly convex on the
            // span: the minimiser is UNIQUE. It is the point of the intersection of the planes of its ACTIVE
            // half-spaces nearest to g0 (the optimality conditions: A (g0 - g) = sum of mu_k a_k, mu_k >= 0 on the
            // active ones), at most `rank` of them. The method is the CUTTING PLANES: the working set W starts empty;
            // the minimiser over W is found by trying every subset of up to `rank` members of W (the point of the
            // planes' intersection nearest to g0 in the metric: g0 - A+ B^T (B A+ B^T)^-1 (B g0 - c), A+ the
            // pseudo-inverse on the span; the corner itself, B g = c, when the subset has `dim` members, so that no
            // cancellation against g0 enters; the feasible candidate of least residual is the minimiser: it is a
            // feasible point and the true minimiser is among the candidates); then the most violated half-space of the
            // whole set (a scan of `all`, beyond the rounding of its evaluation: 4 eps times the magnitudes of its
            // terms and `scale` the largest coordinate of the points the offsets are made of) joins W, and so on until
            // none is violated. Termination: a half-space in W is satisfied by the minimiser over W, so each pass adds
            // a half-space that is not in W: at most |all| passes, and the last minimiser, feasible for the whole set
            // and optimal over a subset of it, is the minimiser of the whole. The count: a pass is one scan of |all|
            // half-spaces and the subsets of W (|W|^rank); the passes are as many as half-spaces the search has to add
            // (the active ones and a few more), never all pairs of half-spaces times a scan of all of them.
            Vec3a project_slope(const Vec3a& g0, int dim, int rank, const Real lambda[3], const Vec3a u[3],
                                const std::vector<HalfSpace3>& all, Real scale) {
                const Real eps = std::numeric_limits<Real>::epsilon();
                const auto tolerance = [&](const HalfSpace3& h, const Vec3a& g) {
                    return 4.0 * eps *
                           (std::abs(h.a[0] * g[0]) + std::abs(h.a[1] * g[1]) + std::abs(h.a[2] * g[2]) +
                            std::abs(h.c) + scale * (std::abs(g[0]) + std::abs(g[1]) + std::abs(g[2])));
                };
                const auto violation = [&](const HalfSpace3& h, const Vec3a& g) {
                    return dot3(h.a, g) - h.c - tolerance(h, g);
                };
                // A+ on the span
                Real pinv[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                for (int i = 0; i < rank; ++i) {
                    for (std::size_t x = 0; x < 3; ++x) {
                        for (std::size_t y = 0; y < 3; ++y) {
                            pinv[x][y] += u[i][x] * u[i][y] / lambda[i];
                        }
                    }
                }
                const auto residual = [&](const Vec3a& g) {
                    const Vec3a d = {g[0] - g0[0], g[1] - g0[1], g[2] - g0[2]};
                    Real r = 0.0;
                    for (int i = 0; i < rank; ++i) {
                        const Real w = dot3(u[i], d);
                        r += lambda[i] * w * w;
                    }
                    return r;
                };
                std::vector<int> working;
                Vec3a g = g0;
                for (std::size_t pass = 0; pass <= all.size(); ++pass) {
                    int worst = -1;
                    Real worst_value = 0.0;
                    // (the members of W hold at g by construction, to the rounding of the point: only the others are
                    // asked)
                    for (std::size_t k = 0; k < all.size(); ++k) {
                        if (std::find(working.begin(), working.end(), static_cast<int>(k)) != working.end()) {
                            continue;
                        }
                        const Real v = violation(all[k], g);
                        if (v > worst_value) {
                            worst_value = v;
                            worst = static_cast<int>(k);
                        }
                    }
                    if (worst < 0) {
                        return g;
                    }
                    working.push_back(worst);
                    const std::size_t m = working.size();
                    bool found = false;
                    Real best_residual = std::numeric_limits<Real>::infinity();
                    Vec3a best = g;
                    // the subset (indices into W) of size t: the point of its planes' intersection nearest to g0
                    const auto try_subset = [&](const std::size_t* pick, std::size_t t) {
                        const HalfSpace3* h[3];
                        for (std::size_t x = 0; x < t; ++x) {
                            h[x] = &all[static_cast<std::size_t>(working[pick[x]])];
                        }
                        Vec3a cand;
                        if (static_cast<int>(t) == dim) {
                            // the corner: B g = c (Cramer), no g0 in it
                            if (t == 2) {
                                const Real det = h[0]->a[0] * h[1]->a[1] - h[0]->a[1] * h[1]->a[0];
                                if (std::abs(det) <=
                                    4.0 * eps *
                                        (std::abs(h[0]->a[0] * h[1]->a[1]) + std::abs(h[0]->a[1] * h[1]->a[0]))) {
                                    return;  // parallel
                                }
                                cand = {(h[0]->c * h[1]->a[1] - h[0]->a[1] * h[1]->c) / det,
                                        (h[0]->a[0] * h[1]->c - h[0]->c * h[1]->a[0]) / det, 0.0};
                            } else {
                                const auto det3 = [](const Vec3a& p, const Vec3a& q, const Vec3a& r) {
                                    return p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) +
                                           p[2] * (q[0] * r[1] - q[1] * r[0]);
                                };
                                const Real det = det3(h[0]->a, h[1]->a, h[2]->a);
                                const Real size =
                                    std::sqrt(dot3(h[0]->a, h[0]->a) * dot3(h[1]->a, h[1]->a) * dot3(h[2]->a, h[2]->a));
                                if (!(std::abs(det) > 16.0 * eps * size)) {
                                    return;
                                }
                                // the rows of B are the a's: B g = c; Cramer by replacing a column
                                const Vec3a col0 = {h[0]->a[0], h[1]->a[0], h[2]->a[0]},
                                            col1 = {h[0]->a[1], h[1]->a[1], h[2]->a[1]},
                                            col2 = {h[0]->a[2], h[1]->a[2], h[2]->a[2]},
                                            rhs = {h[0]->c, h[1]->c, h[2]->c};
                                cand = {det3(rhs, col1, col2) / det, det3(col0, rhs, col2) / det,
                                        det3(col0, col1, rhs) / det};
                            }
                        } else {
                            // M = B A+ B^T, mu = M^-1 (B g0 - c), g = g0 - A+ B^T mu
                            Vec3a pa[3];
                            for (std::size_t x = 0; x < t; ++x) {
                                for (std::size_t d = 0; d < 3; ++d) {
                                    pa[x][d] =
                                        pinv[d][0] * h[x]->a[0] + pinv[d][1] * h[x]->a[1] + pinv[d][2] * h[x]->a[2];
                                }
                            }
                            Real mm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                            Real rhs[3] = {0, 0, 0};
                            Real product = 1.0;
                            for (std::size_t x = 0; x < t; ++x) {
                                rhs[x] = dot3(h[x]->a, g0) - h[x]->c;
                                for (std::size_t y = 0; y < t; ++y) {
                                    mm[x][y] = dot3(h[x]->a, pa[y]);
                                }
                                product *= mm[x][x];
                            }
                            Real mu[3] = {0, 0, 0};
                            if (t == 1) {
                                if (!(mm[0][0] > 0.0)) {
                                    return;
                                }
                                mu[0] = rhs[0] / mm[0][0];
                            } else {
                                const Real det = mm[0][0] * mm[1][1] - mm[0][1] * mm[1][0];
                                if (!(det > 16.0 * eps * product)) {
                                    return;
                                }
                                mu[0] = (rhs[0] * mm[1][1] - mm[0][1] * rhs[1]) / det;
                                mu[1] = (mm[0][0] * rhs[1] - mm[1][0] * rhs[0]) / det;
                            }
                            cand = g0;
                            for (std::size_t x = 0; x < t; ++x) {
                                for (std::size_t d = 0; d < 3; ++d) {
                                    cand[d] -= mu[x] * pa[x][d];
                                }
                            }
                        }
                        // (the planes of the subset hold at the candidate by construction, to the rounding of the
                        // point: the other members of W are asked)
                        for (std::size_t x = 0; x < m; ++x) {
                            bool defining = false;
                            for (std::size_t y = 0; y < t; ++y) {
                                defining = defining || pick[y] == x;
                            }
                            if (!defining && violation(all[static_cast<std::size_t>(working[x])], cand) > 0.0) {
                                return;
                            }
                        }
                        const Real r = residual(cand);
                        if (r < best_residual) {
                            best_residual = r;
                            best = cand;
                            found = true;
                        }
                    };
                    for (std::size_t a = 0; a < m; ++a) {
                        const std::size_t one[1] = {a};
                        try_subset(one, 1);
                        if (rank < 2) {
                            continue;
                        }
                        for (std::size_t b = a + 1; b < m; ++b) {
                            const std::size_t two[2] = {a, b};
                            try_subset(two, 2);
                            if (rank < 3) {
                                continue;
                            }
                            for (std::size_t c = b + 1; c < m; ++c) {
                                const std::size_t three[3] = {a, b, c};
                                try_subset(three, 3);
                            }
                        }
                    }
                    if (!found) {
                        break;
                    }
                    g = best;
                }
                // Not reached in exact arithmetic (a pass that finds no feasible candidate over the working set, whose
                // minimiser exists since the set holds 0): the set is convex and holds 0, so the slope is shrunk toward
                // 0 until every half-space holds, which is admissible and the nearest point of the segment from 0 to
                // the last minimiser.
                Real shrink = 1.0;
                for (const HalfSpace3& h : all) {
                    const Real along = dot3(h.a, g);
                    if (along > h.c && along > 0.0) {
                        shrink = std::min(shrink, std::max<Real>(h.c, 0.0) / along);
                    }
                }
                return {shrink * g[0], shrink * g[1], shrink * g[2]};
            }

            // THE CONSTRAINED SLOPE of one colour channel. The patch's slope g (two numbers along its axes) is the
            // minimiser of the least-squares residual of the fit over its stencil, the sum over the neighbours of
            // (g . d_r - (S_r - S_p))^2 = (g - g0)^T A (g - g0) + const (g0 the unconstrained fit, A the sum of d d^T),
            // SUBJECT TO linear constraints a . g <= b: (C1) for every neighbour r, S_min <= S_p + g . d_r <= S_max
            // (the patch's own piece at each neighbour's centroid stays inside the range of the stencil's means, the
            // patch included), (C2) for every vertex v of the patch's fragments, S_p + g . (v - c_p) >= 0 (the radiance
            // is not negative on the patch). Every b is not negative, so g = 0 is admissible and the admissible set is
            // a convex polygon that contains it; for a stencil of full rank the residual is strictly convex, so the
            // minimiser is unique and is the projection of g0 onto the polygon in the metric A: it is CONTINUOUS in the
            // data (a constraint violated by a rounding amount moves g by a rounding amount, and a constraint that
            // passes from slack to violated moves it from nothing), it is g0 itself whenever g0 is admissible (an
            // affine field that is not negative on the patch is reproduced exactly), and where the light jumps it
            // removes only the component that would carry the patch past the stencil's range. It is found exactly: when
            // g0 is admissible it is g0; otherwise at least one constraint active at the minimiser is violated by g0
            // (the minimiser g* has A (g0 - g*) = sum of l_k a_k with l_k >= 0, and (g0 - g*)^T A (g0 - g*) =
            // sum of l_k a_k . (g0 - g*) > 0), so the candidates are the projections of g0 onto the line of one
            // violated constraint and the intersections of the line of a violated constraint with the line of any
            // other; the admissible one of least residual is the minimiser. A stencil of rank 1 (every neighbour on one
            // line: `full_rank` false) has no slope across it: the unknown is the slope along the axis e1, an interval,
            // and g is g0 clamped into it. Whether a constraint holds is decided with a tolerance that is the rounding
            // of the evaluation: 4 units of the last place of the sum of the magnitudes of the two products, the sum
            // and b (gamma_3 of the three operations, with the rounding of the means that went into b), and of the
            // OFFSETS, which are differences of coordinates of magnitude up to `scale` (the largest coordinate of the
            // centroids and vertices in the cell's frame), each with an absolute rounding of eps scale, so that a . g
            // has an absolute rounding of eps scale (|g_x| + |g_y|) more: a violation below the sum moves g by about
            // that, never by a finite amount.
            std::array<Real, 2> constrained_slope(const std::array<Real, 2>& g0, Real a00, Real a01, Real a11,
                                                  bool full_rank, const Vec2& e1, Real scale,
                                                  const std::vector<std::array<Real, 3>>& planes) {
                const Real eps = std::numeric_limits<Real>::epsilon();
                const auto excess = [&](const std::array<Real, 3>& c, const std::array<Real, 2>& g) {
                    const Real x = c[0] * g[0], y = c[1] * g[1];
                    return x + y - c[2] -
                           4.0 * eps *
                               (std::abs(x) + std::abs(y) + std::abs(c[2]) + scale * (std::abs(g[0]) + std::abs(g[1])));
                };
                if (!full_rank) {
                    Real low = -std::numeric_limits<Real>::infinity(), high = std::numeric_limits<Real>::infinity();
                    for (const auto& c : planes) {
                        const Real along = c[0] * e1.x + c[1] * e1.y;
                        if (along > 0.0) {
                            high = std::min(high, c[2] / along);
                        } else if (along < 0.0) {
                            low = std::max(low, c[2] / along);
                        }
                    }
                    const Real t = std::min(high, std::max(low, g0[0] * e1.x + g0[1] * e1.y));
                    return {t * e1.x, t * e1.y};
                }
                // (the unconstrained fit admissible: it is the answer)
                bool any_violated = false;
                for (const auto& c : planes) {
                    if (excess(c, g0) > 0.0) {
                        any_violated = true;
                        break;
                    }
                }
                if (!any_violated) {
                    return g0;
                }
                const Real trace = a00 + a11, det = a00 * a11 - a01 * a01;
                const Real discriminant = std::sqrt(std::max<Real>(0.0, 0.25 * trace * trace - det));
                const Real lambda[3] = {Real(0.5 * trace + discriminant), Real(0.5 * trace - discriminant), 1.0};
                const Vec3a u[3] = {{e1.x, e1.y, 0.0}, {-e1.y, e1.x, 0.0}, {0.0, 0.0, 1.0}};
                std::vector<HalfSpace3> all;
                all.reserve(planes.size());
                for (const auto& c : planes) {
                    all.push_back({{c[0], c[1], 0.0}, c[2]});
                }
                const Vec3a g = project_slope({g0[0], g0[1], 0.0}, 2, 2, lambda, u, all, scale);
                return {g[0], g[1]};
            }

            // The weight's reach of a surface patch is its own size in each of its two axes: its
            // support is the ellipse about its centroid, in its tangent plane, whose semi-axes are
            // twice the farther side of its fragments along its t1 and t2 (out to its neighbours'
            // centroids); a box's is the disc of its radius. `support_norm2` is the squared norm
            // of a point's offset in those units (the weight is nonzero below 1).
            Real support_norm2(const Patch& q, Vec3 point) {
                const Vec3 d = point - q.centroid;
                if (q.box) {
                    return dot(d, d) / (q.radius * q.radius);
                }
                const Real x = dot(d, q.frame.t1) / (2.0 * q.half.x), y = dot(d, q.frame.t2) / (2.0 * q.half.y);
                return x * x + y * y;
            }

            // The extent of a surface patch's support along the unit direction u (the support
            // function of its ellipse).
            Real support_along(const Patch& q, Vec3 u) {
                const Real a = 2.0 * q.half.x * dot(q.frame.t1, u), b = 2.0 * q.half.y * dot(q.frame.t2, u);
                return std::sqrt(a * a + b * b);
            }

            // Two surface patches' supports meet: the distance of their centroids is less than the
            // sum of their extents along the line joining them.
            bool supports_meet(const Patch& a, const Patch& b) {
                const Vec3 d = b.centroid - a.centroid;
                const Real distance = length(d);
                if (!(distance > 0.0)) {
                    return true;
                }
                const Vec3 u = (1.0 / distance) * d;
                return distance < support_along(a, u) + support_along(b, u);
            }

            // THE OPEN SURFACE. A covered part of a face is a strip another cell's solid stands on (a wall's foot on a
            // floor): the fragments of the dark patches (see fix_support). Light on the face is discontinuous across
            // it, so a reconstruction joins two points only through OPEN surface (`CoveredPart`, by face).
            struct FlatPolygon {
                int drop = 0;
                Real hand = 0;
                std::vector<Vec2> vertices;
                Vec2 flat(Vec3 v) const {
                    return drop == 0 ? Vec2{v.y, v.z} : drop == 1 ? Vec2{v.x, v.z} : Vec2{v.x, v.y};
                }
            };

            struct CoveredPart {
                Poly3 poly;
                Vec3 lo{}, hi{};
                Real tol = 0.0;
            };
            // Index a permutation, leaving the vertex order of open_length untouched.
            // A node's skip index is the first node beyond its subtree.
            struct CoveredFace {
                struct Node {
                    Vec3 lo, hi;
                    int begin, end, skip;
                };
                std::vector<CoveredPart> parts;
                std::vector<FlatPolygon> flat;
                std::vector<int> order;
                std::vector<Node> nodes;

                void build(int begin, int end) {
                    const Real inf = std::numeric_limits<Real>::infinity();
                    Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
                    for (int i = begin; i < end; ++i) {
                        const auto& c = parts[order[i]];
                        lo = {std::min(lo.x, c.lo.x - c.tol), std::min(lo.y, c.lo.y - c.tol),
                              std::min(lo.z, c.lo.z - c.tol)};
                        hi = {std::max(hi.x, c.hi.x + c.tol), std::max(hi.y, c.hi.y + c.tol),
                              std::max(hi.z, c.hi.z + c.tol)};
                    }
                    const int id = static_cast<int>(nodes.size());
                    const bool leaf = end - begin <= 6;
                    nodes.push_back({lo, hi, begin, leaf ? end : begin, 0});
                    if (!leaf) {
                        const Vec3 extent = hi - lo;
                        int axis = extent.y > extent.x ? 1 : 0;
                        if (extent.z > extent[axis])
                            axis = 2;
                        const int mid = begin + (end - begin) / 2;
                        std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                                         [&](int a, int b) { return parts[a].lo[axis] < parts[b].lo[axis]; });
                        build(begin, mid);
                        build(mid, end);
                    }
                    nodes[id].skip = static_cast<int>(nodes.size());
                }
            };
            using CoveredParts = std::vector<CoveredFace>;

            // The length of the straight segment from p to q (two points of one plane) that lies inside the convex
            // planar polygon: the segment is clipped to the polygon in the plane flattened along the largest component
            // of the polygon's normal (an affine map: it keeps inside and the ratios of lengths along a line).
            FlatPolygon project_covered(const Poly3& poly) {
                Vec3 n{};
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    n = n + cross(poly[i], poly[(i + 1) % poly.size()]);
                }
                const Real ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
                FlatPolygon projected;
                projected.drop = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
                auto& f = projected.vertices;
                f.reserve(poly.size());
                for (const Vec3& v : poly) {
                    f.push_back(projected.flat(v));
                }
                Real twice = 0.0;
                for (std::size_t i = 0; i < f.size(); ++i) {
                    twice += f[i].x * f[(i + 1) % f.size()].y - f[(i + 1) % f.size()].x * f[i].y;
                }
                projected.hand = twice >= 0.0 ? 1.0 : -1.0;
                return projected;
            }

            Real length_inside(const FlatPolygon& projected, Vec3 p, Vec3 q) {
                const auto turn = [](Vec2 a, Vec2 b, Vec2 c) {
                    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                };
                const auto& f = projected.vertices;
                const Real hand = projected.hand;
                const Vec2 fp = projected.flat(p), fq = projected.flat(q);
                Real t0 = 0.0, t1 = 1.0;
                for (std::size_t i = 0; i < f.size(); ++i) {
                    const Vec2 a = f[i], b = f[(i + 1) % f.size()];
                    // inside: hand * turn(a, b, x(t)) >= 0, linear in t
                    const Real at0 = hand * turn(a, b, fp), at1 = hand * turn(a, b, fq);
                    const Real slope = at1 - at0;
                    if (slope == 0.0) {
                        if (at0 < 0.0) {
                            return 0.0;
                        }
                        continue;
                    }
                    const Real t = -at0 / slope;
                    if (slope > 0.0) {
                        t0 = std::max(t0, t);
                    } else {
                        t1 = std::min(t1, t);
                    }
                    if (!(t1 > t0)) {
                        return 0.0;
                    }
                }
                return (t1 - t0) * length(q - p);
            }

            // The straight segment from p to q in the plane of face `face` passes through a covered part of the face:
            // a stretch longer than the kind's component tolerance (of the polygon's extent) lies inside a covered
            // polygon. A segment that only touches a covered part's corner or runs along its border does not.
            bool through_covered(const CoveredParts* covered, int face, Vec3 p, Vec3 q) {
                if (covered == nullptr || face < 0 || static_cast<std::size_t>(face) >= covered->size()) {
                    return false;
                }
                const Vec3 lo{std::min(p.x, q.x), std::min(p.y, q.y), std::min(p.z, q.z)},
                    hi{std::max(p.x, q.x), std::max(p.y, q.y), std::max(p.z, q.z)};
                const auto& f = (*covered)[static_cast<std::size_t>(face)];
                if (!f.nodes.empty()) {
                    for (int i = 0; i < static_cast<int>(f.nodes.size());) {
                        const auto& node = f.nodes[i];
                        if (hi.x < node.lo.x || lo.x > node.hi.x || hi.y < node.lo.y || lo.y > node.hi.y ||
                            hi.z < node.lo.z || lo.z > node.hi.z) {
                            i = node.skip;
                            continue;
                        }
                        for (int j = node.begin; j < node.end; ++j) {
                            const auto& c = f.parts[f.order[j]];
                            if (hi.x < c.lo.x - c.tol || lo.x > c.hi.x + c.tol || hi.y < c.lo.y - c.tol ||
                                lo.y > c.hi.y + c.tol || hi.z < c.lo.z - c.tol || lo.z > c.hi.z + c.tol)
                                continue;
                            if (length_inside(f.flat[f.order[j]], p, q) > c.tol)
                                return true;
                        }
                        ++i;
                    }
                    return false;
                }
                for (const CoveredPart& c : f.parts) {
                    if (hi.x < c.lo.x - c.tol || lo.x > c.hi.x + c.tol || hi.y < c.lo.y - c.tol ||
                        lo.y > c.hi.y + c.tol || hi.z < c.lo.z - c.tol || lo.z > c.hi.z + c.tol) {
                        continue;
                    }
                    if (length_inside(project_covered(c.poly), p, q) > c.tol) {
                        return true;
                    }
                }
                return false;
            }

            // The length of the shortest path from a to b over OPEN surface (never through a covered part), in the
            // metric `norm` of a difference of two points (a Euclidean length, or the norm in a patch's units), or
            // `limit` when there is none shorter: the path is straight where the segment is open, else it bends at
            // the corners of the covered parts (a shortest path over a plane with convex obstacles runs between
            // their corners): the vertices that could lie on a path shorter than the limit, joined where the
            // segment between them is open, the shortest path by Dijkstra's method.
            template <class Norm>
            Real open_length(const CoveredParts* covered, int face, Vec3 a, Vec3 b, const Norm& norm, Real limit) {
                const Real direct = norm(b - a);
                if (!through_covered(covered, face, a, b)) {
                    return direct < limit ? direct : limit;
                }
                std::vector<Vec3> node = {a, b};
                for (const CoveredPart& c : (*covered)[static_cast<std::size_t>(face)].parts) {
                    for (const Vec3& v : c.poly) {
                        if (norm(v - a) + norm(b - v) < limit) {
                            node.push_back(v);
                        }
                    }
                }
                const std::size_t n = node.size();
                std::vector<Real> best(n, limit);
                std::vector<char> done(n, 0);
                best[0] = 0.0;
                for (std::size_t round = 0; round < n; ++round) {
                    std::size_t u = n;
                    for (std::size_t k = 0; k < n; ++k) {
                        if (!done[k] && best[k] < limit && (u == n || best[k] < best[u])) {
                            u = k;
                        }
                    }
                    if (u == n || u == 1) {
                        break;
                    }
                    done[u] = 1;
                    for (std::size_t k = 0; k < n; ++k) {
                        if (done[k]) {
                            continue;
                        }
                        const Real d = best[u] + norm(node[k] - node[u]);
                        if (d < best[k] && !through_covered(covered, face, node[u], node[k])) {
                            best[k] = d;
                        }
                    }
                }
                return best[1];
            }

            // The support of the reconstruction of every surface patch (9.3): the patch itself, the
            // patches that share an edge with it and those one more shared edge away, whose discs
            // meet its disc (the diagonal ones). Never a patch that is merely near: two patches on
            // the two sides of a thin wall or of a contact line are near and are not neighbours.
            // With `dark` (by patch: 1 where no light can ever arrive, see fix_support) a support
            // holds only patches of its own kind, and never reaches through a patch of the other
            // kind: light is discontinuous at the border of what can be lit and what cannot. And a lit patch's
            // support holds only the patches joined to it by OPEN surface within the reach: two patches (one hop or
            // two hops of the shared edges) are in each other's support when their supports meet along the shortest
            // path over open surface between their centroids (a straight segment where it is open, around a covered
            // part's corners where it is not: through a slit's opening within the reach it is in, around a wall
            // beyond it is out). `covered` is empty where nothing is covered.
            void build_support_of(std::vector<Patch>& patches, const std::vector<std::vector<int>>& adjacent,
                                  const std::vector<char>* dark, const CoveredParts* covered) {
                const auto kind = [&](int q) { return dark != nullptr && (*dark)[static_cast<std::size_t>(q)] != 0; };
                // Each patch's support is its own (it writes only its `neighbours` and reads no other's).
                const long count = static_cast<long>(patches.size());
                std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 16)
                for (long qi = 0; qi < count; ++qi) {
                    try {
                        const std::size_t q = static_cast<std::size_t>(qi);
                        Patch& p = patches[q];
                        if (p.box) {
                            continue;
                        }
                        p.neighbours.assign(1, static_cast<int>(q));
                        const bool mine = kind(static_cast<int>(q));
                        std::vector<int> reach;
                        for (const int a : adjacent[q]) {
                            if (kind(a) != mine) {
                                continue;
                            }
                            reach.push_back(a);
                            for (const int b : adjacent[static_cast<std::size_t>(a)]) {
                                if (kind(b) == mine) {
                                    reach.push_back(b);
                                }
                            }
                        }
                        std::sort(reach.begin(), reach.end());
                        reach.erase(std::unique(reach.begin(), reach.end()), reach.end());
                        for (const int r : reach) {
                            const Patch& other = patches[static_cast<std::size_t>(r)];
                            if (r == static_cast<int>(q)) {
                                continue;
                            }
                            if (mine || p.face < 0 || p.face != other.face ||
                                !through_covered(covered, p.face, p.centroid, other.centroid)) {
                                if (supports_meet(other, p)) {
                                    p.neighbours.push_back(r);
                                }
                                continue;
                            }
                            // The straight line between the centroids crosses a covered part: the supports meet over
                            // the path around it when that path is shorter than the extents of the two supports along
                            // the joining line (the same sum the straight test uses).
                            const Vec3 d = other.centroid - p.centroid;
                            const Real distance = length(d);
                            if (!(distance > 0.0)) {
                                continue;
                            }
                            const Vec3 u = (1.0 / distance) * d;
                            const Real reach_sum = support_along(other, u) + support_along(p, u);
                            const auto euclid = [](Vec3 v) { return length(v); };
                            if (open_length(covered, p.face, p.centroid, other.centroid, euclid, reach_sum) <
                                reach_sum) {
                                p.neighbours.push_back(r);
                            }
                        }
                    } catch (...) {
#pragma omp critical(bolt_support_failure)
                        if (!failure) {
                            failure = std::current_exception();
                        }
                    }
                }
                if (failure) {
                    std::rethrow_exception(failure);
                }
            }

            // The meshes that are opaque matter (no light inside): every mesh but one with a
            // transmitting piece.
            std::map<int, char> opaque_meshes(const Scene& scene, const std::vector<Piece>& pieces) {
                std::map<int, char> opaque;
                for (const Piece& pc : pieces) {
                    if (pc.mesh >= 0) {
                        char& o = opaque.emplace(pc.mesh, char(1)).first->second;
                        if (scene.materials[static_cast<std::size_t>(pc.material)].transmission > 0.0) {
                            o = 0;
                        }
                    }
                }
                return opaque;
            }

            // The geometry of a formula cell from its pieces and entries alone (see PatchShape): the planes, part A
            // (shape_a_host) and the rest (shape_finish); a maker (patch_maker.hpp) may make part A instead
            // (prefill_shapes).
            std::shared_ptr<const PatchShape> build_shape(const Scene&, const std::vector<Piece>& pieces,
                                                          const CellGeometry& geometry, const CellEntries& entries,
                                                          bool with_boxes, long& probes) {
                const std::vector<Plane3> planes = shape_planes(geometry);
                std::unique_ptr<ShapeA> a = shape_a_host(pieces, geometry, entries, planes, nullptr);
                return shape_finish(pieces, geometry, entries, with_boxes, probes, std::move(*a), nullptr);
            }

            // The shapes made so far, by key: one entry a key, locked while it is made so that
            // cells of one geometry made at once make it once; held weakly, so that a shape no cell
            // uses any more is made again if asked for.
            class ShapeCache {
            public:
                template <class Make> std::shared_ptr<const PatchShape> get(ShapeKey key, const Make& make) {
                    std::shared_ptr<Entry> entry;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        entry = find_or_add(std::move(key));
                    }
                    std::lock_guard<std::mutex> lock(entry->mutex);
                    std::shared_ptr<const PatchShape> shape = entry->shape.lock();
                    if (!shape) {
                        shape = make();
                        entry->shape = shape;
                    }
                    return shape;
                }

                // The shape of a key made elsewhere (a prefill): a cell that asks for the key takes it while it is
                // held.
                void put(ShapeKey key, const std::shared_ptr<const PatchShape>& shape) {
                    std::shared_ptr<Entry> entry;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        entry = find_or_add(std::move(key));
                    }
                    std::lock_guard<std::mutex> lock(entry->mutex);
                    entry->shape = shape;
                }

            private:
                struct Entry {
                    std::mutex mutex;
                    std::weak_ptr<const PatchShape> shape;
                };
                // The entry of a key: the keys of one hash are compared whole (a roundoff-sized coordinate difference
                // can change a tie in the neighbour stencil: the first concurrent builder must not pick that stencil
                // for another cell).
                std::shared_ptr<Entry> find_or_add(ShapeKey&& key) {
                    auto& bucket = by_hash_[key.hash];
                    for (auto& [other, e] : bucket) {
                        if (same_shape_key(other, key)) {
                            return e;
                        }
                    }
                    auto entry = std::make_shared<Entry>();
                    bucket.emplace_back(std::move(key), entry);
                    return entry;
                }
                std::mutex mutex_;
                std::unordered_map<std::uint64_t, std::vector<std::pair<ShapeKey, std::shared_ptr<Entry>>>> by_hash_;
            };

            ShapeCache& shape_cache() {
                static ShapeCache cache;
                return cache;
            }

        }  // namespace

        // ---- the key of a cell's geometry (see ShapeKey) ----

        namespace {

            std::uint64_t mix64(std::uint64_t z) {
                z += 0x9e3779b97f4a7c15ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            }
            // An element at a position: the hash of a key is the sum of these (the order it is made in does not
            // matter).
            std::uint64_t term(std::uint64_t at, std::uint64_t x) {
                return mix64(x + at * 0xd1b54a32d192ed03ULL);
            }
            // A number as the key holds it: its bits, a zero a zero.
            std::uint64_t bits_of(Real r) {
                if (r == 0.0f) {
                    return 0;
                }
                std::uint32_t u;
                std::memcpy(&u, &r, sizeof u);
                return u;
            }
            std::uint64_t whole_hash(std::uint64_t words, std::uint64_t values, std::size_t nw, std::size_t nv) {
                return mix64(words ^ mix64(values + 0x632be59bd9b4e019ULL * (nw + 1) + nv));
            }

            // Where each part of a cell's key lies, and what its pieces' numbers are (labels by first appearance).
            struct KeyPlan {
                std::vector<int> material, mesh;  // by piece: the label of its material, of its mesh (-1)
                std::vector<char> opaque;         // by piece
                std::vector<std::size_t> entry_word, entry_value;  // by entry (one more): where its part starts
                std::size_t words_pieces = 0, values_pieces = 0;   // the first element of the pieces' part
                std::vector<std::size_t> chunk_value;              // by chunk of pieces: its first value
                std::uint64_t sum_words = 0, sum_values = 0;       // accumulated over the cell's units
            };
            constexpr long KEY_CHUNK = 8192;

            std::size_t piece_values(const Piece& pc) {
                return pc.face >= 0 ? 24 : 18;
            }

            // The head of the cell's key: its faces, the entry pieces' count and the pieces' count; the plan.
            void key_head(const Scene& scene, const std::vector<Piece>& pieces, const CellGeometry& geometry,
                          const CellEntries& entries, bool with_boxes, ShapeKey& key, KeyPlan& plan) {
                const std::size_t faces = geometry.faces.size();
                // sizes
                std::size_t head_words = 4 + 4 * faces + 1, head_values = 0;
                for (const FaceGeometry& f : geometry.faces) {
                    head_values += 9 + 2 * f.polygon.size();
                }
                const std::size_t ne = entries.pieces.size();
                plan.entry_word.assign(ne + 1, 0);
                plan.entry_value.assign(ne + 1, 0);
                plan.entry_word[0] = head_words;
                plan.entry_value[0] = head_values;
                for (std::size_t e = 0; e < ne; ++e) {
                    const EntryPiece& pc = entries.pieces[e];
                    std::size_t w =
                        4 + pc.polygons.size() + 1 + (e < entries.neighbours.size() ? entries.neighbours[e].size() : 0);
                    std::size_t v = 0;
                    for (const Polygon& poly : pc.polygons) {
                        v += 2 * poly.size();
                    }
                    plan.entry_word[e + 1] = plan.entry_word[e] + w;
                    plan.entry_value[e + 1] = plan.entry_value[e] + v;
                }
                plan.words_pieces = plan.entry_word[ne] + 1;
                plan.values_pieces = plan.entry_value[ne];
                // The pieces' labels, as the first version made them.
                int max_mesh = -1;
                for (const Piece& pc : pieces) {
                    max_mesh = std::max(max_mesh, pc.mesh);
                }
                std::vector<char> opaque_of(static_cast<std::size_t>(max_mesh + 1), char(1));
                for (const Piece& pc : pieces) {
                    if (pc.mesh >= 0 && scene.materials[static_cast<std::size_t>(pc.material)].transmission > 0.0f) {
                        opaque_of[static_cast<std::size_t>(pc.mesh)] = 0;
                    }
                }
                std::vector<int> material_label(scene.materials.size(), -1), mesh_label(opaque_of.size(), -1);
                int materials = 0, meshes = 0;
                plan.material.resize(pieces.size());
                plan.mesh.resize(pieces.size());
                plan.opaque.resize(pieces.size());
                plan.chunk_value.clear();
                std::size_t values = plan.values_pieces;
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    const Piece& pc = pieces[j];
                    if (static_cast<long>(j) % KEY_CHUNK == 0) {
                        plan.chunk_value.push_back(values);
                    }
                    values += piece_values(pc);
                    int& m = material_label[static_cast<std::size_t>(pc.material)];
                    if (m < 0) {
                        m = materials++;
                    }
                    plan.material[j] = m;
                    if (pc.mesh >= 0) {
                        int& l = mesh_label[static_cast<std::size_t>(pc.mesh)];
                        if (l < 0) {
                            l = meshes++;
                        }
                        plan.mesh[j] = l;
                        plan.opaque[j] = opaque_of[static_cast<std::size_t>(pc.mesh)] != 0 ? 1 : 0;
                    } else {
                        plan.mesh[j] = -1;
                        plan.opaque[j] = 0;
                    }
                }
                const std::size_t words = plan.words_pieces + 5 * pieces.size();
                key.words.resize(words);
                key.values.resize(values);

                // The head itself.
                std::uint64_t sw = 0, sv = 0;
                std::size_t wi = 0, vi = 0;
                const auto word = [&](std::uint64_t x) {
                    key.words[wi] = x;
                    sw += term(wi, x);
                    ++wi;
                };
                const auto word_int = [&](int i) { word(static_cast<std::uint64_t>(i)); };
                const auto value = [&](Real r) {
                    key.values[vi] = r;
                    sv += term(vi, bits_of(r));
                    ++vi;
                };
                word(0x666f726d5f736870ULL);
                word_int(geometry.K);
                word_int(with_boxes ? 1 : 0);
                word_int(static_cast<int>(faces));
                for (const FaceGeometry& f : geometry.faces) {
                    word_int(f.hand);
                    word_int(f.grid.nu);
                    word_int(f.grid.nv);
                    for (const Vec3 v : {f.origin, f.eu, f.ev}) {
                        value(v.x);
                        value(v.y);
                        value(v.z);
                    }
                    word_int(static_cast<int>(f.polygon.size()));
                    for (const Vec2& v : f.polygon) {
                        value(v.x);
                        value(v.y);
                    }
                }
                word_int(static_cast<int>(ne));
                wi = plan.words_pieces - 1;
                word_int(static_cast<int>(pieces.size()));
                plan.sum_words = sw;
                plan.sum_values = sv;
            }

            // Entry pieces e in [begin, end): their words and values; returns the sums.
            void key_entries(const CellEntries& entries, const KeyPlan& plan, long begin, long end, ShapeKey& key,
                             std::uint64_t* sum_words, std::uint64_t* sum_values) {
                std::uint64_t sw = 0, sv = 0;
                for (long e = begin; e < end; ++e) {
                    const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(e)];
                    std::size_t wi = plan.entry_word[static_cast<std::size_t>(e)];
                    std::size_t vi = plan.entry_value[static_cast<std::size_t>(e)];
                    const auto word = [&](std::uint64_t x) {
                        key.words[wi] = x;
                        sw += term(wi, x);
                        ++wi;
                    };
                    const auto word_int = [&](int i) { word(static_cast<std::uint64_t>(i)); };
                    word_int(pc.face);
                    word_int(pc.iu);
                    word_int(pc.iv);
                    word_int(static_cast<int>(pc.polygons.size()));
                    for (const Polygon& poly : pc.polygons) {
                        word_int(static_cast<int>(poly.size()));
                        for (const Vec2& v : poly) {
                            key.values[vi] = v.x;
                            sv += term(vi, bits_of(v.x));
                            ++vi;
                            key.values[vi] = v.y;
                            sv += term(vi, bits_of(v.y));
                            ++vi;
                        }
                    }
                    const std::size_t count = static_cast<std::size_t>(e) < entries.neighbours.size()
                                                  ? entries.neighbours[static_cast<std::size_t>(e)].size()
                                                  : 0;
                    word_int(static_cast<int>(count));
                    for (std::size_t k = 0; k < count; ++k) {
                        word_int(entries.neighbours[static_cast<std::size_t>(e)][k].piece);
                    }
                }
                *sum_words = sw;
                *sum_values = sv;
            }

            // Pieces j in [begin, end): their words and values; returns the sums.
            void key_pieces(const std::vector<Piece>& pieces, const KeyPlan& plan, long begin, long end, ShapeKey& key,
                            std::uint64_t* sum_words, std::uint64_t* sum_values) {
                std::uint64_t sw = 0, sv = 0;
                std::size_t wi = plan.words_pieces + 5 * static_cast<std::size_t>(begin);
                std::size_t vi = plan.chunk_value[static_cast<std::size_t>(begin / KEY_CHUNK)];
                const auto word = [&](std::uint64_t x) {
                    key.words[wi] = x;
                    sw += term(wi, x);
                    ++wi;
                };
                const auto value = [&](Real r) {
                    key.values[vi] = r;
                    sv += term(vi, bits_of(r));
                    ++vi;
                };
                const auto value3 = [&](Vec3 v) {
                    value(v.x);
                    value(v.y);
                    value(v.z);
                };
                for (long j = begin; j < end; ++j) {
                    const Piece& pc = pieces[static_cast<std::size_t>(j)];
                    const std::size_t u = static_cast<std::size_t>(j);
                    word(static_cast<std::uint64_t>(pc.face));
                    word(pc.two_sided ? 1u : 0u);
                    word(static_cast<std::uint64_t>(plan.material[u]));
                    word(static_cast<std::uint64_t>(plan.mesh[u]));
                    word(static_cast<std::uint64_t>(plan.opaque[u]));
                    for (const Vec3& p : pc.p) {
                        value3(p);
                    }
                    value3(pc.frame.m);
                    value3(pc.frame.t1);
                    value3(pc.frame.t2);
                    if (pc.face >= 0) {
                        for (const Vec2& s : pc.st) {
                            value(s.x);
                            value(s.y);
                        }
                    }
                }
                *sum_words = sw;
                *sum_values = sv;
            }

            struct KeyChunk {
                std::size_t cell;
                int kind;  // 0 entry pieces, 1 pieces
                long begin, end;
            };

        }  // namespace

        bool same_shape_key(const ShapeKey& a, const ShapeKey& b) {
            if (a.hash != b.hash || a.words.size() != b.words.size() || a.values.size() != b.values.size() ||
                std::memcmp(a.words.data(), b.words.data(), a.words.size() * sizeof(std::uint64_t)) != 0) {
                return false;
            }
            for (std::size_t i = 0; i < a.values.size(); ++i) {
                if (!(a.values[i] == b.values[i])) {
                    return false;
                }
            }
            return true;
        }

        std::vector<ShapeKey> shape_keys(const Scene& scene, const std::vector<PrefillCell>& cells) {
            const std::size_t n = cells.size();
            std::vector<ShapeKey> keys(n);
            std::vector<KeyPlan> plans(n);
            std::exception_ptr failure;
            const auto guarded = [&failure](const auto& body) {
                try {
                    body();
                } catch (...) {
#pragma omp critical(bolt_shape_keys_failure)
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            };
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < static_cast<long>(n); ++c) {
                guarded([&] {
                    const std::size_t u = static_cast<std::size_t>(c);
                    key_head(scene, *cells[u].pieces, *cells[u].geometry, *cells[u].entries, cells[u].with_boxes,
                             keys[u], plans[u]);
                });
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
            std::vector<KeyChunk> chunks;
            for (std::size_t c = 0; c < n; ++c) {
                const long ne = static_cast<long>(cells[c].entries->pieces.size());
                const long np = static_cast<long>(cells[c].pieces->size());
                for (long b = 0; b < ne; b += 2048) {
                    chunks.push_back({c, 0, b, std::min(ne, b + 2048)});
                }
                for (long b = 0; b < np; b += KEY_CHUNK) {
                    chunks.push_back({c, 1, b, std::min(np, b + KEY_CHUNK)});
                }
            }
            std::vector<std::uint64_t> sum_w(chunks.size(), 0), sum_v(chunks.size(), 0);
#pragma omp parallel for schedule(dynamic, 1)
            for (long k = 0; k < static_cast<long>(chunks.size()); ++k) {
                guarded([&] {
                    const KeyChunk& ch = chunks[static_cast<std::size_t>(k)];
                    const PrefillCell& cell = cells[ch.cell];
                    if (ch.kind == 0) {
                        key_entries(*cell.entries, plans[ch.cell], ch.begin, ch.end, keys[ch.cell],
                                    &sum_w[static_cast<std::size_t>(k)], &sum_v[static_cast<std::size_t>(k)]);
                    } else {
                        key_pieces(*cell.pieces, plans[ch.cell], ch.begin, ch.end, keys[ch.cell],
                                   &sum_w[static_cast<std::size_t>(k)], &sum_v[static_cast<std::size_t>(k)]);
                    }
                });
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
            for (std::size_t k = 0; k < chunks.size(); ++k) {
                plans[chunks[k].cell].sum_words += sum_w[k];
                plans[chunks[k].cell].sum_values += sum_v[k];
            }
            for (std::size_t c = 0; c < n; ++c) {
                keys[c].hash =
                    whole_hash(plans[c].sum_words, plans[c].sum_values, keys[c].words.size(), keys[c].values.size());
            }
            return keys;
        }

        ShapeKey shape_key(const Scene& scene, const std::vector<Piece>& pieces, const CellGeometry& geometry,
                           const CellEntries& entries, bool with_boxes) {
            // One cell: the same routine, its loops run by the caller's threads (a cell's own thread when the cells
            // express in parallel: nested regions run alone).
            std::vector<PrefillCell> one(1);
            one[0] = {&pieces, &geometry, &entries, with_boxes};
            return std::move(shape_keys(scene, one)[0]);
        }

        // The first version of the key, written plainly: integers and numbers in the order of the cell's parts, one
        // thread, then the hash of the finished arrays.
        ShapeKey shape_key_reference(const Scene& scene, const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                     const CellEntries& entries, bool with_boxes) {
            ShapeKey key;
            const auto exact = [&](std::uint64_t w) { key.words.push_back(w); };
            const auto exact_int = [&](int i) { key.words.push_back(static_cast<std::uint64_t>(i)); };
            const auto number = [&](Real r) { key.values.push_back(r); };
            const auto length3 = [&](Vec3 v) {
                number(v.x);
                number(v.y);
                number(v.z);
            };
            exact(0x666f726d5f736870ULL);
            exact_int(geometry.K);
            exact_int(with_boxes ? 1 : 0);
            exact_int(static_cast<int>(geometry.faces.size()));
            for (const FaceGeometry& f : geometry.faces) {
                exact_int(f.hand);
                exact_int(f.grid.nu);
                exact_int(f.grid.nv);
                length3(f.origin);
                length3(f.eu);
                length3(f.ev);
                exact_int(static_cast<int>(f.polygon.size()));
                for (const Vec2& v : f.polygon) {
                    number(v.x);
                    number(v.y);
                }
            }
            exact_int(static_cast<int>(entries.pieces.size()));
            for (std::size_t e = 0; e < entries.pieces.size(); ++e) {
                const EntryPiece& pc = entries.pieces[e];
                exact_int(pc.face);
                exact_int(pc.iu);
                exact_int(pc.iv);
                exact_int(static_cast<int>(pc.polygons.size()));
                for (const Polygon& poly : pc.polygons) {
                    exact_int(static_cast<int>(poly.size()));
                    for (const Vec2& v : poly) {
                        number(v.x);
                        number(v.y);
                    }
                }
                const std::size_t count = e < entries.neighbours.size() ? entries.neighbours[e].size() : 0;
                exact_int(static_cast<int>(count));
                for (std::size_t k = 0; k < count; ++k) {
                    exact_int(entries.neighbours[e][k].piece);
                }
            }
            const std::map<int, char> opaque = opaque_meshes(scene, pieces);
            std::map<int, int> material_label, mesh_label;
            exact_int(static_cast<int>(pieces.size()));
            for (const Piece& pc : pieces) {
                exact_int(pc.face);
                exact_int(pc.two_sided ? 1 : 0);
                exact_int(material_label.emplace(pc.material, static_cast<int>(material_label.size())).first->second);
                exact_int(pc.mesh < 0 ? -1
                                      : mesh_label.emplace(pc.mesh, static_cast<int>(mesh_label.size())).first->second);
                exact_int(pc.mesh >= 0 && opaque.at(pc.mesh) != 0 ? 1 : 0);
                for (const Vec3& p : pc.p) {
                    length3(p);
                }
                length3(pc.frame.m);
                length3(pc.frame.t1);
                length3(pc.frame.t2);
                if (pc.face >= 0) {
                    for (const Vec2& s : pc.st) {
                        number(s.x);
                        number(s.y);
                    }
                }
            }
            std::uint64_t sw = 0, sv = 0;
            for (std::size_t i = 0; i < key.words.size(); ++i) {
                sw += term(i, key.words[i]);
            }
            for (std::size_t i = 0; i < key.values.size(); ++i) {
                sv += term(i, bits_of(key.values[i]));
            }
            key.hash = whole_hash(sw, sv, key.words.size(), key.values.size());
            return key;
        }

        // ---- the patches' geometry in two parts (docs: formula-2): A, made from the pieces alone (the lattice's
        // planes, the fragments, the patches before the sliver merge, their graph and the surfaces), here by the host
        // and by a maker (a device) as it likes; and what the host finishes. ----

        std::vector<Plane3> shape_planes(const CellGeometry& geometry) {
            std::vector<Plane3> planes;
            Real scale = 0.0;
            for (const FaceGeometry& f : geometry.faces) {
                scale = std::max({scale, length(f.eu), length(f.ev)});
            }
            const Real tol = numerics().plane_group_distance * scale;

            // The lattice: the planes of the faces' position grids.
            const auto add_plane = [&](Vec3 n, Vec3 through) {
                n = normalize(n);
                const Real d = dot(n, through);
                for (const Plane3& q : planes) {
                    const Real c = dot(n, q.n);
                    if (std::abs(c) >= 1.0 - numerics().plane_group_normal &&
                        std::abs(d - (c > 0.0 ? q.d : -q.d)) <= tol) {
                        return;
                    }
                }
                planes.push_back({n, d});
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
            return planes;
        }

        namespace {

            using patch_clip::V2;
            using patch_clip::V3;

            const V3* as_v3(const Poly3& p) {
                static_assert(sizeof(Vec3) == sizeof(V3), "the host's corners and the clip's are three floats");
                return reinterpret_cast<const V3*>(p.data());
            }

            patch_clip::Numbers clip_numbers() {
                return {numerics().owned_sliver, numerics().polygon_vertex_merge, numerics().component_edge};
            }

            // The fragments of a piece of the original builder, for a piece the shared routine has no room for (more
            // than MAX_CROSSING planes cross it, or a part has more than MAX_CORNERS corners): the same clip on
            // vectors.
            void legacy_fragments(const Piece& pc, std::size_t j, const std::vector<Plane3>& planes, Real tol,
                                  const std::vector<int>& cross_list, std::vector<Fragment>* out,
                                  std::vector<std::vector<char>>* out_signs) {
                const Poly3 whole{pc.p[0], pc.p[1], pc.p[2]};
                const Real sliver = numerics().owned_sliver * poly_area(whole);
                std::vector<std::pair<Poly3, std::vector<char>>> parts;
                parts.push_back({whole, {}});
                for (const int k : cross_list) {
                    std::vector<std::pair<Poly3, std::vector<char>>> next;
                    for (const auto& [poly, signs] : parts) {
                        Poly3 half[2] = {clip_poly(poly, planes[static_cast<std::size_t>(k)], true),
                                         clip_poly(poly, planes[static_cast<std::size_t>(k)], false)};
                        const Real part[2] = {half[0].empty() ? Real(0.0) : poly_area(half[0]),
                                              half[1].empty() ? Real(0.0) : poly_area(half[1])};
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
                (void)tol;
                for (auto& [poly, signs] : parts) {
                    Fragment f;
                    f.piece = static_cast<int>(j);
                    f.poly = std::move(poly);
                    f.area = poly_area(f.poly);
                    if (!(f.area > 0.0)) {
                        continue;
                    }
                    f.centroid = poly_centroid(f.poly);
                    f.normal = pc.frame.m;
                    out->push_back(std::move(f));
                    out_signs->push_back(std::move(signs));
                }
            }

        }  // namespace

        void index_fragments_signs(PatchShape& S, const std::vector<Piece>& pieces) {
            S.by_signs.clear();
            S.by_signs.reserve(S.fragments.size());
            for (std::size_t i = 0; i < S.fragments.size(); ++i) {
                const Fragment& f = S.fragments[i];
                if (pieces[static_cast<std::size_t>(f.piece)].face < 0) {
                    S.by_signs[key_of(f.piece, S.signs[i])] = static_cast<int>(i);
                }
            }
        }

        void index_fragments_entries(PatchShape& S, const std::vector<Piece>& pieces) {
            S.by_entry.clear();
            S.by_piece.clear();
            S.piece_fragments.assign(pieces.size(), {});
            for (std::size_t i = 0; i < S.fragments.size(); ++i) {
                const Fragment& f = S.fragments[i];
                const int index = static_cast<int>(i);
                S.piece_fragments[static_cast<std::size_t>(f.piece)].push_back(index);
                if (pieces[static_cast<std::size_t>(f.piece)].face >= 0) {
                    S.by_entry[entry_key(f.piece, f.entry_piece)].push_back(index);
                    S.by_piece[f.entry_piece].push_back(index);
                }
            }
        }

        void index_fragments(PatchShape& S, const std::vector<Piece>& pieces) {
            index_fragments_signs(S, pieces);
            index_fragments_entries(S, pieces);
        }

        std::unique_ptr<ShapeA> shape_a_host(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                             const CellEntries& entries, const std::vector<Plane3>& planes,
                                             ShapeAStats* stats) {
            auto out = std::make_unique<ShapeA>();
            PatchShape& S = out->shape;
            const int K = geometry.K;
            S.K = K;
            S.planes = planes;
            Real scale = 0.0;
            for (const FaceGeometry& f : geometry.faces) {
                scale = std::max({scale, length(f.eu), length(f.ev)});
            }
            const Real tol = numerics().plane_group_distance * scale;
            const patch_clip::Numbers num = clip_numbers();
            std::vector<patch_clip::Plane> cplanes(planes.size());
            for (std::size_t k = 0; k < planes.size(); ++k) {
                cplanes[k] = {{planes[k].n.x, planes[k].n.y, planes[k].n.z}, planes[k].d};
            }
            ShapeAStats local;
            ShapeAStats& st = stats ? *stats : local;

            // The fragments. A surface in no face: clipped by the lattice planes that cross it (patch_clip.hpp). A part
            // of a clip whose area is a sliver of the triangle's (owned_sliver: below the rounding of the area it is
            // part of) is no fragment of its own: the polygon stays whole, with its larger part, so that no state of a
            // vanishing measure is made where a plane passes through a corner.
            S.crossing.assign(pieces.size(), {});
            std::vector<std::vector<char>> box_signs;
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                const Piece& pc = pieces[j];
                if (pc.face >= 0) {
                    continue;
                }
                const V3 tri[3] = {{pc.p[0].x, pc.p[0].y, pc.p[0].z},
                                   {pc.p[1].x, pc.p[1].y, pc.p[1].z},
                                   {pc.p[2].x, pc.p[2].y, pc.p[2].z}};
                int cross[patch_clip::MAX_CROSSING];
                const int nc =
                    patch_clip::crossing_planes(tri, cplanes.data(), static_cast<int>(cplanes.size()), tol, cross);
                std::vector<Fragment> made;
                std::vector<std::vector<char>> made_signs;
                std::vector<int> cross_list;
                bool ok = nc >= 0;
                if (ok) {
                    cross_list.assign(cross, cross + nc);
                    ok = patch_clip::fragments_of_piece(
                        num, tri, cplanes.data(), cross, nc,
                        [&](const patch_clip::Poly& poly, std::uint64_t signs, float area) {
                            Fragment f;
                            f.piece = static_cast<int>(j);
                            f.poly.resize(static_cast<std::size_t>(poly.n));
                            for (int v = 0; v < poly.n; ++v) {
                                f.poly[static_cast<std::size_t>(v)] = {poly.v[v].x, poly.v[v].y, poly.v[v].z};
                            }
                            f.area = area;
                            const V3 c = patch_clip::poly_centroid(poly);
                            f.centroid = {c.x, c.y, c.z};
                            f.normal = pc.frame.m;
                            std::vector<char> s(static_cast<std::size_t>(nc));
                            for (int b = 0; b < nc; ++b) {
                                s[static_cast<std::size_t>(b)] = ((signs >> b) & 1) != 0 ? 1 : -1;
                            }
                            made.push_back(std::move(f));
                            made_signs.push_back(std::move(s));
                        });
                }
                if (!ok) {
                    // No room in the shared routine's arrays: the original vectors.
                    ++st.legacy_pieces;
                    made.clear();
                    made_signs.clear();
                    cross_list.clear();
                    for (std::size_t k = 0; k < planes.size(); ++k) {
                        Real lo = planes[k].value(pc.p[0]), hi = lo;
                        for (int c = 1; c < 3; ++c) {
                            const Real v = planes[k].value(pc.p[static_cast<std::size_t>(c)]);
                            lo = std::min(lo, v);
                            hi = std::max(hi, v);
                        }
                        if (lo < -tol && hi > tol) {
                            cross_list.push_back(static_cast<int>(k));
                        }
                    }
                    legacy_fragments(pc, j, planes, tol, cross_list, &made, &made_signs);
                }
                st.most_crossing = std::max(st.most_crossing, static_cast<int>(cross_list.size()));
                st.most_fragments = std::max(st.most_fragments, static_cast<long>(made.size()));
                S.crossing[j] = cross_list;
                for (std::size_t m = 0; m < made.size(); ++m) {
                    Fragment& f = made[m];
                    std::vector<char> box;
                    for (const Plane3& pl : planes) {
                        box.push_back(pl.value(f.centroid) >= -tol ? 1 : -1);
                    }
                    box_signs.push_back(std::move(box));
                    S.signs.push_back(std::move(made_signs[m]));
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
                patch_clip::Poly2 tri;
                tri.n = 3;
                tri.over = false;
                for (int c = 0; c < 3; ++c) {
                    tri.v[c] = {pc.st[static_cast<std::size_t>(c)].x, pc.st[static_cast<std::size_t>(c)].y};
                }
                patch_clip::counter_clockwise(&tri);
                const Polygon tri_host = counter_clockwise({pc.st[0], pc.st[1], pc.st[2]});
                const Real sliver = numerics().owned_sliver * patch_clip::area2(tri);
                for (const int e : entry_pieces[static_cast<std::size_t>(pc.face)]) {
                    for (const Polygon& cell : entries.pieces[static_cast<std::size_t>(e)].polygons) {
                        static_assert(sizeof(Vec2) == sizeof(V2), "the host's corners and the clip's are two floats");
                        patch_clip::Poly2 part_s;
                        patch_clip::intersect_convex2(tri, reinterpret_cast<const V2*>(cell.data()),
                                                      static_cast<int>(cell.size()), num.polygon_vertex_merge, &part_s);
                        Polygon part;
                        if (part_s.over) {
                            ++st.legacy_pairs;
                            part = intersect_convex(tri_host, cell);
                        } else {
                            part.resize(static_cast<std::size_t>(part_s.n));
                            for (int v = 0; v < part_s.n; ++v) {
                                part[static_cast<std::size_t>(v)] = {part_s.v[v].x, part_s.v[v].y};
                            }
                        }
                        const Real a2 = part.size() >= 3 ? area(part) : 0.0;
                        if (!(a2 > sliver)) {
                            // No part, or a sliver of the triangle's area (rounding of the clip at an entry piece's
                            // border): no fragment, so no state of a measure no line can reach.
                            S.dropped_slivers += a2 > 0.0 ? 1 : 0;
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
                        S.signs.push_back({});
                        box_signs.push_back({});
                        S.fragments.push_back(std::move(f));
                    }
                }
            }
            index_fragments(S, pieces);

            // The patches: fragments of one box (entry piece), side and material that share an
            // edge and whose normals lie within the crease angle. The sweep along x stops at the
            // largest reach any pair of the group can have, not at the reach of the pair in hand
            // (a later fragment of a longer edge reaches farther).
            const Real crease_cosine = std::sqrt(1.0 - 1.0 / (static_cast<Real>(K) * K));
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
                Real longest = 0.0;
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = S.fragments[static_cast<std::size_t>(members[m])].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y), std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y), std::max(hi[m].z, v.z)};
                    }
                    longest = std::max(longest, patch_clip::poly_extent(as_v3(poly), static_cast<int>(poly.size())));
                }
                const Real reach_most = numerics().component_edge * longest;
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    return lo[a].x < lo[b].x || (lo[a].x == lo[b].x && a < b);
                });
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
                            numerics().component_edge *
                            std::max(patch_clip::poly_extent(as_v3(fa.poly), static_cast<int>(fa.poly.size())),
                                     patch_clip::poly_extent(as_v3(fb.poly), static_cast<int>(fb.poly.size())));
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach || lo[ib].z > hi[ia].z + reach ||
                            hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (patch_clip::share_edge(as_v3(fa.poly), static_cast<int>(fa.poly.size()), as_v3(fb.poly),
                                                   static_cast<int>(fb.poly.size()), reach, reach)) {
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
                Real longest = 0.0;
                for (std::size_t m = 0; m < n; ++m) {
                    const Poly3& poly = S.fragments[static_cast<std::size_t>(members[m].first)].poly;
                    lo[m] = hi[m] = poly[0];
                    for (const Vec3& v : poly) {
                        lo[m] = {std::min(lo[m].x, v.x), std::min(lo[m].y, v.y), std::min(lo[m].z, v.z)};
                        hi[m] = {std::max(hi[m].x, v.x), std::max(hi[m].y, v.y), std::max(hi[m].z, v.z)};
                    }
                    longest = std::max(longest, patch_clip::poly_extent(as_v3(poly), static_cast<int>(poly.size())));
                }
                const Real reach_most = numerics().component_edge * longest;
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    return lo[a].x < lo[b].x || (lo[a].x == lo[b].x && a < b);
                });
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
                            numerics().component_edge *
                            std::max(patch_clip::poly_extent(as_v3(fa.poly), static_cast<int>(fa.poly.size())),
                                     patch_clip::poly_extent(as_v3(fb.poly), static_cast<int>(fb.poly.size())));
                        if (lo[ib].y > hi[ia].y + reach || hi[ib].y < lo[ia].y - reach || lo[ib].z > hi[ia].z + reach ||
                            hi[ib].z < lo[ia].z - reach) {
                            continue;
                        }
                        if (dot(fa.normal, fb.normal) < crease_cosine) {
                            continue;
                        }
                        if (patch_clip::share_edge(as_v3(fa.poly), static_cast<int>(fa.poly.size()), as_v3(fb.poly),
                                                   static_cast<int>(fb.poly.size()), reach, reach)) {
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
            out->box_signs = std::move(box_signs);
            return out;
        }

        std::shared_ptr<const PatchShape> shape_finish(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                                       const CellEntries& entries, bool with_boxes, long& probes,
                                                       ShapeA&& a, FinishLaps* laps) {
            auto shape = std::make_shared<PatchShape>(std::move(a.shape));
            PatchShape& S = *shape;
            FinishLaps spare;
            FinishLaps& timing = laps ? *laps : spare;
            auto lap_from = std::chrono::steady_clock::now();
            const auto lap = [&](int k) {
                const auto now = std::chrono::steady_clock::now();
                timing.seconds[k] += std::chrono::duration<float>(now - lap_from).count();
                lap_from = std::chrono::steady_clock::now();
            };
            // The parts of the faces' entry pieces (pieces that share an edge within one part are
            // the assembly's neighbours), and by patch the part its entry piece is in (-1: none).
            UnionFind entry_parts(entries.pieces.size());
            for (std::size_t e = 0; e < entries.neighbours.size(); ++e) {
                for (const EntryNeighbour& nb : entries.neighbours[e]) {
                    entry_parts.join(static_cast<int>(e), nb.piece);
                }
            }
            const auto parts_of = [&](const std::vector<Patch>& patches) {
                std::vector<int> part(patches.size(), -1);
                for (std::size_t q = 0; q < patches.size(); ++q) {
                    for (const int fi : patches[q].fragments) {
                        const int piece = S.fragments[static_cast<std::size_t>(fi)].entry_piece;
                        if (piece >= 0) {
                            part[q] = entry_parts.find(piece);
                            break;
                        }
                    }
                }
                return part;
            };

            // The SLIVER patches: a patch whose area is below numerics().patch_sliver_share of its
            // largest neighbour's (a neighbour that shares an edge with it, on one side of one
            // material, within ONE BIN PART of a face's entry pieces: never across a bin's border,
            // a part's border or a contact line) is merged into that neighbour, the smallest first, a
            // neighbour that has taken others counted with them. The cut by the lattice planes and the
            // entry pieces leaves such patches. A sliver that lies in another bin than its neighbour is
            // a patch of its own, as the definition says (an interior patch is one connected piece of
            // surface inside one face-bin part): what the merge protected against, a small patch
            // taking a full patch's weight, cannot happen, for a patch is read by itself alone and its
            // reach (its stencil and the extent of its slope's fit) is its own size, `half`, taken from its
            // own fragments.
            {
                const std::size_t n = S.patches.size();
                const std::vector<int> part = parts_of(S.patches);
                // The bin of a patch lying in a face: its entry piece (every fragment of one patch of a
                // surface in a face has the same one before the merge); -1 for a surface that lies in no face.
                std::vector<int> bin(n, -1);
                for (std::size_t q = 0; q < n; ++q) {
                    const Fragment& f = S.fragments[static_cast<std::size_t>(S.patches[q].fragments.front())];
                    if (pieces[static_cast<std::size_t>(f.piece)].face >= 0) {
                        bin[q] = f.entry_piece;
                    }
                }
                const auto same_part = [&](std::size_t a, std::size_t b) {
                    return (part[a] < 0 || part[b] < 0 || part[a] == part[b]) &&
                           (bin[a] < 0 || bin[b] < 0 || bin[a] == bin[b]);
                };
                std::vector<Real> mass(n, 0.0);
                for (std::size_t q = 0; q < n; ++q) {
                    for (const int fi : S.patches[q].fragments) {
                        mass[q] += S.fragments[static_cast<std::size_t>(fi)].area;
                    }
                }
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(),
                                 [&](std::size_t a, std::size_t b) { return mass[a] < mass[b]; });
                UnionFind merged(n);
                std::vector<char> absorbed(n, 0);
                for (const std::size_t q : order) {
                    if (absorbed[q]) {
                        continue;
                    }
                    const int rq = merged.find(static_cast<int>(q));
                    int best = -1;
                    for (const int a : S.adjacent[q]) {
                        const int ra = merged.find(a);
                        if (ra == rq || !same_part(q, static_cast<std::size_t>(a))) {
                            continue;
                        }
                        if (best < 0 || mass[static_cast<std::size_t>(ra)] > mass[static_cast<std::size_t>(best)]) {
                            best = ra;
                        }
                    }
                    if (best >= 0 && mass[static_cast<std::size_t>(rq)] <
                                         numerics().patch_sliver_share * mass[static_cast<std::size_t>(best)]) {
                        const Real total = mass[static_cast<std::size_t>(rq)] + mass[static_cast<std::size_t>(best)];
                        merged.join(rq, best);
                        mass[static_cast<std::size_t>(merged.find(rq))] = total;
                        absorbed[q] = 1;
                    }
                }
                // The patches that are left, in the order of their first member, with the
                // fragments of the patches merged into them.
                std::map<int, int> index_of_root;
                std::vector<int> new_of(n, -1);
                std::vector<Patch> kept;
                std::vector<int> surface_of;
                for (std::size_t q = 0; q < n; ++q) {
                    const int root = merged.find(static_cast<int>(q));
                    auto it = index_of_root.find(root);
                    if (it == index_of_root.end()) {
                        it = index_of_root.emplace(root, static_cast<int>(kept.size())).first;
                        Patch p;
                        p.side = S.patches[q].side;
                        kept.push_back(std::move(p));
                        surface_of.push_back(a.surface[q]);
                    }
                    new_of[q] = it->second;
                    Patch& into = kept[static_cast<std::size_t>(it->second)];
                    into.fragments.insert(into.fragments.end(), S.patches[q].fragments.begin(),
                                          S.patches[q].fragments.end());
                }
                for (Fragment& f : S.fragments) {
                    for (int& id : f.patch) {
                        if (id >= 0) {
                            id = new_of[static_cast<std::size_t>(id)];
                        }
                    }
                }
                std::vector<std::vector<int>> adjacent(kept.size());
                for (std::size_t q = 0; q < n; ++q) {
                    for (const int a : S.adjacent[q]) {
                        if (new_of[q] != new_of[static_cast<std::size_t>(a)]) {
                            adjacent[static_cast<std::size_t>(new_of[q])].push_back(
                                new_of[static_cast<std::size_t>(a)]);
                        }
                    }
                }
                for (std::vector<int>& a : adjacent) {
                    std::sort(a.begin(), a.end());
                    a.erase(std::unique(a.begin(), a.end()), a.end());
                }
                for (std::size_t q = 0; q < kept.size(); ++q) {
                    kept[q].surface = surface_of[q];
                }
                S.patches = std::move(kept);
                S.adjacent = std::move(adjacent);
            }

            lap(0);
            // The triangles of a plane: a surface cut into several triangles (a quad has two) is one surface.
            std::map<int, int> plane_pieces;
            for (const Piece& pc : pieces) {
                ++plane_pieces[pc.plane];
            }
            lap(1);
            // The patches' geometric numbers: area, mean normal, frame, the face they lie in.
            for (Patch& p : S.patches) {
                std::sort(p.fragments.begin(), p.fragments.end());
                Vec3 mean{};
                for (const int fi : p.fragments) {
                    const Fragment& f = S.fragments[static_cast<std::size_t>(fi)];
                    const Piece& pc = pieces[static_cast<std::size_t>(f.piece)];
                    p.area += f.area;
                    mean = mean + (f.area * static_cast<Real>(p.side)) * f.normal;
                    if (p.face < 0 && pc.face >= 0) {
                        p.face = pc.face;
                    }
                }
                const Fragment& first = S.fragments[static_cast<std::size_t>(p.fragments.front())];
                p.normal = length(mean) > 0.0 ? normalize(mean) : static_cast<Real>(p.side) * first.normal;
                const Piece& first_piece = pieces[static_cast<std::size_t>(first.piece)];
                Vec3 t1 = first_piece.frame.t1 - dot(first_piece.frame.t1, p.normal) * p.normal;
                if (!(length(t1) > 0.0)) {
                    t1 = first_piece.frame.t2 - dot(first_piece.frame.t2, p.normal) * p.normal;
                }
                // THE SQUARES OF A FLAT SURFACE ARE THE SURFACE'S, NOT ITS TRIANGLES': a patch that lies in a plane
                // of several triangles of the cell (a quad cut by its diagonal) takes the frame of the plane, the
                // projection of the cell's axis the normal is farthest from (the first of equal ones), not the
                // tangent of the triangle its first fragment lies on. The tangents of the two triangles of a quad
                // differ by the diagonal, and with them the squares the field's directions are held in: two
                // faces that are mirror images had tables that were not.
                bool one_plane = true;
                for (const int fi : p.fragments) {
                    one_plane =
                        one_plane &&
                        pieces[static_cast<std::size_t>(S.fragments[static_cast<std::size_t>(fi)].piece)].plane ==
                            first_piece.plane;
                }
                if (one_plane && plane_pieces[first_piece.plane] > 1) {
                    const Vec3 axes[3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                    int a = 0;
                    for (int k = 1; k < 3; ++k) {
                        if (std::abs(dot(axes[k], p.normal)) < std::abs(dot(axes[a], p.normal))) {
                            a = k;
                        }
                    }
                    t1 = axes[a] - dot(axes[a], p.normal) * p.normal;
                }
                t1 = normalize(t1);
                p.frame = {t1, cross(p.normal, t1), p.normal};
            }

            lap(2);
            // The centroid and the reach of every patch: its own size in each of its two axes (the
            // farther side of its fragments about the centroid along its frame's t1 and t2),
            // not a disc about its farthest vertex (a thin strip is no wider than it is).
            for (Patch& p : S.patches) {
                Vec3 c{};
                for (const int fi : p.fragments) {
                    const Fragment& f = S.fragments[static_cast<std::size_t>(fi)];
                    c = c + f.area * f.centroid;
                }
                p.centroid = (1.0 / p.area) * c;
                Vec2 half{0.0, 0.0};
                for (const int fi : p.fragments) {
                    for (const Vec3& v : S.fragments[static_cast<std::size_t>(fi)].poly) {
                        half = {std::max(half.x, std::abs(dot(v - p.centroid, p.frame.t1))),
                                std::max(half.y, std::abs(dot(v - p.centroid, p.frame.t2)))};
                    }
                }
                if (!(half.x > 0.0)) {
                    half.x = half.y;
                }
                if (!(half.y > 0.0)) {
                    half.y = half.x;
                }
                if (!(half.x > 0.0)) {
                    half = {Real(0.5 * std::sqrt(p.area)), Real(0.5 * std::sqrt(p.area))};
                }
                p.half = half;
                p.radius = 2.0 * std::max(half.x, half.y);
                {
                    std::vector<Vec3> all;
                    for (const int fi : p.fragments) {
                        for (const Vec3& v : S.fragments[static_cast<std::size_t>(fi)].poly) {
                            all.push_back(v);
                        }
                    }
                    p.hull = convex_hull(all, p.centroid, p.frame);
                }
            }
            lap(3);
            build_support_of(S.patches, S.adjacent, nullptr, nullptr);
            lap(4);
            // The support of the light rows: by the same edges, but only within one part of the faces'
            // entry pieces.
            {
                const std::vector<int> part = parts_of(S.patches);
                const auto same_part = [&](std::size_t a, std::size_t b) {
                    return part[a] < 0 || part[b] < 0 || part[a] == part[b];
                };
                for (std::size_t q = 0; q < S.patches.size(); ++q) {
                    Patch& p = S.patches[q];
                    p.row_neighbours.assign(1, static_cast<int>(q));
                    std::vector<int> reach;
                    for (const int a : S.adjacent[q]) {
                        if (!same_part(q, static_cast<std::size_t>(a))) {
                            continue;
                        }
                        reach.push_back(a);
                        for (const int b : S.adjacent[static_cast<std::size_t>(a)]) {
                            if (same_part(q, static_cast<std::size_t>(b)) &&
                                same_part(static_cast<std::size_t>(a), static_cast<std::size_t>(b))) {
                                reach.push_back(b);
                            }
                        }
                    }
                    std::sort(reach.begin(), reach.end());
                    reach.erase(std::unique(reach.begin(), reach.end()), reach.end());
                    for (const int r : reach) {
                        if (r != static_cast<int>(q) && supports_meet(S.patches[static_cast<std::size_t>(r)], p)) {
                            p.row_neighbours.push_back(r);
                        }
                    }
                }
            }

            // The medium's boxes: the cells of the lattice that hold FREE SPACE, found by a
            // regular sample of the region (4 points a lattice cell along each axis) whose
            // points inside a closed solid (opaque or transmitting: it displaces the medium) are left out, each box
            // with its volume (the sample's count of its points times the volume one stands for), centroid and the
            // disc that holds its samples. A point is inside a closed solid when the first surface of a closed mesh
            // a ray from it meets, in any of six fixed directions, is met from behind (the inside of a closed mesh)
            // and in none it is met from the front.
            S.first_box = static_cast<int>(S.patches.size());
            if (with_boxes) {
                Vec3 lo = geometry.faces[0].point(geometry.faces[0].polygon[0]), hi = lo;
                for (const FaceGeometry& f : geometry.faces) {
                    for (const Vec2& st : f.polygon) {
                        const Vec3 v = f.point(st);
                        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
                    }
                }
                int grid = 1;
                for (const FaceGeometry& f : geometry.faces) {
                    grid = std::max({grid, f.grid.nu, f.grid.nv});
                }
                const int N = std::min(64, std::max(8, 4 * grid));
                const Vec3 h{(hi.x - lo.x) / N, (hi.y - lo.y) / N, (hi.z - lo.z) / N};
                std::vector<std::array<Vec3, 3>> triangles;
                std::vector<int> plane, matter;
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    triangles.push_back(pieces[j].p);
                    plane.push_back(pieces[j].plane);
                    // A closed solid (a mesh) displaces the region's medium, an opaque one and one
                    // that transmits alike: the medium of the region is not inside it.
                    if (pieces[j].face < 0 && pieces[j].mesh >= 0) {
                        matter.push_back(static_cast<int>(j));
                    }
                }
                const TriangleTree tree(triangles, plane, matter);
                const Vec3 ahead[3] = {{1.0, 0.41421356237309503, 0.2360679774997897},
                                       {0.2360679774997897, 1.0, 0.41421356237309503},
                                       {0.41421356237309503, 0.2360679774997897, 1.0}};
                const auto in_matter = [&](Vec3 x) {
                    if (matter.empty()) {
                        return false;
                    }
                    bool behind = false;
                    for (const Vec3& a : ahead) {
                        for (const Real sign : {Real(1.0), Real(-1.0)}) {
                            const Vec3 d = sign * a;
                            Real t = std::numeric_limits<Real>::infinity();
                            ++probes;
                            const int j = tree.nearest(x, d, -1, &t);
                            if (j >= 0) {
                                if (dot(d, pieces[static_cast<std::size_t>(j)].frame.m) < 0.0) {
                                    return false;
                                }
                                behind = true;
                            }
                        }
                    }
                    return behind;
                };
                struct Acc {
                    long count = 0;
                    Vec3 sum{};
                    std::vector<Vec3> points;
                };
                std::map<std::string, Acc> cells;
                const auto key_at = [&](Vec3 x) {
                    std::string key;
                    key.reserve(S.planes.size());
                    for (const Plane3& pl : S.planes) {
                        key.push_back(pl.value(x) >= 0.0 ? 1 : 0);
                    }
                    return key;
                };
                for (int a = 0; a < N; ++a) {
                    for (int b = 0; b < N; ++b) {
                        for (int c = 0; c < N; ++c) {
                            const Vec3 x{Real(lo.x + (a + 0.5) * h.x), Real(lo.y + (b + 0.5) * h.y),
                                         Real(lo.z + (c + 0.5) * h.z)};
                            bool inside = true;
                            for (const FaceGeometry& f : geometry.faces) {
                                inside = inside && dot(f.normal(), x - f.origin) <= 0.0;
                            }
                            if (!inside || in_matter(x)) {
                                continue;
                            }
                            Acc& acc = cells[key_at(x)];
                            acc.count += 1;
                            acc.sum = acc.sum + x;
                            acc.points.push_back(x);
                        }
                    }
                }
                const Real cell_volume = h.x * h.y * h.z;
                const Real half_diagonal = 0.5 * length(h);
                for (const auto& [key, acc] : cells) {
                    Patch box;
                    box.box = true;
                    box.side = 0;
                    box.volume = static_cast<Real>(acc.count) * cell_volume;
                    box.centroid = (1.0 / static_cast<Real>(acc.count)) * acc.sum;
                    box.samples = acc.points;
                    {
                        Vec3 box_lo = acc.points.front(), box_hi = box_lo;
                        for (const Vec3& x : acc.points) {
                            box_lo = {std::min(box_lo.x, x.x), std::min(box_lo.y, x.y), std::min(box_lo.z, x.z)};
                            box_hi = {std::max(box_hi.x, x.x), std::max(box_hi.y, x.y), std::max(box_hi.z, x.z)};
                        }
                        box.extent = Vec3{Real(box_hi.x - box_lo.x + h.x), Real(box_hi.y - box_lo.y + h.y),
                                          Real(box_hi.z - box_lo.z + h.z)};
                    }
                    Real far = 0.0;
                    for (const Vec3& x : acc.points) {
                        far = std::max(far, length(x - box.centroid));
                    }
                    box.radius = 1.5 * (far + half_diagonal);
                    box.surface = -2;
                    S.box_by_signs[key] = static_cast<int>(S.patches.size());
                    S.box_signs.push_back(key);
                    S.patches.push_back(std::move(box));
                }
                const std::size_t first_box = static_cast<std::size_t>(S.first_box);
                for (std::size_t q = first_box; q < S.patches.size(); ++q) {
                    Patch& p = S.patches[q];
                    p.neighbours.push_back(static_cast<int>(q));
                    for (std::size_t r = first_box; r < S.patches.size(); ++r) {
                        if (r != q && length(S.patches[r].centroid - p.centroid) < S.patches[r].radius + p.radius) {
                            p.neighbours.push_back(static_cast<int>(r));
                        }
                    }
                }
            }
            S.planes.shrink_to_fit();
            lap(5);
            return shape;
        }

        std::shared_ptr<PatchPrefill> prefill_shapes(const Scene& scene, const std::vector<PrefillCell>& cells,
                                                     PatchMaker& maker) {
            auto result = std::make_shared<PatchPrefill>();
            PrefillReport& report = result->report;
            report.cells = static_cast<long>(cells.size());
            // The cells of one geometry make one shape (the cache's own equality: the key's words and its numbers).
            // The keys are made by all threads over all the cells' pieces; the cells are then sorted into shapes by the
            // keys' hash, two keys of one hash compared whole.
            const auto t_keys = std::chrono::steady_clock::now();
            std::vector<ShapeKey> keys = shape_keys(scene, cells);
            report.seconds_keys = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_keys).count();
            const auto t_dedupe = std::chrono::steady_clock::now();
            std::vector<std::size_t> first_of;  // by unique shape: the cell that stands for it
            {
                std::unordered_map<std::uint64_t, std::vector<std::size_t>> by_hash;
                for (std::size_t c = 0; c < cells.size(); ++c) {
                    auto& bucket = by_hash[keys[c].hash];
                    bool same = false;
                    for (const std::size_t u : bucket) {
                        if (same_shape_key(keys[first_of[u]], keys[c])) {
                            same = true;
                            break;
                        }
                    }
                    if (!same) {
                        bucket.push_back(first_of.size());
                        first_of.push_back(c);
                    }
                }
            }
            const std::size_t count = first_of.size();
            report.shapes = static_cast<long>(count);
            report.seconds_dedupe = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_dedupe).count();
            const auto t_requests = std::chrono::steady_clock::now();
            std::vector<std::vector<Plane3>> planes(count);
            std::vector<ShapeRequest> requests(count);
#pragma omp parallel for schedule(dynamic, 1)
            for (long u = 0; u < static_cast<long>(count); ++u) {
                const PrefillCell& cell = cells[first_of[static_cast<std::size_t>(u)]];
                planes[static_cast<std::size_t>(u)] = shape_planes(*cell.geometry);
                requests[static_cast<std::size_t>(u)] = {cell.pieces, cell.geometry, cell.entries,
                                                         &planes[static_cast<std::size_t>(u)]};
            }
            report.seconds_requests =
                std::chrono::duration<float>(std::chrono::steady_clock::now() - t_requests).count();
            const auto t_maker = std::chrono::steady_clock::now();
            std::vector<std::unique_ptr<ShapeA>> made = maker.make(requests);
            report.seconds_maker = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_maker).count();
            if (made.size() != count) {
                throw std::logic_error("prefill_shapes: the maker answered for another number of cells");
            }
            result->held.assign(count, nullptr);
            std::vector<FinishLaps> laps(count);
            std::vector<char> declined(count, 0);
            std::exception_ptr failure;
            const auto t_finish = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < static_cast<long>(count); ++i) {
                const std::size_t u = static_cast<std::size_t>(i);
                try {
                    if (!made[u]) {
                        declined[u] = 1;
                        continue;
                    }
                    const PrefillCell& cell = cells[first_of[u]];
                    long probes = 0;
                    result->held[u] = shape_finish(*cell.pieces, *cell.geometry, *cell.entries, cell.with_boxes, probes,
                                                   std::move(*made[u]), &laps[u]);
                } catch (...) {
#pragma omp critical(bolt_prefill_failure)
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
            report.seconds_finish = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_finish).count();
            if (failure) {
                std::rethrow_exception(failure);
            }
            const auto t_put = std::chrono::steady_clock::now();
            for (std::size_t u = 0; u < count; ++u) {
                if (declined[u]) {
                    ++report.declined;
                    continue;
                }
                ++report.made_by_maker;
                for (int k = 0; k < 8; ++k) {
                    report.laps.seconds[k] += laps[u].seconds[k];
                }
                shape_cache().put(std::move(keys[first_of[u]]), result->held[u]);
            }
            report.seconds_put = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_put).count();
            return result;
        }


        PatchSet::PatchSet(const Scene& scene, const std::vector<Piece>& pieces, Vec3 world_origin,
                           const CellGeometry& geometry, const CellEntries& entries, const Medium* medium,
                           bool by_weights)
            : pieces_(&pieces) {
            geometry_ = &geometry;
            K_ = geometry.K;
            const int K = K_;
            const bool with_boxes = medium != nullptr && medium->extinction > 0.0;
            // The geometry is shared by the cells that have the same (the geometry's part of the
            // patches is made once); what a material decides is this cell's own.
            shape_ = shape_cache().get(shape_key(scene, pieces, geometry, entries, with_boxes), [&] {
                return build_shape(scene, pieces, geometry, entries, with_boxes, shape_probes_);
            });
            patches_ = shape_->patches;
            if (medium != nullptr) {
                sigma_ = medium->extinction;
                medium_albedo_ = medium->albedo;
                medium_g_ = medium->g;
            }

            // The patches' attributes: material, albedo (the area mean of the base colour at the
            // fragments' centroids), emission, whether the response is uniform in direction.
            for (int q = 0; q < shape_->first_box; ++q) {
                Patch& p = patches_[static_cast<std::size_t>(q)];
                Colour rho{};
                p.uniform = true;
                for (const int fi : p.fragments) {
                    const Fragment& f = shape_->fragments[static_cast<std::size_t>(fi)];
                    const Piece& pc = pieces[static_cast<std::size_t>(f.piece)];
                    const Vec3 w = barycentric(scene.triangles[static_cast<std::size_t>(pc.triangle)].p,
                                               f.centroid + world_origin);
                    rho = rho + f.area * base_colour(scene, pc.triangle, w);
                    const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                    p.uniform =
                        p.uniform && uniform_surface(scene, m, scene.triangles[static_cast<std::size_t>(pc.triangle)]);
                }
                p.material = pieces[static_cast<std::size_t>(
                                        shape_->fragments[static_cast<std::size_t>(p.fragments.front())].piece)]
                                 .material;
                p.rho = (1.0 / p.area) * rho;
                const Material& mat = scene.materials[static_cast<std::size_t>(p.material)];
                p.emitted = p.side > 0 ? mat.emitted : Colour{};
                p.diffuse_average = !p.uniform && !mat.mirror && !mat.gltf && !(mat.transmission > 0) &&
                                    !mat.opacity.partial() && !mat.coat.present() && !mat.normal.present() &&
                                    mat.base_texture < 0 && p.emitted.x == 0 && p.emitted.y == 0 && p.emitted.z == 0;
            }
            // A box: its collisions' measure and its response are the medium's.
            for (std::size_t q = static_cast<std::size_t>(shape_->first_box); q < patches_.size(); ++q) {
                Patch& box = patches_[q];
                box.uniform = medium->g == 0.0;
                box.area = 4.0 * PI * sigma_ * box.volume;
                box.rho = medium->albedo;
            }
            // The MEASURES (Patch::measure) are the AREAS, the tables' basis (the patches' indicator
            // functions: the unknown of a patch is its mean). Only a set made `by_weights` (the
            // comparison value of `FormulaCounts::deposit`, a SECOND basis, the weights' functions
            // against the tables' indicators) has the measures below: the unknown of a uniform patch
            // is the phi-weighted mean of the light, and the weight the deposit gives it from a point x of patch q is
            // phi_p(x) = the row reconstruction's weight over the uniform patches of q's support,
            // normalised; so its measure is m_p = the integral over the surface of phi_p, by a
            // lattice of a x a points of the area-preserving map on every triangle of a fan of
            // every fragment (a = K, the cell's own count), the weights the points' share of the
            // area. The sum of the measures is the area (phi sums to one at every point). The
            // (The arrival is recorded as incident light where it is laid: no albedo is divided.)
            for (Patch& p : patches_) {
                p.measure = p.area;
            }
            if (by_weights) {
                std::vector<Real> mass(patches_.size(), 0.0);
                std::vector<std::pair<int, Real>> support;
                const int a = std::max(1, K);
                for (int q = 0; q < shape_->first_box; ++q) {
                    const Patch& P = patches_[static_cast<std::size_t>(q)];
                    if (!P.uniform) {
                        continue;
                    }
                    for (const int fi : P.fragments) {
                        const Fragment& f = shape_->fragments[static_cast<std::size_t>(fi)];
                        for (std::size_t i = 1; i + 1 < f.poly.size(); ++i) {
                            const Real at = 0.5 * length(cross(f.poly[i] - f.poly[0], f.poly[i + 1] - f.poly[0]));
                            const Real each = at / static_cast<Real>(a * a);
                            for (int v = 0; v < a; ++v) {
                                for (int u = 0; u < a; ++u) {
                                    const Vec3 x =
                                        triangle_map(f.poly[0], f.poly[i], f.poly[i + 1], (u + 0.5) / a, (v + 0.5) / a);
                                    row_reconstruction(q, x, &support);
                                    Real held = 0.0;
                                    for (const auto& [r, w] : support) {
                                        held += patches_[static_cast<std::size_t>(r)].uniform ? w : Real(0.0);
                                    }
                                    if (!(held > 0.0)) {
                                        mass[static_cast<std::size_t>(q)] += each;
                                        continue;
                                    }
                                    for (const auto& [r, w] : support) {
                                        if (patches_[static_cast<std::size_t>(r)].uniform) {
                                            const Real share = each * w / held;
                                            mass[static_cast<std::size_t>(r)] += share;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (int q = 0; q < shape_->first_box; ++q) {
                    Patch& P = patches_[static_cast<std::size_t>(q)];
                    if (P.uniform && mass[static_cast<std::size_t>(q)] > 0.0) {
                        P.measure = mass[static_cast<std::size_t>(q)];
                    }
                }
            }
            for (const Patch& p : patches_) {
                leaving_first_.push_back(leaving_count_);
                arriving_first_.push_back(arriving_count_);
                const int states = p.uniform ? 1 : (p.box ? 2 * K * K : K * K);
                leaving_count_ += states;
                arriving_count_ += states;
            }
        }

        int PatchSet::state_of(int p, Vec3 away, const std::vector<int>& first) const {
            const Patch& patch = patches_[static_cast<std::size_t>(p)];
            if (patch.uniform) {
                return first[static_cast<std::size_t>(p)];
            }
            if (patch.box) {
                // The sphere: the two hemispheres about +z and -z of the cell's frame.
                static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                return first[static_cast<std::size_t>(p)] +
                       (away.z >= 0.0 ? face_square_of(up, away, K_) : K_ * K_ + face_square_of(down, away, K_));
            }
            if (!(dot(away, patch.frame.m) > 0.0)) {
                // The squares are the hemisphere of the patch's MEAN frame; a fragment of a curved patch
                // is tilted from it, and a direction above the fragment's own plane may lie below the
                // mean plane. The surface does send light there: it is given to the square at the edge
                // of the hemisphere nearest to it (the direction's part across the mean normal is
                // dropped, its tangential direction kept). A direction straight along the normal's
                // reverse has no tangential part and no square.
                const Vec3 tangential = away - dot(away, patch.frame.m) * patch.frame.m;
                if (!(dot(tangential, tangential) > 0.0)) {
                    return -1;
                }
                return first[static_cast<std::size_t>(p)] + face_square_of(patch.frame, normalize(tangential), K_);
            }
            return first[static_cast<std::size_t>(p)] + face_square_of(patch.frame, away, K_);
        }

        void PatchSet::tent(int p, Vec3 away, bool leaving, std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            const Patch& patch = patches_[static_cast<std::size_t>(p)];
            const int first =
                leaving ? leaving_first_[static_cast<std::size_t>(p)] : arriving_first_[static_cast<std::size_t>(p)];
            if (patch.uniform) {
                out->push_back({first, 1.0});
                return;
            }
            if (patch.box) {
                const int s = state_of(p, away, leaving ? leaving_first_ : arriving_first_);
                if (s >= 0) {
                    out->push_back({s, 1.0});
                }
                return;
            }
            if (!(dot(away, patch.frame.m) > 0.0)) {
                return;
            }
            const Vec2 sq = disc_to_square({dot(away, patch.frame.t1), dot(away, patch.frame.t2)});
            const auto axis = [&](Real s, int* index, Real* weight) {
                const Real x = s * K_ - 0.5;
                const int i0 = static_cast<int>(std::floor(x));
                const Real f = x - i0;
                index[0] = std::clamp(i0, 0, K_ - 1);
                index[1] = std::clamp(i0 + 1, 0, K_ - 1);
                if (i0 < 0) {
                    weight[0] = 0.0;
                    weight[1] = 1.0;
                } else if (i0 + 1 > K_ - 1) {
                    weight[0] = 1.0;
                    weight[1] = 0.0;
                } else {
                    weight[0] = 1.0 - f;
                    weight[1] = f;
                }
            };
            int iu[2], iv[2];
            Real wu[2], wv[2];
            axis(sq.x, iu, wu);
            axis(sq.y, iv, wv);
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    const Real w = wu[a] * wv[b];
                    if (w > 0.0) {
                        out->push_back({first + iu[a] + K_ * iv[b], w});
                    }
                }
            }
        }

        // The cosine lattice on a flat surface often asks the same 16 questions at every hit.
        // Cache offsets, since even adjacent patches with identical frames have different states.
        void PatchSet::law_tent(int p, Vec3 away, bool leaving, int slot,
                                std::vector<std::pair<int, Real>>* out) const {
            const Patch& q = patch(p);
            if (slot < 0 || slot >= 16 || q.uniform || q.box) {
                return tent(p, away, leaving, out);
            }
            struct Cached {
                int K = 0, count = 0;
                Frame frame{};
                Vec3 direction{};
                std::array<std::pair<int, Real>, 4> offsets;
            };
            static thread_local std::array<Cached, 16> cache;
            Cached& c = cache[static_cast<std::size_t>(slot)];
            const int first = leaving ? leaving_first(p) : arriving_first(p);
            if (c.K == K_ && std::memcmp(&c.frame, &q.frame, sizeof(Frame)) == 0 &&
                std::memcmp(&c.direction, &away, sizeof(Vec3)) == 0) {
                out->clear();
                for (int i = 0; i < c.count; ++i) {
                    const auto [offset, weight] = c.offsets[i];
                    out->push_back({first + offset, weight});
                }
                return;
            }
            tent(p, away, leaving, out);
            c.K = K_;
            c.frame = q.frame;
            c.direction = away;
            c.count = 0;
            for (const auto& [index, weight] : *out) {
                c.offsets[c.count++] = {index - first, weight};
            }
        }

        namespace {
            int owner_of(const std::vector<int>& first, int index) {
                return static_cast<int>(std::upper_bound(first.begin(), first.end(), index) - first.begin()) - 1;
            }
        }  // namespace

        int PatchSet::patch_of_leaving(int l) const {
            return owner_of(leaving_first_, l);
        }
        int PatchSet::patch_of_arriving(int a) const {
            return owner_of(arriving_first_, a);
        }
        int PatchSet::arriving_of(int l) const {
            const int p = patch_of_leaving(l);
            return arriving_first_[static_cast<std::size_t>(p)] + (l - leaving_first_[static_cast<std::size_t>(p)]);
        }
        int PatchSet::leaving_of(int a) const {
            const int p = patch_of_arriving(a);
            return leaving_first_[static_cast<std::size_t>(p)] + (a - arriving_first_[static_cast<std::size_t>(p)]);
        }

        int PatchSet::box_at(Vec3 point) const {
            const PatchShape& S = *shape_;
            if (S.box_signs.empty()) {
                return -1;
            }
            std::string key;
            key.reserve(S.planes.size());
            for (const Plane3& pl : S.planes) {
                key.push_back(pl.value(point) >= 0.0 ? 1 : 0);
            }
            const auto it = S.box_by_signs.find(key);
            if (it != S.box_by_signs.end()) {
                return it->second;
            }
            // The point's lattice cell holds no point of the regular sample (it is thinner than the
            // sample's spacing): it belongs to the box whose cell differs from it by the fewest
            // planes, the nearest by centroid among those, so that no part of the medium's free
            // space is without a box and no collision of it goes to the sink.
            int best = -1;
            std::size_t best_planes = std::numeric_limits<std::size_t>::max();
            Real best_distance = std::numeric_limits<Real>::infinity();
            for (std::size_t b = 0; b < S.box_signs.size(); ++b) {
                std::size_t differ = 0;
                for (std::size_t k = 0; k < key.size(); ++k) {
                    differ += S.box_signs[b][k] != key[k] ? 1 : 0;
                }
                const int index = S.first_box + static_cast<int>(b);
                const Real distance = length(patches_[static_cast<std::size_t>(index)].centroid - point);
                if (differ < best_planes || (differ == best_planes && distance < best_distance)) {
                    best = index;
                    best_planes = differ;
                    best_distance = distance;
                }
            }
            return best;
        }

        void PatchSet::segment_boxes(Vec3 o, Vec3 d, Real length, std::vector<BoxPiece>* out) const {
            out->clear();
            std::vector<Real> cuts = {0.0, length};
            for (const Plane3& pl : shape_->planes) {
                const Real denom = dot(pl.n, d);
                if (denom != 0.0) {
                    const Real t = (pl.d - dot(pl.n, o)) / denom;
                    if (t > 0.0 && t < length) {
                        cuts.push_back(t);
                    }
                }
            }
            std::sort(cuts.begin(), cuts.end());
            for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
                if (!(cuts[k + 1] > cuts[k])) {
                    continue;
                }
                out->push_back({box_at(o + (0.5 * (cuts[k] + cuts[k + 1])) * d), cuts[k], cuts[k + 1]});
            }
        }

        int PatchSet::in_face_patch(int entry_piece, Vec2 st) const {
            const auto it = shape_->by_piece.find(entry_piece);
            if (it == shape_->by_piece.end()) {
                return -1;
            }
            for (const int f : it->second) {
                if (holds_half_open(shape_->fragments[static_cast<std::size_t>(f)].st, st)) {
                    return shape_->fragments[static_cast<std::size_t>(f)].patch[0];
                }
            }
            return -1;
        }

        bool PatchSet::uniform_surface(const Scene&, const Material& m, const Triangle& triangle) {
            return !m.mirror && !m.gltf && !(m.transmission > 0.0) && !m.opacity.partial() && !m.coat.present() &&
                   !m.normal.present() && !triangle.smooth();
        }

        void PatchSet::in_face_polygons(int entry_piece, std::vector<Polygon>* out) const {
            out->clear();
            const auto it = shape_->by_piece.find(entry_piece);
            if (it == shape_->by_piece.end()) {
                return;
            }
            for (const int f : it->second) {
                out->push_back(shape_->fragments[static_cast<std::size_t>(f)].st);
            }
        }

        int PatchSet::in_face_piece(int entry_piece, Vec2 st) const {
            const auto it = shape_->by_piece.find(entry_piece);
            if (it == shape_->by_piece.end()) {
                return -1;
            }
            for (const int f : it->second) {
                if (holds_half_open(shape_->fragments[static_cast<std::size_t>(f)].st, st)) {
                    return shape_->fragments[static_cast<std::size_t>(f)].piece;
                }
            }
            return -1;
        }

        void PatchSet::neighbour_table(std::vector<Colour>* out) const {
            out->assign(static_cast<std::size_t>(2 * AXES * leaving_count_), Colour{});
            for (std::size_t k = 0; k < out->size(); k += 2) {
                (*out)[k] = {-1.0, -1.0, 0.0};
            }
            const auto put = [&](int l, int axis, int side, int unknown, Real spacing) {
                const std::size_t at = static_cast<std::size_t>(2 * (AXES * l + axis));
                Colour& u = (*out)[at];
                Colour& h = (*out)[at + 1];
                (side < 0 ? u.x : u.y) = static_cast<Real>(unknown);
                (side < 0 ? h.x : h.y) = spacing;
            };
            const Real inv = 1.0 / static_cast<Real>(K_);
            // Each patch writes only its own leaving states' places: the patches in parallel.
            const int patch_count = count();
#pragma omp parallel for schedule(dynamic, 64)
            for (int p = 0; p < patch_count; ++p) {
                const Patch& P = patches_[static_cast<std::size_t>(p)];
                // The spatial axes: a box's are the cell frame's, a patch's are its own tangents.
                // Two or three axes only. Keep scratch storage local and allocation-free
                // so a bad_alloc cannot escape this OpenMP iteration.
                const std::size_t axes = P.box ? 3 : 2;
                std::array<Vec3, 3> axis{};
                if (P.box) {
                    axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
                } else {
                    axis = {P.frame.t1, P.frame.t2, Vec3{}};
                }
                // By axis and side: the nearest neighbour whose centroid lies on that side along
                // the axis, the axis being the one its offset is largest along; its spacing.
                std::array<std::array<int, 2>, 3> best;
                best.fill({-1, -1});
                std::array<std::array<Real, 2>, 3> spacing{}, nearest{};
                for (const int r : P.neighbours) {
                    if (r == p) {
                        continue;
                    }
                    const Vec3 d = patches_[static_cast<std::size_t>(r)].centroid - P.centroid;
                    std::size_t a = 0;
                    for (std::size_t b = 1; b < axes; ++b) {
                        if (std::abs(dot(d, axis[b])) > std::abs(dot(d, axis[a]))) {
                            a = b;
                        }
                    }
                    const Real along = dot(d, axis[a]);
                    if (along == 0.0) {
                        continue;
                    }
                    const int side = along < 0.0 ? 0 : 1;
                    const Real dist = length(d);
                    if (best[a][static_cast<std::size_t>(side)] < 0 ||
                        dist < nearest[a][static_cast<std::size_t>(side)]) {
                        best[a][static_cast<std::size_t>(side)] = r;
                        nearest[a][static_cast<std::size_t>(side)] = dist;
                        spacing[a][static_cast<std::size_t>(side)] = std::abs(along);
                    }
                }
                const int states = P.uniform ? 1 : (P.box ? 2 * K_ * K_ : K_ * K_);
                for (int s = 0; s < states; ++s) {
                    const int l = leaving_first_[static_cast<std::size_t>(p)] + s;
                    for (std::size_t a = 0; a < axes; ++a) {
                        for (int side = 0; side < 2; ++side) {
                            const int r = best[a][static_cast<std::size_t>(side)];
                            if (r < 0) {
                                continue;
                            }
                            const int q = neighbour_state(p, s, r);
                            if (q >= 0) {
                                put(l, static_cast<int>(a), side == 0 ? -1 : 1, q,
                                    spacing[a][static_cast<std::size_t>(side)]);
                            }
                        }
                    }
                    if (!P.uniform) {
                        const int local = s % (K_ * K_), iu = local % K_, iv = local / K_;
                        const int base = s - local;
                        const int first = leaving_first_[static_cast<std::size_t>(p)] + base;
                        if (iu > 0) {
                            put(l, 3, -1, first + local - 1, inv);
                        }
                        if (iu + 1 < K_) {
                            put(l, 3, 1, first + local + 1, inv);
                        }
                        if (iv > 0) {
                            put(l, 4, -1, first + local - K_, inv);
                        }
                        if (iv + 1 < K_) {
                            put(l, 4, 1, first + local + K_, inv);
                        }
                    }
                }
            }
        }

        void PatchSet::fix_support(const std::vector<char>& dark_leaving) {
            std::vector<char> dark(patches_.size(), 0);
            for (std::size_t q = 0; q < patches_.size(); ++q) {
                const Patch& p = patches_[q];
                if (p.box) {
                    continue;
                }
                const int states = p.uniform ? 1 : K_ * K_;
                bool all = true;
                for (int s = 0; s < states && all; ++s) {
                    all = dark_leaving[static_cast<std::size_t>(leaving_first_[q] + s)] != 0;
                }
                dark[q] = all ? 1 : 0;
            }
            // The covered parts of the faces: the fragments of the dark patches that lie in a face.
            CoveredParts covered(geometry_->faces.size());
            for (std::size_t q = 0; q < patches_.size(); ++q) {
                if (!dark[q] || patches_[q].face < 0) {
                    continue;
                }
                for (const int fi : patches_[q].fragments) {
                    CoveredPart part;
                    part.poly = shape_->fragments[static_cast<std::size_t>(fi)].poly;
                    part.lo = part.hi = part.poly[0];
                    for (const Vec3& v : part.poly) {
                        part.lo = {std::min(part.lo.x, v.x), std::min(part.lo.y, v.y), std::min(part.lo.z, v.z)};
                        part.hi = {std::max(part.hi.x, v.x), std::max(part.hi.y, v.y), std::max(part.hi.z, v.z)};
                    }
                    part.tol = numerics().component_edge * poly_extent(part.poly);
                    covered[static_cast<std::size_t>(patches_[q].face)].parts.push_back(std::move(part));
                }
            }
            const auto enabled = [](const char* key) {
                const char* value = std::getenv(key);
                return value && std::strcmp(value, "1") == 0;
            };
            const bool indexed = solve_fast("BOLT_SOLVE_SUPPORT_INDEX");
            if (indexed) {
                for (auto& face : covered) {
                    if (face.parts.size() < 12)
                        continue;
                    face.flat.reserve(face.parts.size());
                    for (const auto& c : face.parts)
                        face.flat.push_back(project_covered(c.poly));
                    face.order.resize(face.parts.size());
                    std::iota(face.order.begin(), face.order.end(), 0);
                    face.build(0, static_cast<int>(face.order.size()));
                }
            }
            build_support_of(patches_, shape_->adjacent, &dark, &covered);
            if (indexed && (enabled("BOLT_GPU_SOLVE_CHECK") || enabled("BOLT_SOLVE_SUPPORT_CHECK"))) {
                std::vector<std::vector<int>> actual;
                for (const auto& p : patches_)
                    actual.push_back(p.neighbours);
                std::size_t nodes = 0;
                for (auto& face : covered) {
                    nodes += face.nodes.size();
                    face.nodes.clear();
                }
                build_support_of(patches_, shape_->adjacent, &dark, &covered);
                for (std::size_t i = 0; i < patches_.size(); ++i)
                    if (actual[i] != patches_[i].neighbours)
                        throw std::runtime_error("indexed support differs from linear search");
                if (nodes)
                    std::fprintf(stderr, "SUPPORT_INDEX nodes=%zu neighbours same bits\n", nodes);
            }
            dark_ = std::move(dark);
        }

        void PatchSet::row_reconstruction(int p, Vec3 point, std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            Real total = 0.0;
            const std::vector<int>& support = patches_[static_cast<std::size_t>(p)].row_neighbours;
            for (const int r : support.empty() ? patches_[static_cast<std::size_t>(p)].neighbours : support) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                const Real x = support_norm2(q, point);
                if (x < 1.0) {
                    const Real w = (1.0 - x) * (1.0 - x);
                    out->push_back({r, w});
                    total += w;
                }
            }
            if (!(total > 0.0)) {
                out->assign(1, {p, 1.0});
                return;
            }
            for (auto& [r, w] : *out) {
                w /= total;
            }
        }

        void PatchSet::reconstruction(int p, Vec3 point, std::vector<std::pair<int, Real>>* out) const {
            out->clear();
            const Patch& mine = patches_[static_cast<std::size_t>(p)];
            if (!mine.box) {
                // A surface patch is read by itself alone (see the header): the weight of no other patch is
                // nonzero, so no light moves from one patch to another.
                out->push_back({p, 1.0});
                return;
            }
            // A medium box keeps the blend of its neighbours' boxes (a point of the volume, no covered part).
            Real total = 0.0;
            for (const int r : mine.neighbours) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                const Real x = support_norm2(q, point);
                if (x < 1.0) {
                    const Real w = (1.0 - x) * (1.0 - x);
                    out->push_back({r, w});
                    total += w;
                }
            }
            if (!(total > 0.0)) {
                out->assign(1, {p, 1.0});
                return;
            }
            for (auto& [r, w] : *out) {
                w /= total;
            }
        }

        Real PatchSet::state_measure(int l) const {
            const Patch& P = patches_[static_cast<std::size_t>(patch_of_leaving(l))];
            if (P.box) {
                return P.uniform ? P.area : P.area / static_cast<Real>(2 * K_ * K_);
            }
            // The tables' basis is the patch's indicator function: every line lands on the patch it
            // hits, so the measure of a state is pi times its AREA whatever the deposit's setting (the
            // weights' measure `Patch::measure` is the second basis of the comparison; a target of it
            // is not one the lines can meet: the entries whose lines all end on one state fix its row
            // to their sum, so the balance of the tables to it has no solution).
            return PI * (P.uniform ? P.area : P.area / static_cast<Real>(K_ * K_));
        }

        void PatchSet::reconstruction_nodes(int p, Vec3 point, std::vector<Node>* out) const {
            std::vector<std::pair<int, Real>> weights;
            reconstruction(p, point, &weights);
            out->clear();
            for (const auto& [r, w] : weights) {
                const Patch& q = patches_[static_cast<std::size_t>(r)];
                Node n;
                n.patch = r;
                n.phi = w;
                if (!q.box) {
                    const Vec3 d = point - q.centroid;
                    n.dx = dot(d, q.frame.t1);
                    n.dy = dot(d, q.frame.t2);
                }
                out->push_back(n);
            }
        }

        bool stencil_slope(const std::vector<std::array<Real, 2>>& offsets,
                           const std::vector<std::array<Real, 2>>& vertex, Real scale, const Colour& own,
                           const std::vector<Colour>& values, Colour* gx, Colour* gy) {
            const std::vector<std::array<Real, 2>> coefficient = fit_coefficients(offsets);
            // The unconstrained fit g0 of each channel, then the constrained slope (see constrained_slope: the
            // range of the stencil's means, no negative radiance on the patch), each channel its own.
            Real a00 = 0.0, a01 = 0.0, a11 = 0.0;
            for (const auto& o : offsets) {
                a00 += o[0] * o[0];
                a01 += o[0] * o[1];
                a11 += o[1] * o[1];
            }
            const Real trace = a00 + a11, determinant = a00 * a11 - a01 * a01;
            const Real discriminant = std::sqrt(std::max<Real>(0.0, 0.25 * trace * trace - determinant));
            const Real l1 = 0.5 * trace + discriminant, l2 = 0.5 * trace - discriminant;
            if (!(l1 > 0.0)) {
                return false;  // no neighbour: no slope
            }
            const bool full_rank = l2 > SLOPE_EIGENVALUE_FLOOR * l1;
            const Vec2 axis = principal_axis(a00, a01, a11, l1);
            Real gxs[3], gys[3];
            const Real o[3] = {own.x, own.y, own.z};
            for (int c = 0; c < 3; ++c) {
                std::array<Real, 2> g0 = {0.0, 0.0};
                Real lowest = o[c], highest = o[c];
                for (std::size_t k = 0; k < offsets.size(); ++k) {
                    const Colour& w = values[k];
                    const Real value = c == 0 ? w.x : c == 1 ? w.y : w.z;
                    g0[0] += coefficient[k][0] * (value - o[c]);
                    g0[1] += coefficient[k][1] * (value - o[c]);
                    lowest = std::min(lowest, value);
                    highest = std::max(highest, value);
                }
                std::vector<std::array<Real, 3>> planes;
                for (std::size_t k = 0; k < offsets.size(); ++k) {
                    planes.push_back({offsets[k][0], offsets[k][1], highest - o[c]});
                    planes.push_back({-offsets[k][0], -offsets[k][1], o[c] - lowest});
                }
                for (const auto& v : vertex) {
                    planes.push_back({-v[0], -v[1], std::max<Real>(o[c], 0.0)});
                }
                const std::array<Real, 2> g = constrained_slope(g0, a00, a01, a11, full_rank, axis, scale, planes);
                gxs[c] = g[0];
                gys[c] = g[1];
            }
            *gx = Colour{gxs[0], gxs[1], gxs[2]};
            *gy = Colour{gys[0], gys[1], gys[2]};
            return true;
        }

        void PatchSet::arrival_slopes(const std::vector<Colour>& arrival, std::vector<Colour>* slopes) const {
            slopes->assign(2 * arrival.size(), Colour{});
            for (std::size_t p = 0; p < patches_.size(); ++p) {
                const Patch& P = patches_[p];
                if (P.box || !P.uniform) {
                    continue;
                }
                const Colour own = arrival[static_cast<std::size_t>(arriving_first_[p])];
                std::vector<int> ids;
                std::vector<std::array<Real, 2>> offsets;
                std::vector<Colour> values;
                for (const int r : P.neighbours) {
                    const Patch& Q = patches_[static_cast<std::size_t>(r)];
                    if (r == static_cast<int>(p) || Q.box || !Q.uniform) {
                        continue;
                    }
                    const Vec3 d = Q.centroid - P.centroid;
                    ids.push_back(r);
                    offsets.push_back({dot(d, P.frame.t1), dot(d, P.frame.t2)});
                    values.push_back(arrival[static_cast<std::size_t>(arriving_first_[static_cast<std::size_t>(r)])]);
                }
                std::vector<std::array<Real, 2>> vertex;
                // the largest coordinate of the points the offsets are made of (the rounding of the offsets)
                Real scale = std::max({std::abs(P.centroid.x), std::abs(P.centroid.y), std::abs(P.centroid.z)});
                for (const int r : ids) {
                    const Vec3 c = patches_[static_cast<std::size_t>(r)].centroid;
                    scale = std::max({scale, std::abs(c.x), std::abs(c.y), std::abs(c.z)});
                }
                // (the constraint at a vertex is linear in it: the hull's vertices carry all of them)
                for (const Vec3& v : P.hull) {
                    scale = std::max({scale, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
                    vertex.push_back({dot(v - P.centroid, P.frame.t1), dot(v - P.centroid, P.frame.t2)});
                }
                Colour gx, gy;
                if (stencil_slope(offsets, vertex, scale, own, values, &gx, &gy)) {
                    (*slopes)[static_cast<std::size_t>(2 * arriving_first_[p])] = gx;
                    (*slopes)[static_cast<std::size_t>(2 * arriving_first_[p] + 1)] = gy;
                }
            }
        }

        void PatchSet::slope_fit(int p, std::vector<Fit>* out) const {
            out->clear();
            const Patch& P = patches_[static_cast<std::size_t>(p)];
            if (P.box) {
                return;
            }
            std::vector<int> ids;
            std::vector<std::array<Real, 2>> offsets;
            for (const int r : P.neighbours) {
                if (r == p || patches_[static_cast<std::size_t>(r)].box) {
                    continue;
                }
                const Vec3 d = patches_[static_cast<std::size_t>(r)].centroid - P.centroid;
                ids.push_back(r);
                offsets.push_back({dot(d, P.frame.t1), dot(d, P.frame.t2)});
            }
            const std::vector<std::array<Real, 2>> coefficient = fit_coefficients(offsets);
            for (std::size_t k = 0; k < ids.size(); ++k) {
                Fit f;
                f.patch = ids[k];
                f.c[0] = coefficient[k][0];
                f.c[1] = coefficient[k][1];
                f.d[0] = offsets[k][0];
                f.d[1] = offsets[k][1];
                out->push_back(f);
            }
        }

        int PatchSet::neighbour_state(int p, int s, int r) const {
            const Patch& P = patches_[static_cast<std::size_t>(p)];
            if (patches_[static_cast<std::size_t>(r)].uniform) {
                return leaving_first_[static_cast<std::size_t>(r)];
            }
            // The direction the state is of (a uniform side: the normal).
            Vec3 toward = P.box ? Vec3{0.0, 0.0, 1.0} : P.frame.m;
            if (!P.uniform) {
                const Real inv = 1.0 / static_cast<Real>(K_);
                const int local = s % (K_ * K_);
                const Vec2 centre{Real((static_cast<Real>(local % K_) + 0.5) * inv),
                                  Real((static_cast<Real>(local / K_) + 0.5) * inv)};
                const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                toward = square_direction(P.box ? (s < K_ * K_ ? up : down) : P.frame, centre);
            }
            return leaving_state(r, toward);
        }

        int PatchSet::find(int piece, int side, Vec3 point, int entry_piece) const {
            const PatchShape& S = *shape_;
            const Piece& pc = (*pieces_)[static_cast<std::size_t>(piece)];
            int fragment = -1;
            if (pc.face >= 0) {
                const Vec2 st = geometry_->faces[static_cast<std::size_t>(pc.face)].coords(point);
                const auto it = S.by_entry.find(entry_key(piece, entry_piece));
                if (it == S.by_entry.end() || it->second.empty()) {
                    // The entry piece looked up holds no fragment of this piece: a point on the border of two entry
                    // pieces that the lookup settled into the one that holds only a dropped sliver of the piece (or no
                    // entry piece was found). The surface has patches there: the point is held by the fragment of the
                    // piece, over every entry piece, that holds its face coordinates, else the nearest by centroid. A
                    // side that has no patch by construction (the back of a surface lying in a face is a piece of its
                    // own) stays -1 below.
                    for (const int f : S.piece_fragments[static_cast<std::size_t>(piece)]) {
                        if (holds_half_open(S.fragments[static_cast<std::size_t>(f)].st, st)) {
                            fragment = f;
                            break;
                        }
                    }
                    if (fragment < 0) {
                        Real best = std::numeric_limits<Real>::infinity();
                        for (const int f : S.piece_fragments[static_cast<std::size_t>(piece)]) {
                            const Real d = length(S.fragments[static_cast<std::size_t>(f)].centroid - point);
                            if (d < best) {
                                best = d;
                                fragment = f;
                            }
                        }
                    }
                    if (fragment < 0) {
                        return -1;
                    }
                } else {
                    fragment = it->second.front();
                    for (const int f : it->second) {
                        if (holds_half_open(S.fragments[static_cast<std::size_t>(f)].st, st)) {
                            fragment = f;
                            break;
                        }
                    }
                }
            } else {
                std::vector<char> signs;
                for (const int k : S.crossing[static_cast<std::size_t>(piece)]) {
                    signs.push_back(S.planes[static_cast<std::size_t>(k)].value(point) >= 0.0 ? 1 : -1);
                }
                const auto it = S.by_signs.find(key_of(piece, signs));
                if (it != S.by_signs.end()) {
                    fragment = it->second;
                } else {
                    // No fragment has these signs (a sliver of the piece was left with its larger
                    // part): the fragment of the piece whose signs differ in the fewest planes,
                    // the nearest by centroid among those.
                    std::size_t best_planes = std::numeric_limits<std::size_t>::max();
                    Real best_distance = std::numeric_limits<Real>::infinity();
                    for (const int f : S.piece_fragments[static_cast<std::size_t>(piece)]) {
                        std::size_t differ = 0;
                        for (std::size_t k = 0; k < signs.size(); ++k) {
                            differ += S.signs[static_cast<std::size_t>(f)][k] != signs[k] ? 1 : 0;
                        }
                        const Real distance = length(S.fragments[static_cast<std::size_t>(f)].centroid - point);
                        if (differ < best_planes || (differ == best_planes && distance < best_distance)) {
                            fragment = f;
                            best_planes = differ;
                            best_distance = distance;
                        }
                    }
                    if (fragment < 0) {
                        return -1;
                    }
                }
            }
            return S.fragments[static_cast<std::size_t>(fragment)].patch[side > 0 ? 0 : 1];
        }

        void PatchSet::export_find(AnswerTables* t) const {
            const PatchShape& S = *shape_;
            t->fragments.clear();
            const bool direct = answer_detail::AnswerExport::current != nullptr;
            if (direct) {
                t->fragments.reserve(S.fragments.size());
                t->planes.reserve(S.planes.size());
                t->patches.reserve(patches_.size());
                t->piece_fragments.reserve(S.fragments.size());
                t->sign_entries.reserve(S.by_signs.size());
                t->entry_lists.reserve(S.by_entry.size());
                t->entry_fragments.reserve(S.fragments.size() - S.by_signs.size());
                size_t vertices = t->vertices.size(), signs = 0;
                for (const auto& f : S.fragments)
                    vertices += f.st.size();
                for (const auto& row : S.signs)
                    signs += row.size();
                t->vertices.reserve(vertices);
                t->signs.reserve(signs);
            }
            for (std::size_t f = 0; f < S.fragments.size(); ++f) {
                const Fragment& fr = S.fragments[f];
                AnswerTables::Fragment g;
                g.st_first = static_cast<int>(t->vertices.size());
                g.st_count = static_cast<int>(fr.st.size());
                t->vertices.insert(t->vertices.end(), fr.st.begin(), fr.st.end());
                g.centroid = fr.centroid;
                g.patch = fr.patch;
                g.signs_first = static_cast<int>(t->signs.size());
                for (const char c : S.signs[f]) {
                    t->signs.push_back(static_cast<signed char>(c));
                }
                t->fragments.push_back(g);
            }
            t->planes.clear();
            for (const Plane3& pl : S.planes) {
                t->planes.push_back({pl.n, pl.d});
            }
            if (direct) {
                // The clipping pass appends each face piece's polygons in entry order.
                // Interior signs are already in the fragment array. Search in reverse
                // insertion order to match the map's last assignment for equal keys.
                for (size_t j = 0; j < t->pieces.size(); ++j) {
                    auto& pc = t->pieces[j];
                    const auto& ids = S.piece_fragments[j];
                    pc.fragments_first = int(t->piece_fragments.size());
                    pc.fragments_count = int(ids.size());
                    t->piece_fragments.insert(t->piece_fragments.end(), ids.begin(), ids.end());
                    pc.crossing_first = int(t->crossing.size());
                    pc.crossing_count = j < S.crossing.size() ? int(S.crossing[j].size()) : 0;
                    if (pc.crossing_count)
                        t->crossing.insert(t->crossing.end(), S.crossing[j].begin(), S.crossing[j].end());
                    pc.signs_first = int(t->sign_entries.size());
                    pc.entries_first = int(t->entry_lists.size());
                    if (pc.face < 0) {
                        for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
                            const int f = *it;
                            if (int(S.signs[f].size()) != pc.crossing_count)
                                t->covered = false;
                            t->sign_entries.push_back({t->fragments[f].signs_first, f});
                        }
                    } else {
                        for (int f : ids) {
                            const int entry = S.fragments[f].entry_piece;
                            if (int(t->entry_lists.size()) == pc.entries_first ||
                                t->entry_lists.back().entry != entry) {
                                t->entry_lists.push_back({entry, int(t->entry_fragments.size()), 0});
                            }
                            ++t->entry_lists.back().count;
                            t->entry_fragments.push_back(f);
                        }
                    }
                    pc.signs_count = int(t->sign_entries.size()) - pc.signs_first;
                    pc.entries_count = int(t->entry_lists.size()) - pc.entries_first;
                }
            } else {
                // The two maps by piece: (signs -> fragment) and (entry piece -> fragments).
                std::vector<std::vector<std::pair<std::vector<signed char>, int>>> by_signs(t->pieces.size());
                for (const auto& [key, fragment] : S.by_signs) {
                    int piece = 0;
                    std::memcpy(&piece, key.data(), sizeof(int));
                    by_signs.at(static_cast<std::size_t>(piece))
                        .push_back({std::vector<signed char>(key.begin() + sizeof(int), key.end()), fragment});
                }
                std::vector<std::vector<std::pair<int, const std::vector<int>*>>> by_entry(t->pieces.size());
                for (const auto& [key, list] : S.by_entry) {
                    int piece = 0, entry = 0;
                    std::memcpy(&piece, key.data(), sizeof(int));
                    std::memcpy(&entry, key.data() + sizeof(int), sizeof(int));
                    by_entry.at(static_cast<std::size_t>(piece)).push_back({entry, &list});
                }
                for (std::size_t j = 0; j < t->pieces.size(); ++j) {
                    AnswerTables::Piece& pc = t->pieces[j];
                    pc.fragments_first = static_cast<int>(t->piece_fragments.size());
                    pc.fragments_count = static_cast<int>(S.piece_fragments[j].size());
                    t->piece_fragments.insert(t->piece_fragments.end(), S.piece_fragments[j].begin(),
                                              S.piece_fragments[j].end());
                    pc.crossing_first = static_cast<int>(t->crossing.size());
                    pc.crossing_count = j < S.crossing.size() ? static_cast<int>(S.crossing[j].size()) : 0;
                    if (j < S.crossing.size()) {
                        t->crossing.insert(t->crossing.end(), S.crossing[j].begin(), S.crossing[j].end());
                    }
                    std::sort(by_signs[j].begin(), by_signs[j].end());
                    pc.signs_first = static_cast<int>(t->sign_entries.size());
                    pc.signs_count = static_cast<int>(by_signs[j].size());
                    for (const auto& [signs, fragment] : by_signs[j]) {
                        if (static_cast<int>(signs.size()) != pc.crossing_count) {
                            // A key of another length than the piece's planes: not the lookup the batch makes.
                            t->covered = false;
                        }
                        t->sign_entries.push_back({static_cast<int>(t->signs.size()), fragment});
                        t->signs.insert(t->signs.end(), signs.begin(), signs.end());
                    }
                    std::sort(by_entry[j].begin(), by_entry[j].end());
                    pc.entries_first = static_cast<int>(t->entry_lists.size());
                    pc.entries_count = static_cast<int>(by_entry[j].size());
                    for (const auto& [entry, list] : by_entry[j]) {
                        t->entry_lists.push_back(
                            {entry, static_cast<int>(t->entry_fragments.size()), static_cast<int>(list->size())});
                        t->entry_fragments.insert(t->entry_fragments.end(), list->begin(), list->end());
                    }
                }
            }
            t->patches.clear();
            for (std::size_t p = 0; p < patches_.size(); ++p) {
                const Patch& q = patches_[p];
                t->patches.push_back({q.uniform, q.box, q.centroid, q.frame.t1, q.frame.t2, leaving_first_[p],
                                      arriving_first_[p], q.frame.m, q.chart});
            }
        }

    }  // namespace detail

}  // namespace bolt
