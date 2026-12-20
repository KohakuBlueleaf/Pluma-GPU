#include "formula_correction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <atomic>

#include "src/front/cells/formula/operator/operator_math.cuh"
#include "bolt/core/slope_limit.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // A piece's centre (the polygons' vertices averaged by area) and its width along the
            // two axes, in lengths of the face's own axes: the frame the in-entries' position
            // moments are in (formula_tau.cpp, in_moment); a piece with no polygon has width 0.
            struct PieceShape {
                Vec2 centre{};
                Vec2 extent{};
                // The distance from the centre to the farther side along each axis (the limiter's reach).
                Vec2 reach{};
            };

            PieceShape shape_of(const EntryPiece& piece, Vec2 scale) {
                PieceShape out;
                Real total = 0.0;
                const Real big = std::numeric_limits<Real>::max();
                Vec2 lo{big, big}, hi{-big, -big};
                for (const Polygon& poly : piece.polygons) {
                    if (poly.size() < 3) {
                        continue;
                    }
                    const Real a = area(poly);
                    Vec2 c{};
                    for (const Vec2& v : poly) {
                        c = c + (1.0 / static_cast<Real>(poly.size())) * Vec2{Real(v.x * scale.x), Real(v.y * scale.y)};
                        lo = {std::min(lo.x, Real(v.x * scale.x)), std::min(lo.y, Real(v.y * scale.y))};
                        hi = {std::max(hi.x, Real(v.x * scale.x)), std::max(hi.y, Real(v.y * scale.y))};
                    }
                    out.centre = out.centre + a * c;
                    total += a;
                }
                if (total > 0.0) {
                    out.centre = (1.0 / total) * out.centre;
                    out.extent = {Real(hi.x - lo.x), Real(hi.y - lo.y)};
                    out.reach = {Real(std::max(hi.x - out.centre.x, out.centre.x - lo.x)),
                                 Real(std::max(hi.y - out.centre.y, out.centre.y - lo.y))};
                }
                return out;
            }

            Colour density(const std::vector<Colour>& flux, const std::vector<Real>& nu, int i) {
                const Real m = nu[static_cast<std::size_t>(i)];
                const Colour& f = flux[static_cast<std::size_t>(i)];
                return m > 0.0 ? Colour{Real(f.x / m), Real(f.y / m), Real(f.z / m)} : Colour{};
            }

            // The slope of the density along one axis: the central difference over the spacings, the
            // one-sided difference where one neighbour is missing, 0 where both are.
            Colour slope_of(const Stencil& s, const std::vector<Colour>& flux, const std::vector<Real>& nu,
                            const Colour& own) {
                const bool lo = s.lo >= 0 && s.d_lo > 0.0, hi = s.hi >= 0 && s.d_hi > 0.0;
                if (lo && hi) {
                    return (1.0 / (s.d_lo + s.d_hi)) * (density(flux, nu, s.hi) - density(flux, nu, s.lo));
                }
                if (hi) {
                    return (1.0 / s.d_hi) * (density(flux, nu, s.hi) - own);
                }
                if (lo) {
                    return (1.0 / s.d_lo) * (own - density(flux, nu, s.lo));
                }
                return Colour{};
            }

            // The values of the neighbours a stencil takes its slope from, widening the range
            // [lowest, highest] the linear light must stay inside.
            // (`mirror`: the element has no neighbour on the other side along the axis, so the range
            // takes the neighbour's mirror about the element too, the one-sided extrapolated range.)
            void widen(const Colour& own, const Colour& v, bool mirror, Colour* lowest, Colour* highest) {
                Real lo[3] = {lowest->x, lowest->y, lowest->z}, hi[3] = {highest->x, highest->y, highest->z};
                const Real here[3] = {own.x, own.y, own.z}, value[3] = {v.x, v.y, v.z};
                for (int c = 0; c < 3; ++c) {
                    widen_range(here[c], value[c], mirror, &lo[c], &hi[c]);
                }
                *lowest = Colour{lo[0], lo[1], lo[2]};
                *highest = Colour{hi[0], hi[1], hi[2]};
            }

            void widen(const Stencil& s, const std::vector<Colour>& flux, const std::vector<Real>& nu,
                       const Colour& own, Colour* lowest, Colour* highest) {
                const bool lo = s.lo >= 0 && s.d_lo > 0.0, hi = s.hi >= 0 && s.d_hi > 0.0;
                if (lo) {
                    widen(own, density(flux, nu, s.lo), !hi, lowest, highest);
                }
                if (hi) {
                    widen(own, density(flux, nu, s.hi), !lo, lowest, highest);
                }
            }

            // The slopes of one element (`axes` of them) limited (core/slope_limit.hpp,
            // monotone_scale) so that the linear light stays within the range of the values of the
            // element and of the neighbours the slopes are taken from, [lowest, highest]: per
            // channel the sum of |g_a| r_a at most the room to the range's ends, r_a the element's REACH
            // along the axis (the distance from its place to the farther side); ONE scale for
            // the three channels (the smallest), so the limiter never changes a colour. A jump of
            // the light has no slope (it is the lines' work); non-negativity follows.
            void limit(const Colour& own, const Colour& lowest, const Colour& highest, const Real* reach_of, int axes,
                       Colour* g) {
                Real scale = 1.0;
                for (int c = 0; c < 3; ++c) {
                    const auto at = [&](const Colour& v) -> Real { return c == 0 ? v.x : c == 1 ? v.y : v.z; };
                    Real reach = 0.0;
                    for (int a = 0; a < axes; ++a) {
                        reach += std::abs(at(g[a])) * reach_of[a];
                    }
                    scale = std::min(scale, monotone_scale(at(own), at(lowest), at(highest), reach));
                }
                if (scale < 1.0) {
                    for (int a = 0; a < axes; ++a) {
                        g[a] = scale * g[a];
                    }
                }
            }

        }  // namespace

        namespace {
            std::atomic<CorrectionTap> g_tap{nullptr};
            std::atomic<void*> g_tap_user{nullptr};
        }  // namespace

        void set_correction_tap(CorrectionTap tap, void* user) {
            g_tap_user.store(user);
            g_tap.store(tap);
        }

        Correction::Correction(const Tau& tau, const PatchSet& patches, const CellEntries& entries,
                               const CellGeometry& geometry) {
            nin_ = entries.in_count();
            nl_ = patches.leaving_count();
            na_ = patches.arriving_count();
            nout_ = entries.out_count();
            const int K = geometry.K;
            const Real inv = 1.0 / static_cast<Real>(K);

            // The in-entries.
            nu_in_ = entries.in_measure;
            nu_in_hat_.assign(static_cast<std::size_t>(nin_), 0.0);
            in_stencil_.assign(static_cast<std::size_t>(nin_), {});
            in_width_.assign(static_cast<std::size_t>(nin_), {});
            in_reach_.assign(static_cast<std::size_t>(nin_), {});
            std::vector<PieceShape> shapes(entries.pieces.size());
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const FaceGeometry& f = geometry.faces[static_cast<std::size_t>(entries.pieces[p].face)];
                shapes[p] = shape_of(entries.pieces[p], {length(f.eu), length(f.ev)});
            }
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryGroup& g = entries.in_group[p];
                if (g.count != K * K) {
                    continue;
                }
                // The neighbours along each axis: by the direction of the line of centres, the
                // longest shared edge on each side (the pieces of one part: never across a boundary).
                // (the rule is written once, device/operator/operator_math.cuh, and the device's stage calls it too)
                const std::vector<EntryNeighbour>& around = entries.neighbours[p];
                const op_math::Slots sl = op_math::stencil_slots(
                    static_cast<int>(around.size()), [&](int j) { return around[static_cast<std::size_t>(j)].piece; },
                    [&](int j) { return around[static_cast<std::size_t>(j)].length; },
                    [&](int q) { return entries.in_group[static_cast<std::size_t>(q)].count; }, K * K,
                    [&](int q) { return shapes[static_cast<std::size_t>(q)].centre; }, static_cast<int>(p));
                const int lo[2] = {sl.lo[0], sl.lo[1]}, hi[2] = {sl.hi[0], sl.hi[1]};
                const Real d_lo[2] = {sl.d_lo[0], sl.d_lo[1]}, d_hi[2] = {sl.d_hi[0], sl.d_hi[1]};
                for (int k = 0; k < K * K; ++k) {
                    const std::size_t e = static_cast<std::size_t>(g.first + k);
                    std::array<Stencil, 4>& st = in_stencil_[e];
                    for (int axis = 0; axis < 2; ++axis) {
                        if (lo[axis] >= 0) {
                            st[static_cast<std::size_t>(axis)].lo =
                                entries.in_group[static_cast<std::size_t>(lo[axis])].first + k;
                            st[static_cast<std::size_t>(axis)].d_lo = d_lo[axis];
                        }
                        if (hi[axis] >= 0) {
                            st[static_cast<std::size_t>(axis)].hi =
                                entries.in_group[static_cast<std::size_t>(hi[axis])].first + k;
                            st[static_cast<std::size_t>(axis)].d_hi = d_hi[axis];
                        }
                    }
                    // The direction axes: the squares of the same piece, in the square's coordinates.
                    const int iu = k % K, iv = k / K;
                    for (int axis = 0; axis < 2; ++axis) {
                        const int i = axis == 0 ? iu : iv;
                        const int step = axis == 0 ? 1 : K;
                        Stencil& s = st[static_cast<std::size_t>(2 + axis)];
                        if (i > 0) {
                            s.lo = static_cast<int>(e) - step;
                            s.d_lo = inv;
                        }
                        if (i < K - 1) {
                            s.hi = static_cast<int>(e) + step;
                            s.d_hi = inv;
                        }
                    }
                    in_width_[e] = {shapes[p].extent.x, shapes[p].extent.y, inv, inv};
                    in_reach_[e] = {shapes[p].reach.x, shapes[p].reach.y, Real(0.5 * inv), Real(0.5 * inv)};
                }
            }

            // The patch states.
            nu_l_.assign(static_cast<std::size_t>(nl_), 0.0);
            nu_l_hat_.assign(static_cast<std::size_t>(nl_), 0.0);
            l_stencil_.assign(static_cast<std::size_t>(nl_), {});
            l_width_.assign(static_cast<std::size_t>(nl_), {});
            l_reach_.assign(static_cast<std::size_t>(nl_), {});
            l_fitted_.assign(static_cast<std::size_t>(nl_), 0);
            std::vector<std::vector<FitEntry>> fit_lists(static_cast<std::size_t>(nl_));
            std::vector<Colour> nb;
            patches.neighbour_table(&nb);
            for (int p = 0; p < patches.count(); ++p) {
                const Patch& P = patches.patch(p);
                // The widths along the spatial axes: a patch's, the extent of its fragments along
                // its two tangents; a medium box's, its extent along the cell frame's three axes.
                Real width[3] = {0.0, 0.0, 0.0};
                // and the reach: from the centroid to the farther side along each (a box's: half its
                // extent, its centroid being the middle of a regular lattice's cell set).
                Real reach[3] = {0.0, 0.0, 0.0};
                if (P.box) {
                    width[0] = P.extent.x;
                    width[1] = P.extent.y;
                    width[2] = P.extent.z;
                    for (int a = 0; a < 3; ++a) {
                        reach[a] = Real(0.5 * width[a]);
                    }
                } else {
                    Real lo_a[2] = {std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max()};
                    Real hi_a[2] = {-lo_a[0], -lo_a[1]};
                    for (const int fi : P.fragments) {
                        for (const Vec3& v : patches.fragments()[static_cast<std::size_t>(fi)].poly) {
                            const Real t[2] = {dot(v, P.frame.t1), dot(v, P.frame.t2)};
                            for (int a = 0; a < 2; ++a) {
                                lo_a[a] = std::min(lo_a[a], t[a]);
                                hi_a[a] = std::max(hi_a[a], t[a]);
                            }
                        }
                    }
                    width[0] = Real(hi_a[0] - lo_a[0]);
                    width[1] = Real(hi_a[1] - lo_a[1]);
                    const Real centre_a[2] = {dot(P.centroid, P.frame.t1), dot(P.centroid, P.frame.t2)};
                    for (int a = 0; a < 2; ++a) {
                        reach[a] = std::max(hi_a[a] - centre_a[a], centre_a[a] - lo_a[a]);
                    }
                }
                const int states = P.uniform ? 1 : (P.box ? 2 * K * K : K * K);
                std::vector<PatchSet::Fit> fit;
                patches.slope_fit(p, &fit);
                for (int s = 0; s < states; ++s) {
                    const int l = patches.leaving_first(p) + s;
                    nu_l_[static_cast<std::size_t>(l)] = patches.state_measure(l);
                    std::array<Stencil, PatchSet::AXES>& st = l_stencil_[static_cast<std::size_t>(l)];
                    // The slots of the product `neighbours`: its axes are the stencils'.
                    for (int axis = 0; axis < PatchSet::AXES; ++axis) {
                        const std::size_t at = static_cast<std::size_t>(2 * (PatchSet::AXES * l + axis));
                        const Colour u = nb[at], h = nb[at + 1];
                        Stencil& q = st[static_cast<std::size_t>(axis)];
                        q.lo = static_cast<int>(std::lround(u.x));
                        q.hi = static_cast<int>(std::lround(u.y));
                        q.d_lo = h.x;
                        q.d_hi = h.y;
                    }
                    l_width_[static_cast<std::size_t>(l)] = {width[0], width[1], width[2], P.uniform ? Real(0.0) : inv,
                                                             P.uniform ? Real(0.0) : inv};
                    l_reach_[static_cast<std::size_t>(l)] = {reach[0], reach[1], reach[2],
                                                             P.uniform ? Real(0.0) : Real(0.5 * inv),
                                                             P.uniform ? Real(0.0) : Real(0.5 * inv)};
                    // A patch's two surface slopes are the least-squares fit over its neighbours
                    // (PatchSet::slope_fit; the product's pair stencil of slots 0 and 1 puts a
                    // diagonal neighbour's cross-axis difference on one axis): the neighbour's
                    // state is the one of the same direction.
                    if (!P.box) {
                        l_fitted_[static_cast<std::size_t>(l)] = 1;
                        for (const PatchSet::Fit& f : fit) {
                            const int q = patches.neighbour_state(p, s, f.patch);
                            if (q >= 0) {
                                fit_lists[static_cast<std::size_t>(l)].push_back({q, {f.c[0], f.c[1], f.d[0], f.d[1]}});
                            }
                        }
                    }
                }
            }

            // The moments of the four tables, and B.
            for (int i = 0; i < nin_; ++i) {
                const Column& col = tau.in_columns[static_cast<std::size_t>(i)];
                nu_in_hat_[static_cast<std::size_t>(i)] = col.nu;
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    sx_.push_back({col.arrive[k], i, col.arrive_mom[k]});
                }
                for (std::size_t k = 0; k < col.out.size(); ++k) {
                    ex_.push_back({col.out[k], i, col.out_mom[k]});
                }
            }
            for (int l = 0; l < nl_; ++l) {
                const Column& col = tau.leave_columns[static_cast<std::size_t>(l)];
                nu_l_hat_[static_cast<std::size_t>(l)] = col.nu;
                for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                    sz_.push_back({col.arrive[k], l, col.arrive_mom[k]});
                }
                for (std::size_t k = 0; k < col.out.size(); ++k) {
                    ez_.push_back({col.out[k], l, col.out_mom[k]});
                }
            }
            // The error of the lines' first moment: where each element's lines lie, on average,
            // against where the element's own measure puts them, relative to its width.
            residual_ = 0.0;
            for (int i = 0; i < nin_; ++i) {
                const Column& col = tau.in_columns[static_cast<std::size_t>(i)];
                for (std::size_t q = 0; q < 4; ++q) {
                    const Real width = in_width_[static_cast<std::size_t>(i)][q];
                    if (col.nu > 0.0 && width > 0.0) {
                        residual_ = std::max<Real>(residual_, std::abs(col.mean[q] - col.exact_mean[q]) / width);
                    }
                }
            }
            for (int l = 0; l < nl_; ++l) {
                const Column& col = tau.leave_columns[static_cast<std::size_t>(l)];
                for (std::size_t q = 0; q < static_cast<std::size_t>(PatchSet::AXES); ++q) {
                    const Real width = l_width_[static_cast<std::size_t>(l)][q];
                    if (col.nu > 0.0 && width > 0.0) {
                        residual_ = std::max<Real>(residual_, std::abs(col.mean[q] - col.exact_mean[q]) / width);
                    }
                }
            }
            first_rays_ = tau.first_rays;
            const auto flatten_b = [](const std::vector<std::vector<std::pair<int, Colour>>>& m,
                                      std::vector<int>* start, std::vector<BEntry>* out) {
                start->assign(m.size() + 1, 0);
                for (std::size_t a = 0; a < m.size(); ++a) {
                    (*start)[a + 1] = (*start)[a] + static_cast<int>(m[a].size());
                    for (const auto& [l, b] : m[a]) {
                        out->push_back({l, b});
                    }
                }
            };
            flatten_b(tau.matrix_x, &bx_start_, &bx_);
            flatten_b(tau.matrix_z, &bz_start_, &bz_);
            fit_start_.assign(fit_lists.size() + 1, 0);
            for (std::size_t l = 0; l < fit_lists.size(); ++l) {
                fit_start_[l + 1] = fit_start_[l] + static_cast<int>(fit_lists[l].size());
                fit_.insert(fit_.end(), fit_lists[l].begin(), fit_lists[l].end());
            }
            stored_ = static_cast<long>(first_rays_.size()) + 4 * static_cast<long>(sx_.size() + ex_.size()) +
                      static_cast<long>(PatchSet::AXES) * static_cast<long>(sz_.size() + ez_.size());
            if (const CorrectionTap tap = g_tap.load()) {
                tap(g_tap_user.load(), tau, patches, entries, geometry, *this);
            }
        }

        void Correction::run(const std::vector<Colour>& in_flux, const std::vector<Colour>& z, Result* out) const {
            // The slopes, limited, of the in-entries and of the patch states.
            std::vector<std::array<Colour, 4>> g_in(static_cast<std::size_t>(nin_));
            std::vector<std::array<Colour, PatchSet::AXES>> g_l(static_cast<std::size_t>(nl_));
            for (int i = 0; i < nin_; ++i) {
                const Colour own = density(in_flux, nu_in_, i);
                std::array<Colour, 4>& g = g_in[static_cast<std::size_t>(i)];
                Colour lowest = own, highest = own;
                for (int a = 0; a < 4; ++a) {
                    const Stencil& st = in_stencil_[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
                    g[static_cast<std::size_t>(a)] = slope_of(st, in_flux, nu_in_, own);
                    widen(st, in_flux, nu_in_, own, &lowest, &highest);
                }
                limit(own, lowest, highest, in_reach_[static_cast<std::size_t>(i)].data(), 4, g.data());
            }
            for (int l = 0; l < nl_; ++l) {
                if (!(nu_l_[static_cast<std::size_t>(l)] > 0.0)) {
                    continue;
                }
                const Colour own = density(z, nu_l_, l);
                std::array<Colour, PatchSet::AXES>& g = g_l[static_cast<std::size_t>(l)];
                Colour lowest = own, highest = own;
                for (int a = 0; a < PatchSet::AXES; ++a) {
                    const Stencil& st = l_stencil_[static_cast<std::size_t>(l)][static_cast<std::size_t>(a)];
                    g[static_cast<std::size_t>(a)] = slope_of(st, z, nu_l_, own);
                    if (!(l_fitted_[static_cast<std::size_t>(l)] != 0 && a < 2)) {
                        widen(st, z, nu_l_, own, &lowest, &highest);
                    }
                }
                if (l_fitted_[static_cast<std::size_t>(l)] != 0) {
                    // The patch's surface slopes: the least-squares fit over its neighbours.
                    g[0] = Colour{};
                    g[1] = Colour{};
                    const std::size_t f0 = static_cast<std::size_t>(fit_start_[static_cast<std::size_t>(l)]),
                                      f1 = static_cast<std::size_t>(fit_start_[static_cast<std::size_t>(l) + 1]);
                    std::vector<std::array<Real, 2>> offsets;
                    for (std::size_t i = f0; i < f1; ++i) {
                        offsets.push_back({fit_[i].c[2], fit_[i].c[3]});
                    }
                    for (std::size_t i = 0; i < offsets.size(); ++i) {
                        const int q = fit_[f0 + i].state;
                        const std::array<Real, 4>& c = fit_[f0 + i].c;
                        const Colour v = density(z, nu_l_, q);
                        g[0] = g[0] + c[0] * (v - own);
                        g[1] = g[1] + c[1] * (v - own);
                        widen(own, v, one_sided(offsets[i], offsets), &lowest, &highest);
                    }
                }
                limit(own, lowest, highest, l_reach_[static_cast<std::size_t>(l)].data(), PatchSet::AXES, g.data());
            }

            // The arrivals' and the out-entries' correction: (nu / nu_hat) M . g, by source element.
            out->arrival_x.assign(static_cast<std::size_t>(na_), Colour{});
            out->arrival_z.assign(static_cast<std::size_t>(na_), Colour{});
            out->out.assign(static_cast<std::size_t>(nout_), Colour{});
            out->out_private.assign(static_cast<std::size_t>(nout_), Colour{});
            out->priv.assign(static_cast<std::size_t>(nl_), Colour{});
            const auto factor = [](Real nu, Real hat) { return nu > 0.0 && hat > 0.0 ? nu / hat : Real(0.0); };
            const auto along = [](const Moment& m, const Colour* g, int axes) {
                Colour sum{};
                for (int a = 0; a < axes; ++a) {
                    sum = sum + m[static_cast<std::size_t>(a)] * g[a];
                }
                return sum;
            };
            out->first_rays.assign(static_cast<std::size_t>(nin_), Colour{});
            for (const Entry& e : sx_) {
                const std::size_t i = static_cast<std::size_t>(e.col);
                const auto a = static_cast<std::size_t>(e.row);
                const Colour delta = factor(nu_in_[i], nu_in_hat_[i]) * along(e.m, g_in[i].data(), 4);
                out->arrival_x[a] = out->arrival_x[a] + delta;
                out->first_rays[i] = out->first_rays[i] + first_rays_[a] * delta;
            }
            for (const Entry& e : ex_) {
                const std::size_t i = static_cast<std::size_t>(e.col);
                out->out[static_cast<std::size_t>(e.row)] =
                    out->out[static_cast<std::size_t>(e.row)] +
                    factor(nu_in_[i], nu_in_hat_[i]) * along(e.m, g_in[i].data(), 4);
            }
            for (const Entry& e : sz_) {
                const std::size_t l = static_cast<std::size_t>(e.col);
                out->arrival_z[static_cast<std::size_t>(e.row)] =
                    out->arrival_z[static_cast<std::size_t>(e.row)] +
                    factor(nu_l_[l], nu_l_hat_[l]) * along(e.m, g_l[l].data(), PatchSet::AXES);
            }
            for (const Entry& e : ez_) {
                const std::size_t l = static_cast<std::size_t>(e.col);
                const auto correction = factor(nu_l_[l], nu_l_hat_[l]) * along(e.m, g_l[l].data(), PatchSet::AXES);
                const auto row = static_cast<std::size_t>(e.row);
                out->out[row] = out->out[row] + correction;
                out->out_private[row] = out->out_private[row] + correction;
            }
            // B applied to the arrivals' correction: the leaving light it makes.
            for (int a = 0; a < na_; ++a) {
                for (int k = bx_start_[static_cast<std::size_t>(a)]; k < bx_start_[static_cast<std::size_t>(a) + 1];
                     ++k) {
                    const int l = bx_[static_cast<std::size_t>(k)].row;
                    const Colour& b = bx_[static_cast<std::size_t>(k)].b;
                    const Colour& c = out->arrival_x[static_cast<std::size_t>(a)];
                    out->priv[static_cast<std::size_t>(l)] =
                        out->priv[static_cast<std::size_t>(l)] + Colour{b.x * c.x, b.y * c.y, b.z * c.z};
                }
                for (int k = bz_start_[static_cast<std::size_t>(a)]; k < bz_start_[static_cast<std::size_t>(a) + 1];
                     ++k) {
                    const int l = bz_[static_cast<std::size_t>(k)].row;
                    const Colour& b = bz_[static_cast<std::size_t>(k)].b;
                    const Colour& c = out->arrival_z[static_cast<std::size_t>(a)];
                    out->priv[static_cast<std::size_t>(l)] =
                        out->priv[static_cast<std::size_t>(l)] + Colour{b.x * c.x, b.y * c.y, b.z * c.z};
                }
            }
        }

    }  // namespace detail

}  // namespace bolt
