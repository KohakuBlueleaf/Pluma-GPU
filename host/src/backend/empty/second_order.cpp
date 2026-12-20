#include "piece_shape.hpp"
#include "../assembly_parallel.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>

#include "bolt/backend/empty/table.hpp"
#include "bolt/core/slope_limit.hpp"

namespace bolt {

    BoundaryCorrection correction_boundary(const Interface& itf, const EmptyTable& table, const OutSlopes& slope) {
        BoundaryCorrection boundary;
        const auto retained = [&](int o) { return table.retained.empty() ? Real(1) : table.retained[o]; };
        const int P = static_cast<int>(itf.pieces.size());
        for (int p = 0; p < P; ++p) {
            const auto& piece = itf.pieces[p];
            if (itf.parts[piece.part].shared)
                continue;
            const int K = itf.K_of(piece.cell);
            for (int k = 0; k < K * K; ++k) {
                const int out = itf.entry(p, SIDE_OUT, k);
                if (!(retained(out) > 0))
                    continue;
                const auto o = static_cast<std::size_t>(out);
                const auto& g = slope[o];
                // The retained centroid shift applies to every receiver, including
                // escape and loss. Contract once per donor, even if no G row lands.
                const Real mass = itf.measure(out) * retained(out);
                for (std::size_t a = 0; a < 4; ++a) {
                    const Real shift = table.lines_moment.empty() ? 0 : table.lines_moment.at(o)[a];
                    const Real sink = table.sink_moment.at(o)[a] + table.sink.at(o) * shift;
                    const Real lost = table.lost_moment.at(o)[a] + table.lost.at(o) * shift;
                    for (std::size_t ch = 0; ch < 3; ++ch) {
                        boundary.sink[ch] += mass * g[ch][a] * sink;
                        boundary.lost[ch] += mass * g[ch][a] * lost;
                    }
                }
            }
        }
        return boundary;
    }

    std::vector<std::array<Real, 3>> second_order_correction(const Interface& itf, const EmptyTable& table,
                                                             const std::vector<std::array<Real, 3>>& out_flux,
                                                             const std::vector<char>* dark,
                                                             BoundaryCorrection* boundary, OutSlopes* slopes,
                                                             SecondOrderBatch* batch) {
        using Clock = std::chrono::steady_clock;
        auto mark = batch ? Clock::now() : Clock::time_point{};
        auto charge = [&](double& total) {
            const auto now = Clock::now();
            total += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        };
        const bool parallel = batch && batch->parallel;
        const bool paired = batch && batch->residual;
        if (boundary) {
            *boundary = {};
        }
        const int ne = itf.entry_count();
        const int P = static_cast<int>(itf.pieces.size());
        std::vector<std::array<Real, 3>> correction(static_cast<std::size_t>(ne), std::array<Real, 3>{});
        std::vector<PieceShape> shape(static_cast<std::size_t>(P));
        for (int p = 0; p < P; ++p) {
            shape[static_cast<std::size_t>(p)] = shape_of(itf.pieces[static_cast<std::size_t>(p)]);
        }
        const auto* cached = batch ? batch->neighbours : nullptr;
        const auto fresh = cached ? std::vector<std::vector<Neighbour>>{} : piece_neighbours(itf);
        const auto& neighbours = cached ? *cached : fresh;
        if (batch)
            charge(batch->geometry_ms);
        // Whether the out-entry `o` is structurally dark (no light can ever arrive: the solve's
        // `dark`, by entry first; none given: nothing is).
        const auto retained = [&](int o) {
            return table.retained.empty() ? Real(1) : table.retained[static_cast<std::size_t>(o)];
        };
        const auto is_dark = [&](int o) {
            return dark != nullptr && static_cast<std::size_t>(o) < dark->size() &&
                   (*dark)[static_cast<std::size_t>(o)] != 0;
        };
        // By out-entry: the slope (s, t, x, y) of the radiance of each channel, limited (monotone_scale,
        // core/slope_limit.hpp) by ONE scale for the three channels (so the correction does not change
        // the colour where channels differ).
        OutSlopes slope(ne), residual_slope(paired ? ne : 0);
        // All three channels, both fits and every incident edge use the same
        // donor measure. Cache the rounded divisions, never their reciprocals.
        std::vector<Real> mass_of;
        EntryFlux light;
        std::vector<char> changed;
        if (parallel) {
            mass_of.resize(ne);
            light.resize(ne);
            if (paired)
                changed.resize(P);
#pragma omp parallel for schedule(static)
            for (int p = 0; p < P; ++p) {
                const int count = itf.squares_of(itf.pieces[p].cell);
                const int begin = itf.entry(p, SIDE_OUT, 0);
                for (int o = begin; o < begin + count; ++o)
                    mass_of[o] = itf.measure(o) * retained(o);
                if (paired)
                    changed[p] = std::memcmp(out_flux.data() + begin, batch->residual->data() + begin,
                                             count * sizeof(out_flux[0])) != 0;
            }
        }
        const auto fit = [&](const EntryFlux& out_flux, OutSlopes& slope, const OutSlopes* full) {
            if (parallel) {
#pragma omp parallel for schedule(static)
                for (int o = 0; o < ne; ++o)
                    for (int ch = 0; ch < 3; ++ch)
                        light[o][ch] = mass_of[o] > 0 ? out_flux[o][ch] / mass_of[o] : Real(0);
            }
            const auto radiance = [&](int p, int k, int ch) {
                const int o = itf.entry(p, SIDE_OUT, k);
                if (parallel)
                    return light[o][ch];
                // An entry of no measure holds no light (as the differences treat it): radiance 0, never a
                // division by zero that would enter every neighbour's range and slope.
                const Real measure = itf.measure(o) * retained(o);
                return measure > 0.0
                           ? Real(out_flux[static_cast<std::size_t>(o)][static_cast<std::size_t>(ch)] / measure)
                           : Real(0.0);
            };
            // Each piece owns its OUT entries. The boundary sums stay in donor order below.
            assembly_parallel::run(
                P,
                [&](int p) {
                    const PositionPiece& piece = itf.pieces[static_cast<std::size_t>(p)];
                    if (itf.parts[static_cast<std::size_t>(piece.part)].shared) {
                        return;
                    }
                    const int K = itf.K_of(piece.cell);
                    // Direction differences stay within this piece. Position differences
                    // only use its immediate neighbours, even for one-sided support.
                    if (full && !changed[p] &&
                        std::none_of(neighbours[p].begin(), neighbours[p].end(),
                                     [&](const Neighbour& nb) { return changed[nb.piece]; })) {
                        const int begin = itf.entry(p, SIDE_OUT, 0);
                        std::copy_n(full->begin() + begin, K * K, slope.begin() + begin);
                        return;
                    }
                    const PieceShape& me = shape[static_cast<std::size_t>(p)];
                    const Real h = Real(1.0) / static_cast<Real>(K);
                    std::vector<int> used;
                    std::vector<std::array<Real, 2>> offsets;
                    for (int k = 0; k < K * K; ++k) {
                        // The neighbours the position slope is taken from: those of the same part that are
                        // neither in the entry's own grid cell (a cut line inside one grid cell: across it
                        // the light is different light by construction, 6.2) nor of the other kind of
                        // light (a structurally dark entry beside a lit one: the zero is no data of the lit
                        // light's slope, 6.4: a support never reaches through the other kind).
                        const int out = itf.entry(p, SIDE_OUT, k);
                        if (!(retained(out) > 0)) {
                            continue;
                        }
                        const bool dark_here = is_dark(out);
                        used.clear();
                        offsets.clear();
                        for (const Neighbour& nb : neighbours[static_cast<std::size_t>(p)]) {
                            const PositionPiece& q = itf.pieces[static_cast<std::size_t>(nb.piece)];
                            if (itf.parts[static_cast<std::size_t>(q.part)].shared || q.part != piece.part ||
                                (q.iu == piece.iu && q.iv == piece.iv) ||
                                !(retained(itf.entry(nb.piece, SIDE_OUT, k)) > 0) ||
                                is_dark(itf.entry(nb.piece, SIDE_OUT, k)) != dark_here) {
                                continue;
                            }
                            const Vec2 d = shape[static_cast<std::size_t>(nb.piece)].centre - me.centre;
                            used.push_back(nb.piece);
                            offsets.push_back({d.x, d.y});
                        }
                        Real scale = 1.0;
                        std::array<std::array<Real, 4>, 3> g{};
                        for (int ch = 0; ch < 3; ++ch) {
                            const Real here = radiance(p, k, ch);
                            // The range of the values of the entry and of the neighbours its slopes are
                            // taken from: the linear light stays inside it (monotone_scale).
                            Real lowest = here, highest = here;
                            Real axx = 0.0, axy = 0.0, ayy = 0.0, bx = 0.0, by = 0.0;
                            for (std::size_t i = 0; i < used.size(); ++i) {
                                const Vec2 d{offsets[i][0], offsets[i][1]};
                                const Real dl = radiance(used[i], k, ch) - here;
                                widen_range(here, here + dl, one_sided(offsets[i], offsets), &lowest, &highest);
                                axx += d.x * d.x;
                                axy += d.x * d.y;
                                ayy += d.y * d.y;
                                bx += d.x * dl;
                                by += d.y * dl;
                            }
                            const Real det = axx * ayy - axy * axy, trace = axx + ayy;
                            std::array<Real, 4>& gc = g[static_cast<std::size_t>(ch)];
                            if (trace > 0.0) {
                                if (det > Real(1e-9) * trace * trace) {
                                    gc[0] = (ayy * bx - axy * by) / det;
                                    gc[1] = (axx * by - axy * bx) / det;
                                } else {
                                    // The offsets lie on one line: the slope along it.
                                    const Real half = Real(0.5) * trace;
                                    const Real disc = std::sqrt(std::max<Real>(0.0, half * half - det));
                                    const Real lambda = half + disc;
                                    Vec2 v = std::abs(axy) > 0.0 ? Vec2{lambda - ayy, axy}
                                                                 : (axx >= ayy ? Vec2{1.0, 0.0} : Vec2{0.0, 1.0});
                                    const Real norm = std::sqrt(v.x * v.x + v.y * v.y);
                                    if (norm > 0.0 && lambda > 0.0) {
                                        v = (Real(1.0) / norm) * v;
                                        const Real along = (v.x * bx + v.y * by) / lambda;
                                        gc[0] = along * v.x;
                                        gc[1] = along * v.y;
                                    }
                                }
                            }
                            const int ku = k % K, kv = k / K;
                            const auto difference = [&](bool lower, bool upper, int step) -> Real {
                                // (a direction square of the other kind of light is no neighbour either)
                                lower = lower && retained(itf.entry(p, SIDE_OUT, k - step)) > 0 &&
                                        is_dark(itf.entry(p, SIDE_OUT, k - step)) == dark_here;
                                upper = upper && retained(itf.entry(p, SIDE_OUT, k + step)) > 0 &&
                                        is_dark(itf.entry(p, SIDE_OUT, k + step)) == dark_here;
                                if (lower) {
                                    widen_range(here, radiance(p, k - step, ch), !upper, &lowest, &highest);
                                }
                                if (upper) {
                                    widen_range(here, radiance(p, k + step, ch), !lower, &lowest, &highest);
                                }
                                if (lower && upper) {
                                    return (radiance(p, k + step, ch) - radiance(p, k - step, ch)) / (Real(2.0) * h);
                                }
                                if (upper) {
                                    return (radiance(p, k + step, ch) - here) / h;
                                }
                                if (lower) {
                                    return (here - radiance(p, k - step, ch)) / h;
                                }
                                return Real(0.0);
                            };
                            gc[2] = difference(ku > 0, ku < K - 1, 1);
                            gc[3] = difference(kv > 0, kv < K - 1, K);
                            // The largest excursion of the linear light inside the entry: the position part
                            // from the area centroid (the piece's reach), the direction part from the
                            // square's centre (half its side); the slope is scaled so that the light stays
                            // within [lowest, highest], the values of the entry and its neighbours (the
                            // monotone limiter: a jump of the light is cut, it is the lines' work).
                            Real spread = std::abs(gc[0]) * me.reach.x + std::abs(gc[1]) * me.reach.y +
                                          Real(0.5) * (std::abs(gc[2]) + std::abs(gc[3])) * h;
                            if (!table.lines_moment.empty()) {
                                for (std::size_t axis = 0; axis < 4; ++axis) {
                                    spread +=
                                        std::abs(gc[axis] * table.lines_moment[static_cast<std::size_t>(out)][axis]);
                                }
                            }
                            scale = std::min(scale, monotone_scale(here, lowest, highest, spread));
                        }
                        for (auto& gc : g) {
                            for (Real& v : gc) {
                                v *= scale;
                            }
                        }
                        const auto o = static_cast<std::size_t>(out);
                        slope[o] = g;
                    }
                },
                parallel);
        };
        fit(out_flux, slope, nullptr);
        if (paired)
            fit(*batch->residual, residual_slope, parallel ? &slope : nullptr);
        if (batch)
            charge(batch->slopes_ms);
        if (boundary)
            *boundary = correction_boundary(itf, table, slope);
        if (batch)
            charge(batch->boundary_ms);
        if (paired) {
            // G is stored by donor. Compute both products together, then scatter
            // bounded chunks in storage order so even repeated rows round identically.
            batch->deposited.assign(ne, {});
            constexpr std::size_t chunk = 8192;
            const auto count = table.G.vals.size();
            struct Deposit {
                int row;
                std::array<Real, 3> full, residual;
            };
#pragma omp parallel if (parallel)
            {
                std::vector<Deposit> work(chunk);
#pragma omp for ordered schedule(static, 1)
                for (std::size_t start = 0; start < count; start += chunk) {
                    const auto size = std::min(chunk, count - start);
                    for (std::size_t j = 0; j < size; ++j) {
                        const auto i = start + j;
                        const int o = table.G.cols[i];
                        auto m = table.M[i];
                        if (!table.lines_moment.empty()) {
                            for (std::size_t axis = 0; axis < 4; ++axis)
                                m[axis] += table.G.vals[i] * table.lines_moment[o][axis];
                        }
                        const Real mass = parallel ? mass_of[o] : itf.measure(o) * retained(o);
                        const auto dot = [&](const auto& g) {
                            return mass * (m[0] * g[0] + m[1] * g[1] + m[2] * g[2] + m[3] * g[3]);
                        };
                        work[j].row = table.G.rows[i];
                        for (int ch = 0; ch < 3; ++ch) {
                            work[j].full[ch] = dot(slope[o][ch]);
                            work[j].residual[ch] = dot(residual_slope[o][ch]);
                        }
                    }
#pragma omp ordered
                    {
                        for (std::size_t j = 0; j < size; ++j) {
                            const auto& v = work[j];
                            for (int ch = 0; ch < 3; ++ch) {
                                correction[v.row][ch] += v.full[ch];
                                batch->deposited[v.row][ch] += v.residual[ch];
                            }
                        }
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < table.G.vals.size(); ++i) {
                const int o = table.G.cols[i];
                auto m = table.M[i];
                if (!table.lines_moment.empty()) {
                    for (std::size_t axis = 0; axis < 4; ++axis) {
                        m[axis] += table.G.vals[i] * table.lines_moment[static_cast<std::size_t>(o)][axis];
                    }
                }
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const std::array<Real, 4>& g = slope[static_cast<std::size_t>(o)][ch];
                    correction[static_cast<std::size_t>(table.G.rows[i])][ch] +=
                        itf.measure(o) * retained(o) * (m[0] * g[0] + m[1] * g[1] + m[2] * g[2] + m[3] * g[3]);
                }
            }
        }
        if (batch)
            charge(batch->deposit_ms);
        if (slopes)
            *slopes = std::move(slope);
        return correction;
    }

}  // namespace bolt
