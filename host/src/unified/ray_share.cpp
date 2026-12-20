#include "bolt/unified/ray_share.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    int grid_side(Real lines, int rows_per_cell) {
        const Real per_side =
            std::sqrt(std::max<Real>(0.0, lines) / (CHI_SQUARE_MIN_EXPECTED * static_cast<Real>(rows_per_cell)));
        const int side = static_cast<int>(std::floor(per_side));
        return std::max(2, side);
    }

    int PieceGrid::cell(Vec2 st) const {
        const int si = static_cast<int>(std::upper_bound(s_cut.begin(), s_cut.end(), st.x) - s_cut.begin());
        const int ti = static_cast<int>(std::upper_bound(t_cut.begin(), t_cut.end(), st.y) - t_cut.begin());
        return si + side * ti;
    }

    namespace {

        // The raw estimate of a beam's unevenness over the cells of positive measure and its
        // standard deviation under evenness.
        struct Raw {
            Real n_eff = 0.0, spread = 0.0, sd = 0.0;
            bool carries() const { return n_eff > 0.0 && spread > SIGNIFICANT_SDS * sd; }
        };

        Raw raw_estimate(const Real* bins, const Real* measure, std::size_t cells, Real sum, Real square) {
            Raw out;
            if (!(sum > 0.0) || !(square > 0.0)) {
                return out;
            }
            out.n_eff = sum * sum / square;
            Real chi = 0.0;
            int m = 0;
            for (std::size_t s = 0; s < cells; ++s) {
                if (!(measure[s] > 0.0)) {
                    continue;
                }
                const Real d = bins[s] / sum - measure[s];
                chi += d * d / measure[s];
                ++m;
            }
            out.spread = chi - static_cast<Real>(m - 1) / out.n_eff;
            out.sd = std::sqrt(2.0 * static_cast<Real>(m - 1)) / out.n_eff;
            return out;
        }

    }  // namespace

    BeamStat beam_stat(const BeamCount& own, const SubShares& measure, const BinCount& pooled,
                       const std::vector<Real>& pooled_measure) {
        // The position quarters' shares of the measure, and the entry's own lines folded to them.
        SubShares positions{};
        std::array<Real, 4> folded{};
        for (int s = 0; s < SUB_CELLS; ++s) {
            positions[static_cast<std::size_t>(s % 4)] += measure[static_cast<std::size_t>(s)];
            folded[static_cast<std::size_t>(s % 4)] += own.sub[static_cast<std::size_t>(s)];
        }
        const Raw entry = raw_estimate(own.sub.data(), measure.data(), own.sub.size(), own.sum, own.square);
        const Raw quarters = raw_estimate(folded.data(), positions.data(), 4, own.sum, own.square);
        const Raw grid =
            raw_estimate(pooled.bin.data(), pooled_measure.data(), pooled.bin.size(), pooled.sum, pooled.square);
        BeamStat out;
        out.n_eff = entry.n_eff;
        const Real position = grid.carries() ? grid.spread : 0.0;
        const Real direction = entry.carries() ? std::max<Real>(0.0, entry.spread - quarters.spread) : 0.0;
        out.spread = std::max(position + direction, entry.carries() ? entry.spread : Real(0.0));
        return out;
    }

    BeamStat position_stat(const PositionCount& own, const std::array<Real, 4>& measure, const BinCount& pooled,
                           const std::vector<Real>& pooled_measure) {
        const Raw quarters = raw_estimate(own.bin.data(), measure.data(), own.bin.size(), own.sum, own.square);
        const Raw grid =
            raw_estimate(pooled.bin.data(), pooled_measure.data(), pooled.bin.size(), pooled.sum, pooled.square);
        BeamStat out;
        out.n_eff = quarters.n_eff;
        out.spread =
            std::max(grid.carries() ? grid.spread : Real(0.0), quarters.carries() ? quarters.spread : Real(0.0));
        return out;
    }

    Real table_effect(const std::vector<Real>& table, int rows_count, int classes, bool lines, Real* noise) {
        const std::size_t k_count = static_cast<std::size_t>(classes);
        const std::size_t n_rows = static_cast<std::size_t>(rows_count);
        std::vector<Real> row(n_rows, 0.0), column(k_count, 0.0);
        Real total = 0.0;
        for (int s = 0; s < rows_count; ++s) {
            for (std::size_t k = 0; k < k_count; ++k) {
                const Real n = table[static_cast<std::size_t>(s) * k_count + k];
                row[static_cast<std::size_t>(s)] += n;
                column[k] += n;
                total += n;
            }
        }
        if (noise) {
            *noise = 0.0;
        }
        if (!(total > 0.0) || (lines && total < 2.0)) {
            return 0.0;
        }
        Real phi = 0.0;
        int rows = 0, columns = 0;
        for (int s = 0; s < rows_count; ++s) {
            rows += row[static_cast<std::size_t>(s)] > 0.0 ? 1 : 0;
            for (std::size_t k = 0; k < k_count; ++k) {
                const Real rc = row[static_cast<std::size_t>(s)] * column[k];
                if (!(rc > 0.0)) {
                    continue;
                }
                const Real d = table[static_cast<std::size_t>(s) * k_count + k] - rc / total;
                phi += d * d / rc;
            }
        }
        for (std::size_t k = 0; k < k_count; ++k) {
            columns += column[k] > 0.0 ? 1 : 0;
        }
        if (lines) {
            const Real dof = static_cast<Real>((rows - 1) * (columns - 1));
            phi -= dof / (total - 1.0);
            if (noise) {
                *noise = std::sqrt(2.0 * dof) / total;
            }
        }
        return phi;
    }

    Real needed_share(const BeamStat& beam, Real receiver_spread) {
        if (!(beam.spread > 0.0) || !(receiver_spread > 0.0) || !(beam.n_eff > 0.0)) {
            return 0.0;
        }
        const Real a = beam.n_eff * beam.spread * receiver_spread;
        const Real c = receiver_spread;
        if (!(a > 1.0)) {
            return 0.0;
        }
        const Real root = a + c - a * c;
        const Real f = root >= 0.0 ? (c + std::sqrt(root)) / (a + c) : c / (a + c);
        return 1.0 - f;
    }

    Real ray_share(ShareSetting setting, bool field_law, const BeamStat* beam, Real receiver_spread) {
        if (!field_law || setting == ShareSetting::ALL_RAYS) {
            return 1.0;
        }
        if (setting == ShareSetting::ALL_FIELD || !beam) {
            return 0.0;
        }
        return needed_share(*beam, receiver_spread);
    }

    namespace {

        // The area of the piece's polygons on the side of the line `axis` = x (axis 0: s,
        // 1: t) where the coordinate is at most x.
        Real area_below(const ConvexSet& polygons, int axis, Real x) {
            const HalfPlane h{axis == 0 ? Vec2{-1.0, 0.0} : Vec2{0.0, -1.0}, axis == 0 ? Vec2{x, 0.0} : Vec2{0.0, x}};
            Real a = 0.0;
            for (const Polygon& p : polygons) {
                a += area(clip(p, h));
            }
            return a;
        }

        // The coordinate below which a `fraction` of the piece's measure lies along `axis`:
        // bisection until the interval no longer shrinks.
        Real quantile(const ConvexSet& polygons, int axis, Real fraction) {
            Vec2 lo{0.0, 0.0}, hi{0.0, 0.0};
            bool first = true;
            for (const Polygon& p : polygons) {
                Vec2 a, b;
                bounds(p, a, b);
                lo = first ? a : Vec2{std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = first ? b : Vec2{std::max(hi.x, b.x), std::max(hi.y, b.y)};
                first = false;
            }
            Real l = axis == 0 ? lo.x : lo.y, h = axis == 0 ? hi.x : hi.y;
            const Real half = fraction * area(polygons);
            for (;;) {
                const Real mid = 0.5 * (l + h);
                if (!(mid > l && mid < h)) {
                    return mid;
                }
                (area_below(polygons, axis, mid) < half ? l : h) = mid;
            }
        }

    }  // namespace

    Vec2 piece_medians(const ConvexSet& polygons) {
        return {quantile(polygons, 0, 0.5), quantile(polygons, 1, 0.5)};
    }

    Real quarter_area(const Polygon& polygon, Vec2 median, int quarter) {
        // The half-planes s >= median.x or s <= median.x, and the same in t. A polygon whose
        // bounding box lies on one side of a median line is wholly on it or wholly off it.
        const bool upper_s = (quarter & 1) != 0, upper_t = (quarter & 2) != 0;
        Vec2 lo, hi;
        bounds(polygon, lo, hi);
        if ((upper_s ? hi.x <= median.x : lo.x >= median.x) || (upper_t ? hi.y <= median.y : lo.y >= median.y)) {
            return 0.0;
        }
        if ((upper_s ? lo.x >= median.x : hi.x <= median.x) && (upper_t ? lo.y >= median.y : hi.y <= median.y)) {
            return area(polygon);
        }
        Polygon p = polygon;
        if (!(upper_s ? lo.x >= median.x : hi.x <= median.x)) {
            p = clip(p, HalfPlane{Vec2{upper_s ? Real(1.0) : Real(-1.0), Real(0.0)}, Vec2{median.x, Real(0.0)}});
        }
        if (p.empty()) {
            return 0.0;
        }
        if (!(upper_t ? lo.y >= median.y : hi.y <= median.y)) {
            p = clip(p, HalfPlane{Vec2{Real(0.0), upper_t ? Real(1.0) : Real(-1.0)}, Vec2{Real(0.0), median.y}});
        }
        return p.empty() ? 0.0 : area(p);
    }

    SubCells::SubCells(const CellGeometry& geometry, const CellEntries& entries)
        : geometry_(&geometry), entries_(&entries) {
        const long pieces = static_cast<long>(entries.pieces.size());
        median_.resize(entries.pieces.size());
        quarter_.resize(entries.pieces.size());
        grids_.resize(entries.pieces.size());
#pragma omp parallel for schedule(static)
        for (long i = 0; i < pieces; ++i) {
            const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(i)];
            const Vec2 m = piece_medians(pc.polygons);
            median_[static_cast<std::size_t>(i)] = m;
            std::array<Real, 4> q{};
            Real total = 0.0;
            for (int k = 0; k < 4; ++k) {
                for (const Polygon& poly : pc.polygons) {
                    q[static_cast<std::size_t>(k)] += quarter_area(poly, m, k);
                }
                total += q[static_cast<std::size_t>(k)];
            }
            for (Real& v : q) {
                v = total > 0.0 ? v / total : 0.25;
            }
            quarter_[static_cast<std::size_t>(i)] = q;
        }
    }

    int SubCells::direction_quarter(bool out, int entry, Vec3 w) const {
        const EntryRef ref = (out ? entries_->out_ref : entries_->in_ref)[static_cast<std::size_t>(entry)];
        const EntryPiece& pc = entries_->pieces[static_cast<std::size_t>(ref.piece)];
        const Frame f = geometry_->faces[static_cast<std::size_t>(pc.face)].frame();
        const int K = geometry_->K;
        const Vec2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        const int du = s.x * K - static_cast<Real>(ref.square % K) >= 0.5 ? 1 : 0;
        const int dv = s.y * K - static_cast<Real>(ref.square / K) >= 0.5 ? 1 : 0;
        return du + 2 * dv;
    }

    const PieceGrid& SubCells::grid(int piece, int side) const {
        std::vector<std::unique_ptr<PieceGrid>>& by_side = grids_[static_cast<std::size_t>(piece)];
        if (by_side.size() <= static_cast<std::size_t>(side)) {
            by_side.resize(static_cast<std::size_t>(side) + 1);
        }
        std::unique_ptr<PieceGrid>& slot = by_side[static_cast<std::size_t>(side)];
        if (!slot) {
            const ConvexSet& polygons = entries_->pieces[static_cast<std::size_t>(piece)].polygons;
            slot = std::make_unique<PieceGrid>();
            PieceGrid& g = *slot;
            g.side = side;
            // Two cells a side cut at the piece's medians, already found.
            if (side == 2) {
                g.s_cut.push_back(median_[static_cast<std::size_t>(piece)].x);
                g.t_cut.push_back(median_[static_cast<std::size_t>(piece)].y);
            }
            for (int i = 1; i < side && side != 2; ++i) {
                g.s_cut.push_back(quantile(polygons, 0, static_cast<Real>(i) / static_cast<Real>(side)));
                g.t_cut.push_back(quantile(polygons, 1, static_cast<Real>(i) / static_cast<Real>(side)));
            }
            // The share of the piece in each cell: each polygon cut into the strips of s and then
            // into the cells of t.
            g.measure.assign(static_cast<std::size_t>(side) * side, 0.0);
            Real total = 0.0;
            const auto between = [](const Polygon& p, int axis, bool has_lo, Real lo, bool has_hi, Real hi) {
                Polygon q = p;
                if (has_lo && !q.empty()) {
                    q = clip(q, HalfPlane{axis == 0 ? Vec2{Real(1.0), Real(0.0)} : Vec2{Real(0.0), Real(1.0)},
                                          axis == 0 ? Vec2{lo, Real(0.0)} : Vec2{Real(0.0), lo}});
                }
                if (has_hi && !q.empty()) {
                    q = clip(q, HalfPlane{axis == 0 ? Vec2{Real(-1.0), Real(0.0)} : Vec2{Real(0.0), Real(-1.0)},
                                          axis == 0 ? Vec2{hi, Real(0.0)} : Vec2{Real(0.0), hi}});
                }
                return q;
            };
            for (const Polygon& poly : polygons) {
                for (int si = 0; si < side; ++si) {
                    const Polygon strip =
                        between(poly, 0, si > 0, si > 0 ? g.s_cut[static_cast<std::size_t>(si - 1)] : 0.0,
                                si + 1 < side, si + 1 < side ? g.s_cut[static_cast<std::size_t>(si)] : 0.0);
                    if (strip.empty()) {
                        continue;
                    }
                    for (int ti = 0; ti < side; ++ti) {
                        const Polygon cell =
                            between(strip, 1, ti > 0, ti > 0 ? g.t_cut[static_cast<std::size_t>(ti - 1)] : 0.0,
                                    ti + 1 < side, ti + 1 < side ? g.t_cut[static_cast<std::size_t>(ti)] : 0.0);
                        const Real a = cell.empty() ? 0.0 : area(cell);
                        g.measure[static_cast<std::size_t>(si + side * ti)] += a;
                        total += a;
                    }
                }
            }
            for (Real& v : g.measure) {
                v = total > 0.0 ? v / total : 1.0 / static_cast<Real>(side * side);
            }
        }
        return *slot;
    }

    int SubCells::piece_of(bool out, int entry) const {
        return (out ? entries_->out_ref : entries_->in_ref)[static_cast<std::size_t>(entry)].piece;
    }

    SubShares SubCells::measure(bool out, int entry) const {
        const EntryRef ref = (out ? entries_->out_ref : entries_->in_ref)[static_cast<std::size_t>(entry)];
        const std::array<Real, 4>& q = quarter_[static_cast<std::size_t>(ref.piece)];
        SubShares share{};
        for (int s = 0; s < SUB_CELLS; ++s) {
            share[static_cast<std::size_t>(s)] = 0.25 * q[static_cast<std::size_t>(s % 4)];
        }
        return share;
    }

    int SubCells::of(bool out, int entry, Vec2 st, Vec3 w) const {
        const EntryRef ref = (out ? entries_->out_ref : entries_->in_ref)[static_cast<std::size_t>(entry)];
        const EntryPiece& pc = entries_->pieces[static_cast<std::size_t>(ref.piece)];
        const Vec2 m = median_[static_cast<std::size_t>(ref.piece)];
        const Frame f = geometry_->faces[static_cast<std::size_t>(pc.face)].frame();
        const int K = geometry_->K;
        const Vec2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        const int du = s.x * K - static_cast<Real>(ref.square % K) >= 0.5 ? 1 : 0;
        const int dv = s.y * K - static_cast<Real>(ref.square / K) >= 0.5 ? 1 : 0;
        const int pu = st.x >= m.x ? 1 : 0, pv = st.y >= m.y ? 1 : 0;
        return pu + 2 * pv + 4 * du + 8 * dv;
    }

}  // namespace bolt
