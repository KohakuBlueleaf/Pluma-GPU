// The ray share of a line that leaves a cell through an out-entry (docs/implementation.md 5.2,
// 6.6): every beam is carried by the field and by rays at once; at an exit (1 - r) of the
// line's weight is laid on the out-entry (the field part) and r goes on as the line (the ray
// part). ray_share is the ONE function that decides r; every walk (the builder, the lamp end,
// the entry relation, the tally's label) asks it.
#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "bolt/geometry/polygon.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    // ALL_FIELD: r = 0 at an exit after a field-law event (the field part is all of it);
    // ALL_RAYS: r = 1 at every exit; NEEDED: the smallest r at which the field share's bias
    // is down to the noise the beam's lines carry anyway (needed_share).
    enum class ShareSetting { ALL_FIELD, ALL_RAYS, NEEDED };

    // What a free flight hands on of the pattern of the light inside an entry (5.2: the receiver's
    // unevenness the out-entry's light meets is the neighbour's own PLUS what the neighbour's light
    // hands on to ITS receivers). The pattern's amplitude after a flight is multiplied by a gain with
    // modulus at most 1 (a parallel bundle keeps it whole at any distance; a bundle spread over
    // directions with density a(p) has the amplitude at spatial frequency xi multiplied by the
    // integral of a(p) exp(-i d xi . p) dp, whose modulus is at most 1), so the DERIVED statement is
    // the bound: a flight never raises the pattern; the factor on the spread (a square: the gain
    // squared) is at most 1. But the spreads of several generations cannot simply be added (a sum of
    // s^2 is no variance), and edges below 1 do not make the iteration a contraction; so the bound is
    // a comparison value, not the default.
    //   NONE:         the factor is 0: only the receivers' DIRECT spread counts (the default: a baseline
    //                 that claims nothing it cannot derive). It is known to ask for too few lines
    //                 behind a cell that passes a pattern on (a bare surface lying in its face): the
    //                 receiver's own spread is 0 there and what it hands on is not counted.
    //   BOUND:        the factor is 1, the derived upper bound of the gain. It can only ask for more
    //                 rays than needed (a cost), never lose light to mixing, but the fixed point of the
    //                 spreads (eff = direct + sum w x recv(eff)) is a series of a matrix whose column
    //                 sums are the operator's weights, 1 in a closed lossless scene: there it does NOT
    //                 settle (shares_and_spreads throws after 100000 sweeps), and in a lossy scene it
    //                 settles to a sum of generations that is no variance.
    //   POINT_READER: 1 - (t^2 / (t^2 + 1/2))^(3/2), squared, t = d / sqrt(area): the relative range
    //                 of the solid-angle density d / (d^2 + r^2)^(3/2) between the corner and the
    //                 centre of a square seen from a POINT at height d above its centre. That is a
    //                 point reader's geometry, NOT a law of how a pattern survives a flight (d over
    //                 the square root of an area does not determine the gain); kept only so that one
    //                 run can show the difference to the others.
    enum class HandOn { NONE, BOUND, POINT_READER };

    // The factor the weight of a hand-on term is multiplied by, for a flight of length d between
    // a piece of area A: `t2` = d^2 / A (the squared distance over the area of the piece it lands
    // on, or of the out-entry's piece for an exit's hand-on). The ONE function the empty space's
    // table (operators.cpp) and the cells' exits (build_field.cpp) both call.
    inline Real hand_on_factor(HandOn setting, Real t2) {
        switch (setting) {
            case HandOn::BOUND:
                return 1.0;
            case HandOn::NONE:
                return 0.0;
            case HandOn::POINT_READER: {
                const Real q = t2 / (t2 + 0.5);
                const Real b = 1.0 - q * std::sqrt(q);
                return b * b;
            }
        }
        return 1.0;
    }

    // The sub-cells of an entry: its piece halved in each of its two position coordinates
    // by measure and its direction square halved in each of its two coordinates.
    constexpr int SUB_CELLS = 16;

    // The shares of an entry's measure the sub-cells hold (the sub-cell index is
    // pu + 2 pv + 4 du + 8 dv); they sum to 1.
    using SubShares = std::array<Real, SUB_CELLS>;

    // The condition of validity of the chi-square statistic: a cell expects at least this many
    // lines; the grids below are as fine as the pooled lines carry it, and a standard deviation
    // is trusted above this many of itself.
    constexpr Real CHI_SQUARE_MIN_EXPECTED = 5.0;
    constexpr Real SIGNIFICANT_SDS = 2.0;

    // The side q of the grid of a piece for `lines` pooled lines: the largest q for which a cell
    // expects at least CHI_SQUARE_MIN_EXPECTED of them (`rows_per_cell`: the rows each cell is
    // cut into, 1 for a beam's position, 4 for a receiver's table with the direction quarters),
    // never below 2 (a grid of fewer than two cells a side has no position to test).
    int grid_side(Real lines, int rows_per_cell);

    // The lines of a beam that land in one entry: their weights by sub-cell, the sum and the
    // sum of squares.
    struct BeamCount {
        std::array<Real, SUB_CELLS> sub{};
        Real sum = 0.0, square = 0.0;
        void add(int sub_cell, Real weight) {
            sub[static_cast<std::size_t>(sub_cell)] += weight;
            sum += weight;
            square += weight * weight;
        }
    };

    // The events of a bundle that arrive at a piece, counted BY POSITION only: each real event once
    // (its weight w into the sum, w^2 into the square), in the position quarter (pu + 2 pv, the
    // index of a sub-cell modulo 4) of its point. An event with a row of a uniform (diffuse) side has no
    // arriving direction that matters to its row, so its statistic has the degrees of freedom of the
    // position classes (the cells of positive measure less one), never those of the 16 sub-cells and
    // never four copies of one event as four observations (n_eff would be four times too large).
    struct PositionCount {
        std::array<Real, 4> bin{};
        Real sum = 0.0, square = 0.0;
        void add(int position, Real weight) {
            bin[static_cast<std::size_t>(position)] += weight;
            sum += weight;
            square += weight * weight;
        }
    };

    // Weights of lines by cell of a grid, the sum and the sum of squares.
    struct BinCount {
        std::vector<Real> bin;
        Real sum = 0.0, square = 0.0;
        BinCount() = default;
        explicit BinCount(int cells) : bin(static_cast<std::size_t>(cells), 0.0) {}
        void add(int cell, Real weight) {
            bin[static_cast<std::size_t>(cell)] += weight;
            sum += weight;
            square += weight * weight;
        }
    };

    // A piece cut into side x side cells by the quantiles of its measure along s and along t
    // (equal marginal measure: equal cells for a rectangle), with the share of the piece each
    // cell holds; the cell of the point st is s + side t.
    struct PieceGrid {
        int side = 0;
        std::vector<Real> s_cut, t_cut, measure;
        int cell(Vec2 st) const;
    };

    // What the rule asks of a beam at an out-entry: its effective number of lines
    // n_eff = (sum w)^2 / sum w^2 and its relative unevenness squared inside the entry
    // (`spread`, 0 where the estimate is within twice its own standard deviation).
    struct BeamStat {
        Real n_eff = 0.0, spread = 0.0;
    };

    // The unevenness u2 of a beam inside an entry, for the rule: the chi-square
    // sum_s (p_s - e_s)^2 / e_s of the cells' shares (p_s the share of the beam's weight in cell
    // s, e_s the share of the measure it holds) with its noise floor (m - 1) / n_eff taken off,
    // m the cells of positive measure. The form it takes depends on what the beam's lines can
    // carry:
    // - POSITION, from `pooled` (the lines of the beam in all the entries of the entry's piece,
    //   by the cell of the piece's grid, `pooled_measure` the cells' shares): a pattern finer than
    //   half a piece is a matter of position, and a pool over the piece's direction squares
    //   carries it to the cells' size; used where its estimate is above SIGNIFICANT_SDS of its own
    //   standard deviation sqrt(2 (m - 1)) / n_eff, else 0;
    // - DIRECTION, from the entry's own lines (`own`, its 16 sub-cells): the part of its own
    //   estimate that its position quarters do not hold, used only where the entry's own
    //   estimate is above SIGNIFICANT_SDS of its standard deviation, else 0;
    // the sum, or the entry's own whole estimate where that is larger and above its noise.
    // n_eff is the entry's own. No estimate within its own noise gives a spread.
    BeamStat beam_stat(const BeamCount& own, const SubShares& measure, const BinCount& pooled,
                       const std::vector<Real>& pooled_measure);

    // The same for a bundle of EVENTS counted by position (PositionCount): the position quarters of
    // the piece, `measure` their shares of the piece's measure, and the pooled grid as in beam_stat.
    // n_eff = (sum w)^2 / sum w^2 over the events, each counted once; the spread is the larger of the
    // two position estimates (the quarters' and the grid's, which is the finer version of the same
    // thing: they are not added), each used only above SIGNIFICANT_SDS of its own standard deviation.
    BeamStat position_stat(const PositionCount& own, const std::array<Real, 4>& measure, const BinCount& pooled,
                           const std::vector<Real>& pooled_measure);

    // The effect size of a table of `rows` rows (the cells of an entry) and `classes`
    // columns (what the receiver does with a unit of light that lands in the sub-cell), stored
    // by row: phi^2 = chi-square / T = sum_{s,k} (N_sk - R_s C_k / T)^2 / (R_s C_k), R and C
    // the row and column sums, T the total. `lines`: the table counts lines (the permutation
    // expectation (R - 1)(C - 1) / (T - 1) of the chi-square over T, R and C the rows and columns
    // that hold lines, is taken off, and *noise gets the standard deviation sqrt(2 (R - 1)
    // (C - 1)) / T of the estimate under no dependence); otherwise the table is exact (shares of
    // the measure: nothing taken off, *noise 0). Not clipped. 0 for an empty table.
    Real table_effect(const std::vector<Real>& table, int rows, int classes, bool lines, Real* noise);

    // The ray share needed at an out-entry (5.2): with A = n_eff u2 s2 (the field share's
    // relative bias squared, u2 s2, over the noise of the beam's lines, 1 / n_eff; 0 where u2
    // or s2 is not positive) and C = s2 (the ray form's own noise in the same unit): r = 0 when
    // A <= 1, else 1 - f with f the larger root of f^2 A + (1 - f)^2 C = 1, f = (C + sqrt(A + C
    // - A C)) / (A + C), or C / (A + C) where the root is not real.
    Real needed_share(const BeamStat& beam, Real receiver_spread);

    // The ray share of a line leaving through an out-entry. `field_law`: the line took a
    // field-law line in the cell it leaves; `beam`: the beam's lines in that out-entry (read
    // by NEEDED only; null: no beam, r = 0 after a field-law event); `receiver_spread`: the
    // receiver's unevenness s2 inside the entry. An exit with no field-law event has r = 1 in
    // every setting.
    Real ray_share(ShareSetting setting, bool field_law, const BeamStat* beam, Real receiver_spread);

    // The ray share of the builder's lines by cell, out-entry and in-face of the line (the index
    // out * slots[cell] + in_face of the cell's dense table; a cell the builder did not make has
    // none and `none`: ray_share with no beam).
    struct ShareTable {
        Real none = 0.0;
        std::vector<int> slots;
        std::vector<std::vector<Real>> r;
        Real at(int cell, int out, int in_face) const {
            const std::vector<Real>& v = r[static_cast<std::size_t>(cell)];
            return v.empty() ? none
                             : v[static_cast<std::size_t>(out) *
                                     static_cast<std::size_t>(slots[static_cast<std::size_t>(cell)]) +
                                 static_cast<std::size_t>(in_face)];
        }
    };

    // The median lines of a piece: the s and the t that halve its measure.
    Vec2 piece_medians(const ConvexSet& polygons);
    // The area of a polygon in the quarter (pu + 2 pv, as in SubShares) of a piece cut at
    // `median`.
    Real quarter_area(const Polygon& polygon, Vec2 median, int quarter);

    // The sub-cell of a line in an entry of a cell: the halves of the entry's piece (by the
    // measure of its polygons in the face's coordinates) and of its direction square; and the
    // grids of the pieces.
    class SubCells {
    public:
        // The geometry and the entries must outlive this.
        SubCells(const CellGeometry& geometry, const CellEntries& entries);
        // The sub-cell (0 to SUB_CELLS - 1) of the face point st and the direction w (the
        // cell's frame) in the out-entry `entry` (out) or the in-entry (not out).
        int of(bool out, int entry, Vec2 st, Vec3 w) const;
        // The quarter (du + 2 dv) of the entry's direction square that holds the direction w.
        int direction_quarter(bool out, int entry, Vec3 w) const;
        // The shares of the entry's measure its sub-cells hold.
        SubShares measure(bool out, int entry) const;
        // The entry's piece (its number in the cell's own order).
        int piece_of(bool out, int entry) const;
        // The grid of `piece` with `side` cells a side, made on first use and kept: a piece's
        // grids are asked by one thread at a time (the thread that has the piece).
        const PieceGrid& grid(int piece, int side) const;
        // The piece's medians (the s and the t that halve its measure) and its four position quarters' shares.
        Vec2 median(int piece) const { return median_[static_cast<std::size_t>(piece)]; }
        const std::array<Real, 4>& quarters(int piece) const { return quarter_[static_cast<std::size_t>(piece)]; }

    private:
        const CellGeometry* geometry_;
        const CellEntries* entries_;
        // By piece: the s and the t that halve its measure, and the four quarters' shares.
        std::vector<Vec2> median_;
        std::vector<std::array<Real, 4>> quarter_;
        // By piece, by side: its grid.
        mutable std::vector<std::vector<std::unique_ptr<PieceGrid>>> grids_;
    };

}  // namespace bolt
