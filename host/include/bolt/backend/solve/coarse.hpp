// The coarse level of the two-level iteration on unified cells (docs/implementation.md
// 6.1, 6.4): one unknown for every block of out position pieces, R sums an out-entry's
// value into its block, P gives each entry of a block the share of the block's measure
// that is its own (R P = I); and one unknown for every private set of a cell (the private
// unknowns belong to their cell's coarse space), R summing the set's unknowns and P giving
// each the share 1/count (R P = I). Made once with the operators: the coarse rows R T,
// T = F X (X puts H u on the in-entries and the private values through), made block by
// block as (R F) X, and A_c = I - (R T) P, factored dense, a channel.
//
// A block whose rows cannot be read (APPLY) has no row to sum. The rule (6.4): its
// contribution to A_c is made once by applying the cell's APPLY blocks to the columns of
// X P (one application of all APPLY blocks a coarse unknown), and its contribution to
// R T d at each correction by applying them to X d (one application a correction).
#pragma once

#include <future>
#include <memory>
#include <vector>

#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt {

    // One unknown a face part: the block size when no power of two keeps the factor's
    // count below eight applications of T.
    constexpr int COARSE_FACE = 0;

    // The coarse block of each piece of the scene's faces for the block size b, and the
    // number of blocks (b = 1: the piece itself; COARSE_FACE: the pieces of one part of
    // a face; else the pieces of one part of a face whose grid cells lie in one b x b
    // block).
    std::vector<int> coarse_blocks(const AssembledScene& scene, int b, int* blocks);

    // The block size by the counts (6.1): the smallest power of two b for which the
    // factorisation's count n_c^3 / 3 (a channel; n_c the blocks and the private sets) is not above eight applications
    // of T
    // (`apply_values`, the values one application touches); COARSE_FACE if none.
    int coarse_block_size(const AssembledScene& scene, Real apply_values, int* unknowns);

    class CoarseLevel {
    public:
        // Throws std::runtime_error when A_c is singular. `ops`, `scene` and `transport`
        // must outlive the object.
        // With a relation (relation.hpp) the operator is the loop's own T = F X with G in
        // F: the rows of the chosen cells' KEPT blocks are left out of R F and G's rows
        // are summed into the blocks of their out-entries (the relation must outlive
        // the object).
        // With `factored` false only the level's rows are made (R T, the groups, the shares before the
        // dark set): a level to be factored for a dark set by the constructor below.
        CoarseLevel(const Operators& ops, const AssembledScene& scene, const Transport& transport, int b,
                    const EntryRelation* relation = nullptr, const std::vector<char>* dark = nullptr,
                    bool factored = true, std::shared_future<void> transport_ready = {});
        // The rows of `rows` (shared, not made again) with the shares, A_c and its factors of the
        // dark set `dark`: the level the first constructor makes with this dark set, bit for bit.
        CoarseLevel(const CoarseLevel& rows, const std::vector<char>* dark);

        // u += P A_c^-1 (R T d), d the last plain round's change (by unknown).
        void correct(const std::vector<Colour>& d, std::vector<Colour>& u) const;

        int unknowns() const { return nc_; }
        // Counts of values touched, a channel: the set-up's products (without the
        // factorisation and the APPLY passes) and one correction (without the APPLY
        // pass); and the APPLY passes of the set-up.
        OpCount build_count() const { return build_count_; }
        OpCount correction_count() const { return correction_count_; }
        // The values of the coarse rows R T it holds (the factors of A_c are n_c^2 a channel).
        long row_values() const { return static_cast<long>(rows_->rt.size()); }
        long apply_passes() const { return apply_passes_; }
        bool has_apply() const { return has_apply_; }

        // The GPU solve's view of the level (backend/solve/gpu_bridge.cpp): the rows R T, the
        // groups with their shares, and the factored A_c solved in place a channel.
        const SparseRows& rt_rows() const { return rows_->RT; }
        const std::vector<Colour>& rt_values() const { return rows_->rt; }
        const std::vector<std::vector<int>>& groups() const { return rows_->entries; }
        const std::vector<Real>& shares() const { return share_of_entry_; }
        void solve_channel(int ch, std::vector<Real>& b) const;
        // The factors of A_c (row-major LU with partial pivoting, the pivot row of each step), a channel.
        const std::vector<Real>& lu(int ch) const { return lu_[ch]; }
        const std::vector<int>& pivots(int ch) const { return pivot_[ch]; }

        // The same rows (another level made from them by the second constructor shares them).
        bool same_rows(const CoarseLevel& other) const { return rows_ == other.rows_; }
        // Made once a level: no two levels alive at once have the same serial.
        unsigned long serial() const { return serial_; }
        // The same of the rows (shared by the levels made from one level's rows).
        unsigned long rows_serial() const { return rows_->serial; }

    private:
        // What the level is made of whatever the dark set: by global unknown its coarse unknown
        // (-1 for an in-entry); by coarse unknown its out-entries (a block's) or private unknowns
        // (a private set's) and the share of the block's measure, or 1/count, each holds; R T
        // (rows coarse unknowns, columns unknowns) with its values as Colours beside RT.cols.
        struct Rows {
            unsigned long serial = 0;
            std::vector<int> block_of_entry;
            std::vector<Real> share;
            std::vector<std::vector<int>> entries;
            SparseRows RT;
            std::vector<Colour> rt;
        };
        // The shares restricted to the dark set, A_c and its factors.
        void factor_for(const std::vector<char>* dark);

        const Operators& ops_;
        const EntryRelation* relation_ = nullptr;
        const AssembledScene& scene_;
        const Transport& transport_;
        int nc_ = 0;
        bool has_apply_ = false;
        OpCount build_count_ = 0, correction_count_ = 0;
        long apply_passes_ = 0;
        unsigned long serial_ = 0;
        std::shared_ptr<const Rows> rows_;
        // The shares of this level's dark set, by global unknown.
        std::vector<Real> share_of_entry_;
        std::vector<Real> lu_[3];
        std::vector<int> pivot_[3];
    };

}  // namespace bolt
