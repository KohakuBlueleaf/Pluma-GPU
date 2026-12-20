// The response of a surface point as the triangle kind's own law gives it (private to
// frontend/formula): a measure over the leaving directions made of BRANCHES, a finite set of
// weighted lines whose direction does not depend on the law's numbers (a mirror's reflection, a
// smooth interface's two lines, the straight pass of a hole or of a blended surface), and a part
// WITH A DENSITY (a diffuse term, a rough lobe, scattering through a frosted interface), whose
// lines are drawn by the law's numbers. This is the decomposition of the measure itself: a
// line of the event is a branch when two different numbers give it the same direction.
#pragma once

#include <vector>

#include "bolt/frontend/common/lobe_budget.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace detail {

        // The shift of the law's lattices: a fixed irrational part of a cell, regular. The kind's own
        // invariance test draws the response again with its complement.
        constexpr Vec2 NUMBER_SHIFT{0.6180339887498949, 0.4142135623730951};

        using LawLine = WideTerm;

        struct LawSplit {
            // The indices (of the ray part's `line`) of the branches, and of the density part
            // (which always holds the field-law line, the index `lines`).
            std::vector<int> branches, density;
        };

        // The split of the event with `lines` ray lines. `drawn`, when given, takes the number
        // of the law's lines drawn (calls of the ray part's `line`) added to it.
        LawSplit split_law(const RayPart& rays, const Handle& handle, int lines, long* drawn = nullptr);

        // The density lines of the split BY SCALE (formulation 9.1): the bits (by the line's
        // index) of those whose lobe is NARROWER than a direction square, in PROJECTED solid angle
        // (the square's own measure is pi / K^2): Omega c < pi / K^2, with Omega the reciprocal of
        // the MEAN density over the regular lattice x lattice of the line's numbers (the draws are
        // distributed by the density, so the mean density is the integral of its square: the solid
        // angle the lobe's mass spreads over, which every draw of the lattice contributes to and no
        // peak between two lattice points is missed) and c the density-weighted mean of the cosine
        // of the draws' directions with `axis`, the unit normal of the side the squares are of (a
        // zero axis: c = 1). The law's own numbers: no length and no tuned number. The rest are
        // wide: the field holds them.
        std::uint32_t narrow_lines(const RayPart& rays, const Handle& handle, const LawSplit& split, int lattice, int K,
                                   Vec3 axis, long* drawn = nullptr);

        // The numbers of the k-th draw of the regular lattice shifted by `shift` (each in [0, 1)).
        Vec2 lattice_numbers(int k, int lattice, Vec2 shift);

        // The response toward the leaving directions: the branches (each once) and the density
        // part's regular lattice of the law's numbers, lattice x lattice draws, each weighed by
        // 1 / lattice^2 (so the sum of the weights toward a set of directions is the response's
        // mass there). Lines of weight 0 are left out.
        // `density` is the WIDE density part (the field's) and `narrow` the draws of the narrow
        // lines (carried by lines): with `narrow` = 0 every density line is wide.
        //
        // THE BUDGETS. A density lobe whose law gives a flux budget A per channel (LobeBudgetFn) is
        // stored with the budget as its total: the lattice's draws estimate only the lobe's
        // conditional DIRECTION distribution, and the stored weight of draw k is A v_k / sum_j v_j (v
        // the law's weight of the draw before a dropped draw is zeroed), the same definition whether
        // the raw estimate is above or below the budget. A lobe with a budget and no draw with
        // weight (a zero denominator) books its budget as the material's quadrature LOSS: nothing is
        // put on a direction. A lobe the law gives no budget for (`all_known` false) keeps the old
        // estimate (each draw's weight over lattice^2). Three accounts, apart: `excess` and
        // `shortfall`, the raw estimate's mean over the lattice against the budget (a diagnostic of
        // the quadrature, both signs, per channel summed over the lobes: not light); `loss`, the
        // budget no draw could carry; and what is not budget is the absorbed flux, 1 minus the
        // branches and the budgets.
        // One lobe's accounts (a channel each): its budget, the mean of the draws' raw weights, the total
        // stored, the flux the law drops, the budget no draw carried.
        // `reference`: the law's integral of the lobe by the fine quadrature (`bfine`), where the callback made one
        // for this arrival (`has_reference`).
        struct LobeReport {
            int line = -1;
            Colour budget{}, raw_mean{}, stored{}, dropped{}, loss{};
            Colour reference{};
            bool has_reference = false;
        };
        // The fine reference's size (the program's key `bfine`) for the calling thread's next responses: 0 none.
        void set_fine_reference(int points);
        struct Response {
            std::vector<LawLine> branches, density, narrow;
            // Slot count before zero weights are removed from branches.
            int branch_slots = 0;
            std::vector<LobeReport> lobes;
            // The budgets of the known lobes and the weights of the branches, summed (a channel each),
            // the quadrature loss, the excess and the shortfall of the raw estimates, the flux the law
            // drops itself (draws on the other side of the geometric surface: absorbed); false when some
            // density lobe has no budget.
            Colour budget{}, branch_sum{}, loss{}, excess{}, shortfall{}, dropped{};
            bool all_known = true;
        };
        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice, long* drawn = nullptr,
                         std::uint32_t narrow = 0, const LobeBudgetFn* lobe = nullptr);

        // Scratch owned by a single walk thread. Reuse the buffers, never the
        // accumulated weights, between answers.
        struct LatticeScratch {
            std::vector<Vec2> numbers;
            std::vector<Colour> raw, stored;
        };
        struct WalkResponse {
            LawSplit split;
            std::vector<LineDraw> draws;
            LatticeScratch lattice;
            std::vector<LawLine> density;
        };
        inline LineDraw law_draw(const RayPart& rays, const RayWalk* direct, const Handle& h, int i, Vec2 u) {
            return direct && direct->line ? direct->line(h, i, u) : rays.line(h, i, u);
        }
        void split_into(const RayPart& rays, const Handle& handle, int lines, LawSplit& split, long* drawn = nullptr,
                        const RayWalk* direct = nullptr);

        // The k-th draw of the lattice of the lobe `line` of the event, shifted by `shift`, with the
        // weight it is STORED with (the budget's share above, or the old estimate's 1 / lattice^2
        // share): what the cell sends for a narrow lobe, the same total as the table saw whatever the
        // shift (a different shift changes the direction distribution only).
        LineDraw lattice_line(const RayPart& rays, const LobeBudgetFn* lobe, const Handle& handle, int line,
                              int lattice, Vec2 shift, int k, const LobeLatticeFn* joint = nullptr,
                              LatticeScratch* scratch = nullptr, const RayWalk* direct = nullptr);

        // The same response with the split by scale decided from its own draws (no draw twice):
        // the lines of the response are classed by `narrow_lines`' rule and `*narrow` takes the
        // bits. The draws, and so the response, are those of `respond` after `narrow_lines`.
        // `narrow_weights` false: the narrow lobes' stored weights and accounts are not made (`narrow` and the
        // narrow lobes' budgets stay empty; every other field is the same), for a caller that reads neither.
        Response respond_by_scale(const RayPart& rays, const Handle& handle, int lines, int lattice, int K, Vec3 axis,
                                  long* drawn, std::uint32_t* narrow, int* narrow_count,
                                  const LobeBudgetFn* lobe = nullptr, const Vec2* shift = nullptr,
                                  const LobeLatticeFn* joint = nullptr, WalkResponse* walk = nullptr,
                                  const RayWalk* direct = nullptr, bool narrow_weights = true);

        // The sum of the stored weights of a response, a channel each (branches, wide and narrow
        // density): what the cell represents of an arrival before the directions are placed on states.
        Colour stored_total(const Response& response);

    }  // namespace detail

}  // namespace bolt
