// The deferred correction of the field (docs/implementation.md 6, formulation 9.2's first-moment
// form), once after the first solve: a cell may give, as named products of its AFTER_SOLVE
// callback, a correction to the field its solved light implies,
//   `correction_private`  by private unknown of its first private set,
//   `correction_out`      by out-entry (the cell's own numbering),
// which the frame adds to the sources (S) of the ORIGINAL right-hand side and solves again:
// the fixed point of  u = T u + S + c(u)  by `order` corrections (order solves added; the
// cells' callbacks run at each, so the last solve's products are made from the corrected
// light). A cell that gives neither is not touched; nothing in backend/solve changes.
#pragma once

#include <vector>

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/frame/solve_stage_times.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    class EntryRelation;
    struct DepositPlan;

    namespace product {
        constexpr const char* CORRECTION_PRIVATE = "correction_private";
        constexpr const char* CORRECTION_OUT = "correction_out";
        // A chosen cell returning a nonempty CORRECTION_OUT must give both
        // companions by exit. The full correction is KEPT IN -> OUT + PRIVATE
        // -> OUT + OTHER. Only the last two remain after line substitution.
        constexpr const char* CORRECTION_OUT_PRIVATE = "correction_out_private";
        constexpr const char* CORRECTION_OUT_OTHER = "correction_out_other";
    }  // namespace product

    // Optional replay diagnostic. Snapshot before the accept/reject branch.
    struct CorrectionProbe {
        std::vector<Colour> u, xu, in_field, source, laid;
    };

    // The solution after `order` corrections from `first` (the solve with the source S and the
    // light laid in `laid_in`); `cost` gets the row of the added solves.
    FieldSolution corrected_solution(const std::vector<UnifiedCell>& cells, const Operators& ops,
                                     const AssembledScene& scene, const std::vector<Colour>& S,
                                     const std::vector<Colour>& laid_in, const SolveOptions& options,
                                     const EntryRelation* relation, FieldSolution first, int order, StageCost* cost,
                                     OutSlopes* accepted_slopes = nullptr, SolveStageTimes* times = nullptr,
                                     DepositPlan* plan = nullptr, CorrectionProbe* probe = nullptr);

}  // namespace bolt
