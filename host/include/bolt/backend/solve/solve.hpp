// The solve of the field on unified cells (docs/implementation.md 6, 6.1, 6.4):
//
//     u = T u + b,   T = F X,   b = S + F laid_in
//
// by unknown (the assembly's numbering): u holds the flux each out-entry sends on and
// each private unknown's value; X puts H u (the hand-over and the empty space's table)
// on the in-entries and lets the private values through; F is the cells' operators
// (operators.hpp). S is the lamp side's: the light that left the cell of its first
// meeting of a surface, on that cell's out-entries (and private unknowns); laid_in is
// the flux the lamp side laid on the in-entries of cells with no ray part.
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/solve/coarse.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {

    namespace gpu {
        struct Context;
    }

    // The coarse level of a solve: by the rule of the counts (6.1), none (the plain
    // iteration: the reference), one unknown a face part, or the block size b (a power
    // of two, b x b grid cells of a face part an unknown).
    constexpr int COARSE_BY_COUNTS = -1, COARSE_NONE = -2;

    // What solve() makes from the operators' structure alone (the transport, the coarse level's rows,
    // the compressed basis) and from a dark set (the coarse level's factors), and the first solve's
    // right-hand side, kept between the solves of one frame (opaque: solve.cpp). A solve given a
    // cache of other operators, scene or relation makes it again; the results are the same bit for
    // bit with a cache and without one.
    struct SolveCache;
    std::shared_ptr<SolveCache> make_solve_cache();

    // Check the retained solution of a measured repeat against sample one, before
    // the reader's differences (d_pos, d_dir). Reports mismatches and throws.
    void check_repeated_solution(const FieldSolution& first, const FieldSolution& repeated);

    struct SolveOptions {
        // The most plain rounds: reaching it unconverged throws std::runtime_error. A
        // count the caller gives; 0 is refused.
        int max_rounds = 0;
        // COARSE_BY_COUNTS, COARSE_NONE, COARSE_FACE (0) or a power of two.
        int coarse_block = COARSE_BY_COUNTS;
        // The structurally dark unknowns (dark.hpp) of the scene as a first solve found them, by
        // unknown: given, they are used and not made again. A solve whose right-hand side holds a
        // numerical correction (a light the operators' sources do not hold, on any unknown) would
        // find every unknown the correction reaches lit; darkness is a property of the operators
        // and the sources.
        const std::vector<char>* dark = nullptr;
        // The start of the iteration (by unknown, N places; null: u = b): a corrected solve starts from
        // the solution it corrects, not from its right-hand side.
        const std::vector<Colour>* initial = nullptr;
        // The sum of what the correction laid in this solve's sources (S and laid_in together, a
        // channel each): the ledger books it as `correction`, apart from S and laid_in.
        Colour correction{};
        // The incident light of the lamp's rows by unknown (null: none; LampSide::incident), copied into
        // the solution and handed to the callbacks that take it. It never holds a correction's source.
        const std::vector<Colour>* incident = nullptr;
        // Optional observation metadata. Never added to the solve's RHS.
        const std::vector<char>* flight_local = nullptr;
        const std::vector<Colour>* first_boundary = nullptr;
        const std::vector<Colour>*after_first = nullptr, *emit = nullptr, *lamp_exit = nullptr;
        const std::vector<Colour>*first_out_delta = nullptr, *first_in_delta = nullptr;
        // The sources WITHOUT a correction (S and laid_in as the lamp end made them; null: this solve's
        // own). A corrected solve gives them: the right-hand side the cells' callbacks are handed after
        // the solve is made from these, so that no cell reads a correction's source as light its lines
        // laid (the field's arrival already holds the correction, once).
        const std::vector<Colour>* uncorrected_S = nullptr;
        const std::vector<Colour>* uncorrected_laid_in = nullptr;
        // Iterate on equivalent response classes (sparse transport only).
        // The full residual replaces the coarse correction as the acceptance test.
        bool compressed = false;
        // The cache of the frame's solves (null: none, each solve makes what it needs); copies of
        // the options share it.
        std::shared_ptr<SolveCache> cache;
        // Host consumer of an already solved raw iterate, including IN entries.
        const std::vector<Colour>* supplied_field = nullptr;
        // The device context whose solver made `supplied_field` (gpu_bridge.hpp): with it a supplied field is
        // finished from the solver's own operators by the post alone (backend/solve/hand/, BOLT_HAND_POST=1).
        std::shared_ptr<gpu::Context> resident;
    };

    // The plain round is u' = T u + b; the stop reads its own change in the sum of |u'|
    // (the worst channel), numerics().solve_stop, before the correction. The coarse
    // correction (6.1) u <- u' + P A_c^-1 R T (u' - u) follows when there is a coarse
    // level. BEFORE_SOLVE callbacks of the cells run once before the loop (given their
    // right-hand sides), AFTER_SOLVE once after it (given what they declared); their
    // products are stored by cell and name, and a product a callback declared and did
    // not make throws std::runtime_error. Callbacks run serially in cell and name order
    // by default. If every BEFORE_SOLVE item is independent, this phase may overlap
    // the GPU loop and is joined before AFTER_SOLVE, including for product checks.
    // If every AFTER_SOLVE item is independent, cells may run in parallel
    // with items still in name order. `S` and `laid_in` are by unknown (`laid_in` may be empty: none): S is
    // zero on the in-entries and laid_in on the out-entries and private unknowns (else
    // std::invalid_argument). Returns u, xu = H u, in_field = xu + laid_in + relation IN
    // deposits, the ledger, the counts; d_pos and d_dir are left empty.
    //
    // `relation` (relation.hpp; absent: today's solve, bit for bit): the unmixed light of
    // the cells it chooses goes by lines and lands as field where the lines first take a
    // field-law line, so the round is u' = T u + b with T = F X, F holding the cells'
    // other blocks and G: those cells' KEPT blocks are not applied and G x_in is added.
    // The iterate's IN slots hold G's deposits before response; X adds them to H u
    // on IN (docs/field_in.md). The returned u is zero there.
    // The coarse level is built from the same T (the rows of the skipped blocks left out
    // of R F, G's rows summed into the blocks of their out-entries), so the plain and the
    // two-level iteration solve one equation. The ledger takes the light G sends by
    // lines and does not land (its `lost`) as its own line, lost_by_lines.
    FieldSolution solve(const std::vector<UnifiedCell>& cells, const Operators& ops, const AssembledScene& scene,
                        const std::vector<Colour>& S, const std::vector<Colour>& laid_in, const SolveOptions& options,
                        const EntryRelation* relation = nullptr);

    // Restore the formula cells' support on freshly bound cells, using the dark
    // mask of a recorded solution. Only callbacks taking DARK alone are replayable.
    void restore_read_support(const std::vector<UnifiedCell>& cells, const Operators& ops, const EntryNumbering& num,
                              FieldSolution& solution);

}  // namespace bolt
