// The cell in its mathematical form (docs/implementation.md 5.5): a kind of cell whose
// operator is COMPUTED BY THE DOCUMENT'S FORMULA, (MATFORM) and (SRC) of the formulation,
// for the content of the triangle kind (every material below), by states that carry the light.
//
// The kind is made over the line-built triangle cell of the same region (frontend/triangles):
// it takes that cell whole (its geometry, its ray part, its abilities, its source's ray form)
// and gives the field part beside it through `callbacks.express`:
//   states    the in-entries and out-entries of the assembly, and the PATCHES: connected
//             pieces of the content's surface, one side, cut by the cell's own lattice
//             (the planes of its faces' piece grids carried through the region; a surface
//             lying in a face is cut by that face's pieces). A Lambert patch's light is
//             uniform in direction, so its unknown is ONE number, its flux (a colour each);
//   tables    tau (TAU): S_x, S_z, E_x, E_z from ONE set of lines made on the in-entries only,
//             each carried through the whole cell, every gap in free space one segment counted
//             for both its ends; every column sums to 1 (the sink: what ends on the back of a
//             one-sided surface), the table is exactly reciprocal in its own measure nu_hat;
//   operator  (EXT-SYS) as the contract's private unknowns: in -> private rho S_x, private ->
//             private rho S_z, private -> out E_z, in -> out E_x; nothing multiplied out;
//   rays      the triangle kind's, with an event whose response has a density writing that part as
//             a row (light: the line's light split among the patches by the overlap of its
//             footprint, or all to the patch hit, with the incident light recorded beside it by
//             Receiver::add_incident; radiance: the reconstruction's row on `arrival_field`, a
//             post-process of the patch means, not the light row's transpose) and its branches
//             kept as lines; and `leaving`, the cell's FIELD IN, RAYS OUT: the lines of a private
//             state's own measure (a patch lying in a face leaves at once through its face);
//   products  after the solve: `arrival_field`, the WHOLE arrival at a patch: the field's and the
//             incident light recorded where the light was laid (nothing is divided by the albedo;
//             an emission is never incident), over the patch's measure (its AREA, the weight's
//             integral only under deposit=weights); `leaving_landed`, the light laid on a side of
//             squares' leaving states (the right-hand side AND the relation's landing) as radiance;
//             `neighbours`, the slopes and the correction.
// Every surface material of the triangle kind is taken (diffuse, textured, metallic-roughness,
// mirror, the dielectrics, opacity, the clear coat, shading normals, emitters): the material's
// matrix is made from the triangle kind's own law at the lines' crossings. A region filled by a
// medium is taken by (VOL) of 9.5 (boxes as states, the flights between two states along a line in
// closed form, the passage as the branch); only an emitting medium is refused.
#pragma once

#include "bolt/frontend/formula/formula_constants.hpp"
#include "bolt/frontend/common/event_place.hpp"
#include "bolt/frontend/common/lobe_kernel.hpp"
#include "bolt/frontend/common/lobe_budget.hpp"

#include <memory>
#include <string>
#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The lattice of the tables' regular lines: l_p x l_p positions on a piece or a patch of
    // average shape and l_d x l_d directions in each direction square (the builder's counts of
    // build_field.hpp, with the same meaning).
    struct FormulaCounts {
        int l_p = FieldBuildCounts{}.l_p;
        int l_d = FieldBuildCounts{}.l_d;
        // The law's numbers: a regular lattice l_u x l_u of them over which the density part of
        // a surface's response is drawn where the material's matrix is made and where a line that
        // meets a surface writes its row.
        int l_u = 4;
        // The kind's surface emitters are regular PENCILS (a source is regular pencils wherever it
        // can declare them): each emitting triangle piece of the cell carries `emitter_points` x
        // `emitter_points` points (the centres of the p^2 congruent triangles of its edge
        // subdivision), each a HEMISPHERE pencil about the piece's normal with the cosine law (a
        // Lambert point: radiant intensity L a cos, a the area the point stands for), its raster
        // covering the whole hemisphere to the horizon. 0 points: no pencil (the emitters' lines).
        int emitter_points = 4;
        // This is the least count: the back end sets the count of a piece from the blocker its
        // own pilot raster sees (backend/lamp/emitter_points.hpp), the piece keeping a generator of
        // its points (`Source::emitter_groups`).
        // The first-moment correction (formulation 9.2, 5.5): 0 none (the first-order kind: one
        // number an element, kept to compare), else the cell keeps the first moments of its tables
        // and gives the correction as sources (named products `correction_private` and
        // `correction_out`) for the frame to solve again `order` times (the frame's own count, the
        // same key of the programs); its arrival products then hold the correction.
        int order = 0;
        // The wide density part is read and written through the bilinear tent over the squares
        // (5.5 I); false: one square a direction (the first-order read, to compare).
        bool direction_tent = true;
        // Where the light a line carries is put on the patches of a uniform side (the programs' key
        // `deposit=`): the tables are made with the patches' INDICATOR functions and balanced to
        // their AREAS, so the unknown of a patch is its mean and a line's light belongs to the patch
        // it covers.
        //   HIT        the line's whole light goes to the patch it hits.
        //   FOOTPRINT  (the default) a line with a beam (Line::beam_u, beam_v) is split among the
        //              patches of the same connected surface, side and material by the OVERLAP AREA
        //              of its footprint (the beam's parallelogram at the hit, projected along the
        //              line onto the surface) with each; the part that falls on no such patch stays
        //              with the hit patch; a line with no beam is HIT. The measure stays the area.
        //   WEIGHTS    the reconstruction's weights and their integral as the measure: a SECOND basis
        //              (the weights' functions against the tables' indicators), kept only as a
        //              comparison value.
        enum class Deposit { HIT, FOOTPRINT, WEIGHTS };
        Deposit deposit = Deposit::FOOTPRINT;
        // The cell prints the measurement of its tables as it hands them out (the program's key
        // `breport`): by class of element the row sum over the measure, the geometric furnace, the
        // two directions' gap and the refused part.
        bool report = false;
        // The most sweeps of the balance of the tables (the program's key `bsweeps`): the damped
        // symmetric scaling of the edge weights, stopped earlier by the residual's decrease
        // (formula_constants.hpp says what the default is and what it controls).
        int balance_sweeps = formula_constants::BALANCE_SWEEPS_DEFAULT;
        // The size of the fine quadrature of the law's integral that the accounts of `report` print beside each
        // lobe's budget (the program's key `bfine`: points along the polar angle; 0 none): made for a few arrivals
        // of each material and lobe, slow.
        int fine_reference = 0;
        // The cell gives the certificate of a diffuse surface point (Ability::DIFFUSE_SURFACE_POINT, the program's
        // key `certify`): 1 sets the flag and the callback where the cell is made with an `EventPlaceFn`, 0 leaves
        // both unset, the cell as it was.
        bool certify = true;
    };

    // Why the formula kind does not take this region's content ("" when it does): only a
    // medium that emits (9.5 gives the scattering and the passage, not an emission). `pieces`
    // are the region's pieces (ownership) in the world; `medium` the region's medium or null.
    std::string formula_refusal(const Scene& scene, const std::vector<Piece>& pieces, const Medium* medium);

    // The formula cell of a region: `lines` is the line-built cell of the same region (the
    // triangle kind's `unified_cell()`), `pieces` the pieces it owns in the world, `scene` the
    // scene they belong to. The cell keeps everything of `lines` and gives its field part
    // by `callbacks.express`, its source's field form by `callbacks.express_source` (when it
    // has an emitter) and its products by a callback after the solve. Throws
    // std::invalid_argument for a count below 1 or content the kind refuses (`formula_refusal`).
    // `medium`, when a homogeneous medium fills the region (its entry of `scene.media`): `lines`
    // must then be the triangle kind's cell made WITHOUT the medium (the surfaces only); the
    // cell adds the medium by (VOL) (formulation 9.5). `name` is the region's name, which the
    // cell says when it declares a balance with no solution or refuses a table that is not finite.
    // `lobe_kernel`, when given, is the law's own response of one of an event's lines toward a direction: the
    // cell's `line_kernel` answers the NARROW lobes' slots with it and its `kernel` is the response of the rest (the
    // base's field-law term and every WIDE lobe), so that `kernel` + the slots is the law's whole continuous response;
    // without it a wide lobe has no response to give and the kernel is the base's.
    UnifiedCell formula_cell(UnifiedCell lines, std::shared_ptr<const Scene> scene, const std::vector<Piece>& pieces,
                             const FormulaCounts& counts, const Medium* medium = nullptr, const std::string& name = "",
                             LobeBudgetFn lobe = {}, EventPlaceFn place = {}, EventStartFn start = {},
                             LobeKernelFn lobe_kernel = {}, LobeLatticeFn lattice = {});

    // What the formula cells have computed so far in this process (the cost table's builder row
    // has their lines, segments and counts as the parts say them, `FieldPart::made`): their regular lines (each carried
    // through the whole cell: its crossings of the content), the segments (gaps in free space) they made, the lines'
    // ends that no state holds, the tables' non-zeros, the values stored, the seconds the cells
    // took, and the largest and the summed relative difference of the quadrature's measure
    // nu_hat from the entries' own measure (the quadrature's error).
    // The ledger's sums and ratios add the numbers of the cells (a few hundred terms) and are printed.
    using LedgerReal = Real;
    struct FormulaLedger {
        long cells = 0;
        long patches = 0, fragments = 0;
        long lines = 0, crossings = 0, segments = 0, unplaced = 0;
        // The arrivals the law was asked about, the law's leaving lines no square holds, the
        // non-zeros of the material's matrix B.
        long arrivals = 0, law_lost = 0, matrix_values = 0;
        long sx_values = 0, sz_values = 0, ex_values = 0, ez_values = 0;
        long stored_values = 0;
        // The first moments kept (the components of the four tables) and the largest energy
        // residual of the moments: |sum of an element's moments| over the sum of their absolute
        // values (rounding).
        long moment_values = 0;
        // The response's mass by part (branches, wide density, narrow density).
        LedgerReal mass_branches = 0.0, mass_wide = 0.0, mass_narrow = 0.0;
        // The balance of the tables: the most sweeps a cell took, the largest relative residual of
        // a row against its exact measure before and after, the factors' range and the elements with
        // no line (entries, patch states).
        int balance_sweeps = 0;
        LedgerReal balance_weighted = 0.0;
        LedgerReal balance_before = 0.0, balance_after = 0.0, balance_min = 1.0, balance_max = 1.0;
        long balance_unscaled_entries = 0, balance_unscaled_states = 0;
        // The mass the rows of the kept candidates do not match (absolute, summed over the cells) and
        // the cells whose sweeps did not decrease the residual (the candidates of least loss stand).
        LedgerReal balance_unmatched = 0.0;
        // The seconds of the cells' AFTER-solve `arrival` callback (the slopes of the patches, the correction's
        // arrivals): the sum over the cells and the longest of one cell, and how many ran. The back end times a stage,
        // not a cell's callback inside it: a callback that does not return looks like the solve that does not.
        Real arrival_seconds = 0.0, arrival_worst_seconds = 0.0;
        long arrival_callbacks = 0;
        long balance_no_solution = 0;
        // The cells by the reason their balance's sweeps ended (formula_tau.hpp, `balance_stop`):
        // within rounding, settled (a sweep moved no factor by more than the solve's own stop: the
        // rest is the residual), flat (the residual no longer changes while the sweeps double); the
        // cells whose residual did not decrease are `balance_no_solution`.
        long balance_rounded = 0, balance_settled = 0, balance_flat = 0, balance_limit = 0;
        // THE QUADRATURE LOSS the tables hand out beside the sink (formula_tau.hpp): the refused
        // part of the two directions' estimates, summed in measure over the cells, the measure the
        // elements have, the largest share of one element's measure, and the components of the
        // support graph (those that kept the raw table, those proven to have no exact scaling).
        LedgerReal quad_loss = 0.0, quad_measure = 0.0, quad_loss_worst = 0.0;
        long balance_components = 0, balance_components_raw = 0, balance_components_unequal = 0;
        // THE MATERIAL'S THREE ACCOUNTS (formula_law.hpp), summed over the cells: the arrival weight
        // of the arrivals whose lobes all have budgets, the lattice's excess and shortfall against the
        // budgets (a diagnostic, not light), the quadrature loss, the worst column of B_x and B_z, the
        // largest sum of branches and budgets of an arrival and the largest MIXED share of an in-entry
        // (the wide share the cell hands over, for the entry relation's `kept` to be added to).
        LedgerReal material_weight = 0.0, material_excess = 0.0, material_shortfall = 0.0, material_loss = 0.0;
        LedgerReal b_x_worst = 0.0, b_z_worst = 0.0, response_top = 0.0, in_mixed_worst = 0.0;
        // The fragments of a surface lying in a face that were dropped for being a sliver of the
        // piece's area (rounding of the clip, no measure to carry: no state is made of them).
        long dropped_slivers = 0;
        // The patch states no in-entry line reached, which made lines of their own.
        long unreached_states = 0;
        LedgerReal moment_residual = 0.0;
        LedgerReal seconds = 0.0;
        LedgerReal measure_gap_max = 0.0, measure_gap_sum = 0.0;
        // Of `seconds` (the sum over the cells of what each cell's `make` took), what the host made of the three parts
        // a driver may give from outside (formula_stage_give): the patch set, tau, the operator with its correction,
        // neighbours and locator; and the longest cell.
        Real seconds_patches = 0.0, seconds_tau = 0.0, seconds_operator = 0.0, seconds_cell_worst = 0.0;
    };
    FormulaLedger formula_ledger();
    void formula_ledger_reset();

    class EntryLocator;

    namespace detail {
        class PatchMaker;
        class PatchPrefill;
        struct PrefillCell;
        class PatchSet;
        struct Tau;
        struct Operator;
        class Correction;

        // What a driver that makes the parts of all the cells at once (device/formula_stage) hands a cell: the patch
        // set, tau, the operator with its correction, the neighbour table and the locator. A part not given is made by
        // the host, as `express` makes it; the cell takes what is given when it expresses, once.
        struct StageGiven {
            std::shared_ptr<PatchSet> set;
            std::shared_ptr<const Tau> tau;
            // The operator stage's whole product (all five or none).
            std::shared_ptr<Operator> op;
            std::shared_ptr<const Correction> correction;
            std::vector<Colour> neighbours;
            std::shared_ptr<const EntryLocator> locator;
        };

        // What a driver reads of a formula cell: the arguments of the host's patch set and compute_tau (all by pointer
        // into the cell, alive as long as it is). `entries` is the cell's own copy of the assembly's entries, which the
        // given parts must refer to.
        struct StageView {
            std::size_t cell = 0;
            const Scene* scene = nullptr;
            const std::vector<Piece>* pieces = nullptr;
            Vec3 world_origin{};
            const UnifiedCell* lines = nullptr;
            const CellGeometry* geometry = nullptr;
            const CellEntries* entries = nullptr;
            const Medium* medium = nullptr;
            bool weights = false;
            const FormulaCounts* counts = nullptr;
            const LobeBudgetFn* lobe = nullptr;
            const EventStartFn* start = nullptr;
            // The lattice of the narrow lobes (BOLT_LAW_FAST): the host's tau reads it; the device's has none.
            const LobeLatticeFn* joint = nullptr;
        };
    }  // namespace detail

    // The views of the formula cells among `cells` (the cells with an `express` of this kind), in order; binds each to
    // its entries of the assembly.
    std::shared_ptr<const Scene> formula_stage_views(const std::vector<UnifiedCell>& cells,
                                                     const std::vector<CellEntries>& entries,
                                                     std::vector<detail::StageView>* out);

    // Gives cell `u` its parts (taken by its next `express`).
    void formula_stage_give(const UnifiedCell& cell, detail::StageGiven&& given);

    // The formula cells among `cells` as the patches see them (their pieces in the cell's frame, geometry and entries);
    // `cell_index` (if not null) gets the number of each in `cells`. Returns their scene (null when there is none).
    std::shared_ptr<const Scene> formula_patch_cells(const std::vector<UnifiedCell>& cells,
                                                     const std::vector<CellEntries>& entries,
                                                     std::vector<detail::PrefillCell>* out,
                                                     std::vector<std::size_t>* cell_index);

    // The patches of the cells made before the cells express (frontend/formula/device makes them on a GPU): the shapes
    // of all the formula cells among `cells` (their entries are `entries`, by cell, the assembly's), made at once by
    // `maker` and put in the cache the cells' patch sets take them from. The result holds the shapes until it is let
    // go: keep it until the cells have expressed. Without it a cell makes its own.
    std::shared_ptr<detail::PatchPrefill> formula_prefill_patches(const std::vector<UnifiedCell>& cells,
                                                                  const std::vector<CellEntries>& entries,
                                                                  detail::PatchMaker& maker);

}  // namespace bolt
