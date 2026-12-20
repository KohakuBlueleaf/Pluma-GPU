// The operator of a formula cell from its tables (private to frontend/formula): (EXT-SYS) of
// the formulation, the document's own discrete form, with the patches' leaving light as the
// cell's PRIVATE unknowns that stay in the solve:
//
//   z = e + B (S_z z + S_x x),      y = E_z z + E_x x
//
//   in -> private       B S_x       (B the material's matrix, tau.matrix)
//   private -> private  B S_z
//   private -> out      E_z
//   in -> out           E_x         (KEPT: free passage)
//
// Nothing is multiplied out: no inverse, no dense block; the stored values are the factors'
// non-zeros (B is applied to the columns of the tables). The part declares its quadrature: the
// measure nu_hat of every in-entry and of every private unknown, in which the blocks between
// entries are reciprocal and, where B is diagonal (a uniform side), so are the others.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "formula_patches.hpp"
#include "formula_tau.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    namespace detail {

        // What the callback after the solve needs of the tables: S_x and S_z (without B) over
        // the arriving states, the patches' measures (Patch::measure: the unknown's basis), and the albedo B holds (the
        // declared measure's). The arrival is not recovered from a deposit by a division: the lamp side and the
        // relation record the light that arrives where they lay it (Receiver::add_incident).
        struct ArrivalTables {
            int arriving = 0, leaving = 0, in_count = 0;
            std::vector<int> sx_row, sx_col, sz_row, sz_col;
            std::vector<Real> sx_val, sz_val;
            // By arriving state: the measure of its patch (its AREA; under deposit=weights a uniform side's is the
            // integral of its weight; stored as `area`), the patch's uniform flag, and (uniform) the albedo B holds,
            // the leaving unknown that is its reverse.
            std::vector<Real> area;
            std::vector<char> uniform;
            std::vector<Colour> albedo;
            std::vector<int> leaving_of;

            // The flux the field carries to each arriving state: from the solved in-fluxes by
            // S_x and from the solved leaving fluxes by S_z.
            std::vector<Colour> field_flux(const std::vector<Colour>& in_flux,
                                           const std::vector<Colour>& leaving_flux) const;
        };

        struct Operator {
            FieldPart part;
            // The emitters' light: the flux each uniform emitting side sends (L_e pi A), on the
            // private set.
            std::vector<SourceVector> source;
            std::shared_ptr<ArrivalTables> arrival;
            long stored = 0, sx = 0, sz = 0, ex = 0, ez = 0, matrix = 0;
            // The relative difference of nu_hat from the entry's own measure: largest, mean.
            Real measure_gap = 0.0, measure_gap_mean = 0.0;
        };

        Operator form_operator(const Tau& tau, const PatchSet& patches, const CellEntries& entries);

        // The first number of the cell's tables or blocks that is not finite, named by its table or
        // block and the entry (an in-entry, a leaving state) it belongs to; empty when every number
        // is finite. The kind tests its own build with it (no non-finite number leaves `express`).
        std::string first_non_finite(const Tau& tau, const Operator& op);

        // The same of the product alone (its blocks and declared measures), for a product that was made from tables already tested.
        std::string first_non_finite_product(const Operator& op);

    }  // namespace detail

}  // namespace bolt
