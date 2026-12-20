// The first-moment correction of a formula cell (private to frontend/formula; formulation 9.2,
// the first-moment form; docs/implementation.md 5.5).
//
// The cell holds each patch's leaving light and each in-entry's field as ONE number an element.
// The error of that (COV) is, for every target t and source element E, the integral over E of
// (k_t - mean of k_t)(u - mean of u), k_t(x) the response of t to light at the place x of E. With
// the LIGHT expanded to first order in E, u(x) = u_E + g_E . (x - x_E), it is
//
//     c_t = sum over E of  (nu(E) / nu_hat(E)) M_tE . g_E,    M_tE = sum of w (x - x_E) over the lines
//                                                             of E that reach t
//
// the response's first moment in the element, a by-product of the lines that make the tables
// (Column::*_mom): for a leaving state the slots of the product `neighbours` (a patch's two surface
// axes, a medium box's three of the cell frame, and for a state of a side or box of squares the two
// axes of its direction square), four for an in-entry (two of position on its piece, two of
// direction in its square). The moments of ALL the targets of an
// element and the sink sum to zero, so the correction only MOVES light between targets. g_E is the
// slope of the solved light along each axis, from the neighbours of the element (central
// difference by their spacings, the one-sided difference where one neighbour is missing; a
// patch's two surface slopes the least-squares fit over its neighbours),
// LIMITED so that the linear light stays within the range of the values of the element and of
// the neighbours the slopes are taken from (monotone_scale, core/slope_limit.hpp): the sum over
// axes of |g_a| h_a / 2 is at most the room to the range's ends in every channel, by ONE scale
// for the three channels (the smallest: a limiter a channel would change the colour); a slope
// across a jump is cut by the same limiter: the jump is the lines' work; non-negativity follows.
//
// The cell gives the correction as sources: on its private unknowns (B applied to the arrivals'
// c: B_x to the in-entries' part, B_z to the patches') and on its out-entries (the c of E_z and
// E_x). Tables kept: S_x, E_x (four moments an entry), S_z, E_z (five slots, PatchSet::AXES).
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "formula_patches.hpp"
#include "formula_tau.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    namespace detail {

        // The two neighbours of an element along one axis (the indices among the elements of its
        // kind, -1 for none) and the distance to each, in the axis' own unit (a length along a
        // surface axis; the square's coordinate, [0, 1], along a direction axis).
        struct Stencil {
            int lo = -1, hi = -1;
            Real d_lo = 0.0, d_hi = 0.0;
        };

        struct CorrectionAccess;
        class Correction;

        // A watcher of the cells' tables (the front end's check of its device stage): called once at the end of every
        // Correction's construction, with the tables, the patches, the entries, the geometry and the correction made;
        // nothing is called when none is set. Not thread safe to change.
        using CorrectionTap = void (*)(void* user, const Tau&, const PatchSet&, const CellEntries&, const CellGeometry&,
                                       const Correction&);
        void set_correction_tap(CorrectionTap tap, void* user);

        class Correction {
        public:
            Correction(const Tau& tau, const PatchSet& patches, const CellEntries& entries,
                       const CellGeometry& geometry);

            struct Result {
                // The correction on the private unknowns and on the out-entries (the cell's own
                // numbering), the arrivals' (before B) by the in-entries' part and the patches'. (The
                // slopes of the arrival the read looks up are PatchSet::arrival_slopes', a product of
                // the cell's callback; these limited slopes are used inside `run` and kept nowhere.)
                std::vector<Colour> priv, out, out_private, arrival_x, arrival_z;
                // Omitted ray response to S_x moments, grouped by source IN.
                std::vector<Colour> first_rays;
            };

            // The correction of the solved fluxes: `in_flux` by in-entry, `z` by leaving state.
            void run(const std::vector<Colour>& in_flux, const std::vector<Colour>& z, Result* out) const;

            // The values kept: the moments (the components of the four tables), and the largest
            // deviation of an element's lines from the element's own first moment: over the
            // elements and their axes, |mean place of the element's lines - the element's exact
            // mean place| over the element's width along the axis (the lines' quadrature of the
            // first moment; the moments are centred over the lines' own mean, so the correction
            // moves light whatever this is).
            long stored_moments() const { return stored_; }
            Real energy_residual() const { return residual_; }

        private:
            // The device's stage makes the private state itself (frontend/formula/device/operator).
            friend struct CorrectionAccess;
            Correction() = default;
            friend struct MomentBinding;
            struct Entry {
                int row = 0, col = 0;
                Moment m{};
            };
            int nin_ = 0, nl_ = 0, na_ = 0, nout_ = 0;
            // By element: its true measure (flux per unit of density) and the quadrature's.
            std::vector<Real> nu_in_, nu_in_hat_, nu_l_, nu_l_hat_;
            std::vector<Colour> first_rays_;
            // By in-entry: the stencils of its axes (0, 1 position in the face's own scaled
            // coordinates, 2, 3 direction in the squares' coordinates) and its widths.
            std::vector<std::array<Stencil, 4>> in_stencil_;
            std::vector<std::array<Real, 4>> in_width_;
            // The REACH of each element along each axis, for the limiter (core/slope_limit.hpp): the
            // distance from the place the element's value stands for (its area centroid, the square's
            // centre) to the FARTHER side, the same rule as PatchSet::arrival_slopes'.
            std::vector<std::array<Real, 4>> in_reach_;
            // By leaving state: the same by the slots of the product `neighbours` (PatchSet::AXES):
            // 0, 1 the patch's surface axes (a medium box: the cell frame's x, y), 2 a box's z, 3, 4 the
            // two axes of the direction square (a side or box of squares).
            std::vector<std::array<Stencil, PatchSet::AXES>> l_stencil_;
            std::vector<std::array<Real, PatchSet::AXES>> l_width_, l_reach_;
            // By leaving state of a patch (not a box): its two surface slopes are the least-squares
            // fit over its neighbours' states, each with the two coefficients and the two offsets
            // (PatchSet::slope_fit);
            // the product's slots 0 and 1 are not used for it.
            std::vector<char> l_fitted_;
            // flat (a list a state, in one array; the lists' starts one more than the states): the fit's neighbour
            // state with the two coefficients and the two offsets
            struct FitEntry {
                int state = 0;
                std::array<Real, 4> c{};
            };
            std::vector<int> fit_start_;
            std::vector<FitEntry> fit_;
            std::vector<Entry> sx_, ex_, sz_, ez_;
            // B_x and B_z flat the same way (a list an arriving state): the leaving state and the colour
            struct BEntry {
                int row = 0;
                Colour b{};
            };
            std::vector<int> bx_start_, bz_start_;
            std::vector<BEntry> bx_, bz_;
            long stored_ = 0;
            Real residual_ = 0.0;
        };

    }  // namespace detail

}  // namespace bolt
