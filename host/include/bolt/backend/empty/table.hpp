// The empty space's table by geometry (docs/implementation.md 4): free passage between the
// regions' exposed parts, G[in-entry <- out-entry] and sink[out-entry], with
// sum_in G + sink + lost = 1 for every out-entry (TAU; `lost` is what lands where no entry
// exists: rounding slivers, reported and never added anywhere), computed without a line.
#pragma once

#include <array>
#include <vector>

#include "bolt/backend/empty/reach.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/sum.hpp"

namespace bolt {

    struct EmptyTable {
        // Order-zero Direct: one conditional mass per node, one end offset per raw G edge.
        // The transport's own position and direction moments remain in M.
        struct Cover {
            std::vector<int> end, node;
            std::vector<Real> fraction;
            std::size_t patches = 0, clips = 0;
            long long polygon_tests = 0, fan_triangles = 0, moment_terms = 0;
            Real max_error = 0;
            bool invalid = false;
        };
        std::vector<Cover> cover;
        long long cover_support_tests = 0;
        // The s x s rule of sub-directions that divides a node's weight among the
        // receiving squares (1: the square of the node's own direction).
        int s = 1;
        // The one quality parameter (section 4): a node is divided while the landing of the
        // piece's centroid moves across it by more than c of a receiving piece; 0: no
        // division, one node a square (the comparison's).
        Real c = 0.0;
        Triplets G;  // rows in-entries, columns out-entries on exposed parts
        // The table's FIRST MOMENTS (section 4, the table at second order): for each value of G (the
        // same order) the four numbers `integral over the lines of the out-entry that land in the
        // in-entry of (y - y_o) d nu / nu_o`, y = (the out-piece's face coordinates s, t, the
        // direction's square coordinates x, y), y_o the out-entry's centre in its measure (the
        // piece's area centroid, the square's centre): the light inside the out-entry expanded as
        // u = u_o + g . (y - y_o) lands on the in-entry as G u_o + nu_o M . g. Made by the same
        // lines and sub-directions as G. By out-entry the moments of its sink and of its lost
        // share too, so that for every column sum_e M + M_sink + M_lost = 0 (the integral of
        // (y - y_o) over the entry is 0).
        std::vector<std::array<Real, 4>> M;
        std::vector<std::array<Real, 4>> sink_moment, lost_moment;
        std::vector<Real> sink;  // by entry: the share of an out-entry that meets nothing
        // By out-entry, empty until the landing rule (operators.cpp) has run: the share of the
        // column that no field stands for because all of its light lands on content finer than the
        // entries and goes on as lines (1 for such a column, 0 for every other). The identity of a
        // column is then sum_in G + sink + lost + lines = 1: such a column is booked as what it is,
        // never as sink (the sink is light that meets nothing, and the sky is laid on it).
        std::vector<Real> lines;
        // Runtime landing plan, indexed by global OUT; geometric_sink predates conditioning.
        std::vector<char> landing_enabled;
        std::vector<Real> retained, geometric_sink;
        bool can_continue(int out) const {
            return landing_enabled.empty() || landing_enabled[static_cast<std::size_t>(out)] != 0;
        }
        // By out-entry, empty until the landing rule has run (and where M is empty): the first
        // moment (the same four numbers as M) that the lines the landing rule continues carry:
        // sum over the column's values of M f / d, f the in_fine of the in-entry the value lands
        // on and d the share the field keeps; 0 for a column the rule leaves untouched and for a
        // column that is all lines. The rule rescales M, sink_moment and lost_moment as it
        // rescales G, sink and lost, so for every column AFTER the landing rule
        //   sum_e M + M_sink + M_lost + lines_moment = 0
        // (the integral of (y - y_o) over the entry is still 0: what the field's part no longer
        // holds, the continued lines do); before it, without the last term.
        std::vector<std::array<Real, 4>> lines_moment;
        // By entry: how much WHERE in an out-entry the light leaves changes WHERE it lands (the
        // receiver's unevenness s2 of ray_share.hpp, for an out-entry on an exposed part; 0
        // elsewhere): the dispersion across the position lattice of the piece of where its
        // directions land: the effect size (table_effect, exact, no noise) of the table of the
        // piece's four quarters by measure (its two medians) by the face the light lands on (or
        // nothing: the sink), from the same directions and fragments the table is made of. The
        // direction square is not cut: the dispersion is across positions.
        std::vector<Real> spread;
        // By entry: the mean distance the light of an out-entry travels to the pieces it lands on
        // (the landed shares of its columns' fragments weighted, along the directions): one number a
        // column, for the pattern that survives the way (the hand-on factor, ray_share.hpp). 0 for an entry that lands
        // nowhere.
        std::vector<Real> distance;
        // By entry: the share that lands on a receiving face where it has no entry (a shared
        // part, a blocked set, a dropped piece): nothing from the empty space can, so this
        // is rounding; reported, never added anywhere.
        std::vector<Real> lost;
        // Counts of the work done (not products): nodes landed (directions), faces examined
        // as receivers, receivers kept, of them those that took nothing, fragment splits,
        // receiving pieces intersected, values written.
        struct Counts {
            long directions = 0, faces_tested = 0, receivers = 0, receivers_idle = 0, splits = 0, splits_idle = 0,
                 piece_tests = 0, values = 0;
            // The squares (out-entries) that had a node divided, the nodes made by dividing,
            // and the nodes that reached the cap with a landing that still moves by more than
            // c; and the weight (in squares) of those last.
            long strata_samples = 0, strata = 0, at_cap = 0;
            Real cap_weight = 0.0;
            // The sub-directions (the s x s rule of a whole square, ceil(s a) x ceil(s b) for a
            // rectangle of the fractions a, b of its sides) looked up in a receiving face's
            // squares.
            long sub_directions = 0;
            // The decision of the nodes: the nodes visited (landed or divided), the directions
            // requested at the piece's centroid and the receiving pieces looked
            // up for the unit of m (find_entry).
            long visits = 0, decision_lines = 0, decision_finds = 0;
            // Active piece centroids and direction tiles, tile/region pairs tested and kept,
            // and exact repetitions served without a search (included in decision_lines).
            long long decision_centroids = 0, decision_tiles = 0, decision_projections = 0, decision_candidates = 0,
                      decision_reused = 0;
            long long bins = 0, plane_bounds = 0, resolved_faces = 0, resolved_empty = 0, winner_tests = 0;
            // Wall seconds of the build: the set-up before the parallel loop (the pieces'
            // boxes, the reach's tables), the loop over the pieces, and the merge after it.
            Real set_up_seconds = 0.0, loop_seconds = 0.0, merge_seconds = 0.0;
        } counts;
    };

    // The table by nodes (section 4). For each out-entry (a piece by a direction square) the
    // faces its bundle can meet are found once (reach.hpp); the square's directions are
    // covered by nodes, each a part of the square (a rectangle of its own coordinates, cut
    // by a band of rho) standing for its directions with one direction, the part's mean d_n
    // at its centre's azimuth, and the weight of its share of the square's projected solid
    // angle. A node is divided, in the coordinate or coordinates in which the landing of the
    // piece's centroid moves across it by more than c of a receiving piece (m, in units of
    // the receiving piece), until every node moves by at most c or reaches the cap (16 parts
    // a coordinate of the square); m is infinite where an edge direction does not reach the
    // receiver's plane or meets another face (or none) than the node's direction. Across the
    // radial coordinate the parts are equal in d_n (the rim's square-root branch), across
    // the other in the square's own coordinate. For each node the out-piece is partitioned
    // exactly into the parts whose parallel projection along its direction first meets each
    // receiving face, and those by the receiving pieces; each landed share is divided among
    // the receiving face's squares by an s x s rule of sub-directions over the node's part
    // (section 4; s = 1: the part's rectangles' centres).
    EmptyTable empty_table(const Interface& itf, int s = 8, Real c = 0.5, bool retain_cover = false);

    // The part of the computation for one out-piece and one direction d (d . normal > 0):
    // for each receiving in-entry, the share of the piece's area; and the shares to the
    // sink and lost. Exposed for the checks.
    struct Landing {
        struct Overlap {
            int piece;
            Real share;
            Polygon receiver;
        };
        std::vector<Overlap> overlaps;
        std::vector<int> entries;
        std::vector<Real> shares;
        Real sink = 0.0, lost = 0.0;
        // The shares of the piece that land, and their sum weighted by the distance along the
        // direction from the piece to the receiving plane at the fragment's mean vertex.
        Real landed_mass = 0.0, depth_mass = 0.0;
        // With `medians` given to land: by receiving face (the interface's face index; -1 the
        // sink), the share of each quarter of the piece (pu + 2 pv, cut at the medians) of the
        // piece's area that lands on it.
        struct Class {
            int face = -1;
            std::array<Real, 4> share{};
        };
        std::vector<Class> classes;
        long faces_tested = 0, receivers = 0, receivers_idle = 0, splits = 0, splits_idle = 0, piece_tests = 0;
        // By entry (as `shares`): the area centroid offset moment of the part of the piece whose
        // lines land on it, sum of share x (centroid - piece centroid) in the face's (s, t); the
        // same for the sink and the lost share.
        std::vector<std::array<Real, 2>> pos;
        std::array<Real, 2> sink_pos{}, lost_pos{};
    };
    Landing land(const Interface& itf, int piece, Vec3 d);

    // The pieces' bounding boxes (a receiving piece is intersected only when its box meets
    // the landing fragment's), and the regions' boxes (each widened by receiver_tree_pad of
    // its size) for the test of a line against a region before its planes.
    class ReceiverIndex {
    public:
        explicit ReceiverIndex(const Interface& itf);

        // Whether the line from x along w meets the (padded) box of region `r`: a cheap
        // test before a region's planes.
        bool ray_meets_box(int r, Vec3 x, Vec3 w) const;

        // A conservative projection of the padded box onto a tile of signed direction components.
        bool covers_tile(int r, Vec3 x, int tile) const;

        Vec3 region_lo(int r) const { return lo_[r]; }
        Vec3 region_hi(int r) const { return hi_[r]; }

        // A piece's bounding box in its face's (s, t).
        Vec2 piece_lo(int piece) const { return piece_lo_[piece]; }
        Vec2 piece_hi(int piece) const { return piece_hi_[piece]; }

    private:
        std::vector<Vec2> piece_lo_, piece_hi_;
        std::vector<Vec3> lo_, hi_;
    };

    // The landing of a piece along d among the faces `faces` (a superset of those the
    // piece's bundle can meet; the receivers are those of them that d enters).
    Landing land(const Interface& itf, const ReceiverIndex& index, const std::vector<FaceRef>& faces, int piece, Vec3 d,
                 const Vec2* medians = nullptr, bool retain_cover = false);

    // Signed fluxes from the same frozen slopes as the deposited correction.
    // Keep these distinct from zeroth-order probabilities and from new sources.
    struct BoundaryCorrection {
        std::array<CompensatedSum, 3> sink{}, lost{};
    };

    // Radiance derivatives by OUT entry, then channel, then position and direction.
    using OutSlopes = std::vector<std::array<std::array<Real, 4>, 3>>;

    // The boundary ledger only needs to be formed for retained corrections.
    BoundaryCorrection correction_boundary(const Interface& itf, const EmptyTable& table, const OutSlopes& slope);

    // Optional second input for a shared pass over the same interface and moment table.
    using EntryFlux = std::vector<std::array<Real, 3>>;
    struct SecondOrderBatch {
        const std::vector<std::vector<Neighbour>>* neighbours = nullptr;
        const EntryFlux* residual = nullptr;
        EntryFlux deposited;
        bool parallel = false;
        double geometry_ms = 0, slopes_ms = 0, boundary_ms = 0, deposit_ms = 0;
    };

    // The correction of the second order (section 4): from the solved flux by out-entry
    // `out_flux` (one channel), the slope of the radiance u / nu of every out-entry (in position the
    // least-squares slope over the neighbouring pieces of the same part with the same square, one
    // sided at the part's edge and never across parts; in direction over the neighbouring squares),
    // LIMITED by the monotone limiter (core/slope_limit.hpp: the linear light stays within the range
    // of the radiances of the entry and of the neighbours its slopes are taken from, the one-sided
    // extrapolated range where it has neighbours on one side only), and the flux the moments move between the
    // in-entries: c_e = sum_o nu_o M[e, o] . g_o, by in-entry (entry numbering). The sum of c is 0 up to the sink and
    // the lost share's moments (the term only moves light between receivers). `out_flux` is by out-entry, a channel
    // each; the limiter's scale is ONE for the three channels. `dark` (the solve's structurally dark flags, by unknown:
    // the entries first, so by out-entry; null: none) makes a dark entry no neighbour of a lit one and the reverse; a
    // piece in the entry's own grid cell (a cut line inside one grid cell) is none either.
    std::vector<std::array<Real, 3>> second_order_correction(const Interface& itf, const EmptyTable& table,
                                                             const std::vector<std::array<Real, 3>>& out_flux,
                                                             const std::vector<char>* dark = nullptr,
                                                             BoundaryCorrection* boundary = nullptr,
                                                             OutSlopes* slopes = nullptr,
                                                             SecondOrderBatch* batch = nullptr);

}  // namespace bolt
