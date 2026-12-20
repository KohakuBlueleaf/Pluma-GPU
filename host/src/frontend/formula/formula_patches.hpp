// The patches of a formula cell (private to frontend/formula): the connected pieces of its
// content's surface, one side each, that carry the interior states.
//
// A patch is cut by the cell's own lattice, which depends on nothing but the cell: the planes of
// its faces' position grids (a face's grid lines, each carried through the region along the
// face's normal). The surface is clipped by those planes into FRAGMENTS, each a convex polygon
// inside one lattice box, on one piece of one triangle. A surface that lies in a face is cut by
// that face's pieces instead (the entries' pieces). Fragments of one box (of one entry piece),
// one side and one material that share an edge, and whose normals differ by less than the
// angle whose cap is one direction square (sin = 1 / K), are one patch.
#pragma once

#include "bolt/unified/answer_batch.hpp"

#include "bolt/xport/access.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "formula_geometry.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/entries.hpp"

namespace bolt {

    namespace detail {

        struct Fragment {
            // The piece it is a part of, and for a surface lying in a face the entry piece that
            // cuts it (else -1) with its polygon in the face's coordinates.
            int piece = -1;
            int entry_piece = -1;
            Polygon st;
            // The convex polygon in the cell's frame, its area, centroid and the front normal
            // of its piece.
            Poly3 poly;
            Real area = 0.0;
            Vec3 centroid{}, normal{};
            // The patch of its front side and of its back side (-1: none).
            std::array<int, 2> patch{-1, -1};
        };

        struct Patch {
            // +1 the front side of its surface, -1 the back.
            int side = 1;
            int material = 0;
            // The face it lies in (a surface lying in a face), else -1.
            int face = -1;
            Real area = 0.0;
            // The patch's own frame: m the area-weighted mean of its fragments' normals on its
            // side, t1 and t2 the tangents the pieces' own frames give; its K x K direction
            // squares are the squares of this frame.
            Frame frame;
            Vec3 normal{};
            // The patch's whole response is uniform in direction (a plain Lambert surface or
            // emitter): the leaving light is ONE number and so is the arriving light.
            bool uniform = false;
            bool diffuse_average = false;
            // The albedo (the area mean of the base colour at the fragments' centroids) and the
            // emitted radiance toward the side.
            Colour rho{}, emitted{};
            // The MEASURE of the patch's unknown: its AREA (the tables' basis: the patch's indicator
            // function; a line's light goes to the patch it hits or is split among the patches by
            // the overlap of its footprint). Only for a set made `by_weights` (the comparison value
            // of `FormulaCounts::deposit`, a SECOND basis) a uniform side's is the integral of
            // the weight phi_p of its reconstruction over the surface, m_p = sum over the patches q
            // of the integral over q of phi_p (the weights of a point of q over the support of q),
            // by the quadrature the weights are evaluated with, made once with the set. The unknown
            // of a patch is the phi_p-weighted mean of the light, so that a UNIFORM light, whose
            // flux on the patch is E m_p, gives the same value E on every patch; the sum of the
            // measures over the patches of a surface is its area.
            Real measure = 0.0;
            std::vector<int> fragments;
            // The connected surface it belongs to (patches joined through edges of their
            // fragments, one side, one material, the crease rule of the patch itself): its number,
            // the patch's area centroid, its reach (a box: the radius of the disc about the centroid
            // that holds it; a surface patch: `half`, the farther side of its fragments about the
            // centroid along its frame's t1 and t2, its OWN size in each axis, whose weight is
            // nonzero inside the ellipse of semi-axes twice that: out to its neighbours' centroids),
            // and the patches of the same surface whose supports meet its own, itself first: the
            // support of the reconstruction (9.3).
            int surface = -1;
            int chart = -1;
            Vec3 centroid{};
            Real radius = 0.0;
            // A surface patch: the vertices of the CONVEX HULL, in the patch's plane, of its fragments' vertices (cell
            // frame), the patch's frame and centroid being those above; the constraint 'not negative at a vertex' of
            // the slope is linear in the vertex, so it binds only on these (tens, against thousands of vertices of a
            // tessellated floor). Made once with the patch.
            std::vector<Vec3> hull;
            Vec2 half{};
            std::vector<int> neighbours;
            // The support of the LIGHT rows (the patches a line's footprint is split among, written by
            // the lamp end and the relation before the solve, so before anything is known to be
            // dark; under deposit=weights the support of the weights): the same as the read's
            // neighbours, but never across the border of a part of a face's entry pieces. A deposit spread
            // beside its hit stays on the part it hit, so that what the lamp lays never reaches a
            // patch that no line can reach.
            std::vector<int> row_neighbours;
            // A BOX of the medium (a pseudo patch with no fragments): its volume, the volume of
            // the medium's FREE SPACE in it (the lattice cell less the closed solids of the
            // content, opaque or transmitting: the region's medium is nowhere inside them), and its `area` is the
            // measure of collisions in it, 4 pi sigma_t |b| (9.5). `uniform` is the isotropic phase function (one
            // state), else 2 K x K squares over the sphere.
            bool box = false;
            Real volume = 0.0;
            // A box: the points of the region's regular sample that fall in it (the lattice its
            // volume and centroid were counted on), in the order of the sample's sweep: the places
            // of the lines its leaving states start (formula_leaving.hpp).
            std::vector<Vec3> samples;
            // A box: its width along the cell frame's three axes (the samples' extent and one
            // lattice cell), for the limiter of its slopes.
            Vec3 extent{};
        };

        // What the cell's GEOMETRY alone decides, made once for the cells whose geometry is the
        // same (docs/implementation.md 5.5, "Sharing"): the lattice planes, the fragments, the
        // partition of the fragments into patches and into connected surfaces with its supports,
        // the lookups by point, and the medium's boxes with their free-space volumes. A patch's
        // material, albedo, emission, uniformity and a box's measure are the attributes each cell
        // gives its own copy of the patches (PatchSet); nothing here reads a material but to say
        // which pieces are one material, and which meshes are opaque matter.
        struct PatchShape {
            int K = 1;
            std::vector<Plane3> planes;
            std::vector<Fragment> fragments;
            // The parts of a surface lying in a face that were dropped as slivers of the piece's area
            // (below numerics().owned_sliver: the rounding of the clip against an entry piece's border),
            // which would have been states of no measure that no line can reach.
            long dropped_slivers = 0;
            // The patches of the surface, then the medium's boxes (from `first_box`), with their
            // geometric members only; and by patch the patches that share an edge with it.
            std::vector<Patch> patches;
            int first_box = 0;
            std::vector<std::vector<int>> adjacent;
            // By piece: the lattice planes that cross it; by (piece, signs against them): the
            // fragment; by fragment: its signs (the nearest fragment of a piece holds a point whose
            // signs no fragment has, where a sliver was left to its neighbour).
            std::vector<std::vector<int>> crossing;
            std::unordered_map<std::string, int> by_signs;
            std::vector<std::vector<char>> signs;
            std::vector<std::vector<int>> piece_fragments;
            // By (piece, entry piece): its fragments; by entry piece: its fragments of a surface
            // lying in a face.
            std::unordered_map<std::string, std::vector<int>> by_entry;
            std::unordered_map<int, std::vector<int>> by_piece;
            // The boxes by their signs against all the planes, and in the order of the patches.
            std::unordered_map<std::string, int> box_by_signs;
            std::vector<std::string> box_signs;
        };

        // The geometry of a cell in two parts. A is made from the pieces and the entry pieces alone: the lattice's
        // planes, the fragments with their signs, the patches before the sliver merge (side and fragments, in the order
        // the original builder numbered them), the graph of the patches and the root of each patch's connected surface
        // (the least patch number of it). The host makes A by `shape_a_host`; a maker may make it (a device), and the
        // host finishes either (`shape_finish`: the sliver merge, the patches' frames, centroids and hulls, the
        // supports, the medium's boxes).
        struct ShapeA {
            PatchShape shape;
            std::vector<int> surface;
            // By fragment, the sign of its centroid against every plane of the lattice (+1 at or above -tol), the box
            // it lies in: the host's part A always has it (it is what the patches are grouped by); a maker gives it
            // where it is asked (the check), else it is empty.
            std::vector<std::vector<char>> box_signs;
        };
        // What the host's part A met: the pieces the shared clip had no room for and made with vectors, the most planes
        // that cross a piece, the most fragments a piece has.
        struct ShapeAStats {
            long legacy_pieces = 0, legacy_pairs = 0;
            int most_crossing = 0;
            long most_fragments = 0;
        };
        // The seconds of the parts of shape_finish: 0 the sliver merge, 1 the patches' frames, 2 centroids, reaches and
        // hulls, 3 the supports, 4 the supports of the light rows, 5 the medium's boxes.
        struct FinishLaps {
            float seconds[8] = {};
        };
        // The lattice's planes of a cell (the planes of its faces' position grids, one of each set of equal planes).
        std::vector<Plane3> shape_planes(const CellGeometry& geometry);
        std::unique_ptr<ShapeA> shape_a_host(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                             const CellEntries& entries, const std::vector<Plane3>& planes,
                                             ShapeAStats* stats);
        // The lookups of the fragments by piece, signs and entry piece (by_signs, by_entry, by_piece, piece_fragments)
        // from `fragments` and `signs`.
        void index_fragments(PatchShape& shape, const std::vector<Piece>& pieces);
        // The two halves of it, independent of each other (so that a cell's lookups can be made by two threads):
        // by_signs from the fragments in no face; piece_fragments, by_entry and by_piece.
        void index_fragments_signs(PatchShape& shape, const std::vector<Piece>& pieces);
        void index_fragments_entries(PatchShape& shape, const std::vector<Piece>& pieces);
        std::shared_ptr<const PatchShape> shape_finish(const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                                       const CellEntries& entries, bool with_boxes, long& probes,
                                                       ShapeA&& a, FinishLaps* laps);

        // A maker of part A for many cells at once (frontend/formula/device makes it on a GPU).
        struct ShapeRequest {
            const std::vector<Piece>* pieces = nullptr;
            const CellGeometry* geometry = nullptr;
            const CellEntries* entries = nullptr;
            const std::vector<Plane3>* planes = nullptr;
        };
        class PatchMaker {
        public:
            virtual ~PatchMaker() = default;
            // Part A of every request's shape, or a null where the maker declines it (the host then makes that shape as
            // it always did).
            virtual std::vector<std::unique_ptr<ShapeA>> make(const std::vector<ShapeRequest>& requests) = 0;
        };
        struct PrefillCell {
            const std::vector<Piece>* pieces = nullptr;
            const CellGeometry* geometry = nullptr;
            const CellEntries* entries = nullptr;
            bool with_boxes = false;
        };
        // What decides that two cells have the same geometry for the patches, as numbers: the integers exactly (counts,
        // the grids, the faces each piece lies in, the entry pieces and their neighbours, which pieces are one
        // material, which belong to one mesh, which meshes are opaque matter) and the faces', pieces' and entry pieces'
        // numbers; two keys are the same when the words are equal and the values are equal (a number as a float: -0 is
        // 0). A material is not in it but as the pattern of equal ones. `hash` is a sum over the positions of the
        // elements, so it does not depend on the order they are made in.
        template <class T> struct NoInit {
            using value_type = T;
            NoInit() = default;
            template <class U> NoInit(const NoInit<U>&) {}
            T* allocate(std::size_t n) { return static_cast<T*>(::operator new(n * sizeof(T))); }
            void deallocate(T* p, std::size_t) { ::operator delete(p); }
            template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
            template <class U, class... A> void construct(U* p, A&&... a) {
                ::new (static_cast<void*>(p)) U(static_cast<A&&>(a)...);
            }
            template <class U> bool operator==(const NoInit<U>&) const { return true; }
            template <class U> bool operator!=(const NoInit<U>&) const { return false; }
        };
        struct ShapeKey {
            std::vector<std::uint64_t, NoInit<std::uint64_t>> words;
            std::vector<Real, NoInit<Real>> values;
            std::uint64_t hash = 0;
        };
        bool same_shape_key(const ShapeKey& a, const ShapeKey& b);
        struct PrefillCell;
        // The key of one cell, and of many (flat over the cells' pieces and entry pieces, by all threads).
        ShapeKey shape_key(const Scene& scene, const std::vector<Piece>& pieces, const CellGeometry& geometry,
                           const CellEntries& entries, bool with_boxes);
        std::vector<ShapeKey> shape_keys(const Scene& scene, const std::vector<PrefillCell>& cells);
        // The key as the first version made it, element by element in one thread (the check holds the two alike).
        ShapeKey shape_key_reference(const Scene& scene, const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                     const CellEntries& entries, bool with_boxes);

        struct PrefillReport {
            long cells = 0, shapes = 0, made_by_maker = 0, declined = 0;
            float seconds_keys = 0.0f, seconds_dedupe = 0.0f, seconds_requests = 0.0f, seconds_put = 0.0f;
            float seconds_maker = 0.0f, seconds_finish = 0.0f;
            FinishLaps laps;
        };
        // The shapes of the cells made before the cells make their patch sets: the cells of one geometry once, part A
        // by the maker, the rest by the host (a thread a shape). The shapes are put in the shape cache and held by the
        // result until it is let go.
        class PatchPrefill {
        public:
            std::vector<std::shared_ptr<const PatchShape>> held;
            PrefillReport report;
        };
        std::shared_ptr<PatchPrefill> prefill_shapes(const Scene& scene, const std::vector<PrefillCell>& cells,
                                                     PatchMaker& maker);

        // The slope of one surface patch from its stencil alone: what `PatchSet::arrival_slopes` does for each patch
        // (the least-squares fit over the stencil, constrained to the range of the stencil's means and to no negative
        // radiance on the patch's vertices, see there). `offsets`: the stencil's centroids relative to the patch's, and
        // `vertex`: the vertices of the patch's fragments relative to its centroid, both in the patch's own frame;
        // `scale`: the largest coordinate magnitude of the points the offsets were made of (the rounding of the
        // offsets); `own` and `values` (by offset): the means. Returns false, no slope, for an empty stencil.
        bool stencil_slope(const std::vector<std::array<Real, 2>>& offsets,
                           const std::vector<std::array<Real, 2>>& vertex, Real scale, const Colour& own,
                           const std::vector<Colour>& values, Colour* gx, Colour* gy);

        class PatchSet {
            friend struct xport::Access;
        public:
            // `pieces` the region's pieces in the cell's frame (a piece in a face has `face` and
            // `st`), `world_origin` the world point of the cell's frame, `scene` the scene they
            // belong to, `geometry` the cell's own, `entries` the assembly's, K the cell's
            // direction count.
            // `medium`, when the region is filled by one (of extinction above 0), cuts its free
            // space into the lattice's boxes, which follow the surface patches in the numbering.
            // The geometry's part is shared by the sets of cells whose geometry is the same.
            PatchSet(const Scene& scene, const std::vector<Piece>& pieces, Vec3 world_origin,
                     const CellGeometry& geometry, const CellEntries& entries, const Medium* medium = nullptr,
                     bool by_weights = false);
            // Only the caller that actually builds a shared shape pays for its probes.
            long shape_probes() const { return shape_probes_; }


            // The medium: its extinction (0 for none) and the box that holds a point: every point
            // of the medium's free space belongs to a box (the box of its lattice cell; where that
            // cell holds no sample of the regular sample, the box whose cell differs from it by the
            // fewest planes, the nearest by centroid among those); -1 only where there is no box.
            Real sigma() const { return sigma_; }
            const auto& box_keys() const { return shape_->box_signs; }
            Colour medium_albedo() const { return medium_albedo_; }
            Real medium_g() const { return medium_g_; }
            int box_at(Vec3 point) const;
            // The pieces a segment o + t d, 0 < t < length, makes in the boxes (the box -1 where
            // none holds the piece), in increasing t, t from o.
            struct BoxPiece {
                int box = -1;
                Real t1 = 0.0, t2 = 0.0;
            };
            void segment_boxes(Vec3 o, Vec3 d, Real length, std::vector<BoxPiece>* out) const;

            // Whether a surface of this material on this triangle is a uniform side (its whole
            // response, and so its leaving light, uniform in direction: a plain Lambert surface or
            // emitter), as a patch of it is.
            static bool uniform_surface(const Scene& scene, const Material& material, const Triangle& triangle);

            // The exact measure of the state of leaving unknown `l` IN THE TABLES' BASIS: pi times the
            // patch's AREA for a uniform side (also under deposit=weights: the lines land on the
            // patch's indicator function), its share of the area for a square of the side's K x K,
            // the collisions' measure of a box (its share of it for one of its 2 K x K squares). The
            // tables' balance, their own lines and the correction's densities use it; the emitters'
            // flux and the arrival's division use Patch::measure (the area, the weights' integral
            // only under deposit=weights).
            Real state_measure(int l) const;

            int count() const { return static_cast<int>(patches_.size()); }
            const Patch& patch(int p) const { return patches_[static_cast<std::size_t>(p)]; }
            const std::vector<Patch>& patches() const { return patches_; }
            const std::vector<Fragment>& fragments() const { return shape_->fragments; }
            int planes() const { return static_cast<int>(shape_->planes.size()); }
            long dropped_slivers() const { return shape_->dropped_slivers; }

            // The states of the patch sides. A side whose response is uniform in direction has
            // ONE leaving unknown and ONE arriving state; any other has K x K of each (the
            // squares of its frame). The leaving unknowns are the cell's private unknowns, in
            // the order of the patches; the arriving states number the same way. An arriving
            // state and the leaving unknown with the same index in its patch are the reverse of
            // one another.
            int square_count() const { return K_ * K_; }
            int leaving_count() const { return leaving_count_; }
            int arriving_count() const { return arriving_count_; }
            int leaving_first(int p) const { return leaving_first_[static_cast<std::size_t>(p)]; }
            int arriving_first(int p) const { return arriving_first_[static_cast<std::size_t>(p)]; }
            // The index of the state of patch p whose square holds the direction `away` (pointing
            // off the surface on its side), or -1 when the direction lies outside the patch's
            // hemisphere (the part of the light the squares do not hold).
            int leaving_state(int p, Vec3 away) const { return state_of(p, away, leaving_first_); }
            int arriving_state(int p, Vec3 away) const { return state_of(p, away, arriving_first_); }
            // The states of a side of squares that hold the direction `away` (off the surface) through
            // the BILINEAR TENT over the four nearest squares' centres (linear in direction: where a
            // centre is missing, at the edge of the hemisphere's square, the one beside it takes the
            // weight): the weights are non-negative and sum to one; none where the direction lies
            // outside the patch's hemisphere. `leaving`: its leaving unknowns, else its arriving
            // states. A uniform side has its one state (weight 1).
            void tent(int p, Vec3 away, bool leaving, std::vector<std::pair<int, Real>>* out) const;
            void law_tent(int p, Vec3 away, bool leaving, int slot, std::vector<std::pair<int, Real>>* out) const;

            // The patch of a leaving unknown and of an arriving state.
            int patch_of_leaving(int l) const;
            int patch_of_arriving(int a) const;
            // The arriving state that is the reverse of a leaving unknown, and back.
            int arriving_of(int l) const;
            int leaving_of(int a) const;

            // The patch a point of the piece `piece` lies on, met on `side` (+1 front, -1 back);
            // for a surface lying in a face `entry_piece` is the entry piece that holds the point.
            // -1 when there is none (a side that is not a patch). A point of a piece that no
            // fragment holds by its signs (a sliver of the piece was left to its neighbour) is held
            // by the nearest fragment of the piece.
            int find(int piece, int side, Vec3 point, int entry_piece) const;
            // The tables `find` reads and the patches' own (uniform, box, centroid, frame, first states), into the
            // cell's plain-data tables (answer_batch.hpp); the pieces must be there already.
            void export_find(AnswerTables* t) const;

            // The patch of the front side of the surface lying in a face that holds the point
            // `st` of the entry piece `entry_piece`; -1 where the piece holds no surface there.
            int in_face_patch(int entry_piece, Vec2 st) const;
            // The polygons (in the face's coordinates) of the fragments of the surfaces lying in
            // the face that the entry piece holds; none where there are none.
            void in_face_polygons(int entry_piece, std::vector<Polygon>* out) const;
            // The same, the fragment's piece (the surface's triangle), or -1.
            int in_face_piece(int entry_piece, Vec2 st) const;

            // The support of every surface patch (its stencil) by what can be lit and what is covered:
            // `dark_leaving` (by leaving unknown, the cell's private set) is 1 where no light can ever arrive
            // (the frame's structurally dark unknowns). A patch is DARK when all its leaving states are; a support
            // then holds only patches of the patch's own kind and never reaches through one of the other kind. The
            // fragments of the dark patches that lie in a face are its COVERED parts (a wall's foot on a floor): a
            // lit patch's support holds only the patches joined to it by OPEN surface within the reach (the shortest
            // path over open surface between the centroids, straight where it is open and around the covered parts'
            // corners where it is not: through a slit's opening within the reach it is in, around a wall beyond it
            // is out; the neighbour of a neighbour is tested the same way). Called once before the solve;
            // `neighbours` (the one list the slopes and the neighbour table read) follows it.
            void fix_support(const std::vector<char>& dark_leaving);
            // For a measured repeat, exchange only the parts fix_support changes. The
            // initial neighbour lists are the shape's, just as in the constructor.
            struct Support {
                std::vector<std::vector<int>> neighbours;
                std::vector<char> dark;
                std::vector<int> charts;
            };
            Support initial_support() const {
                Support s;
                s.charts.reserve(patches_.size());
                s.neighbours.reserve(patches_.size());
                for (const auto& p : shape_->patches) {
                    s.charts.push_back(p.chart);
                    s.neighbours.push_back(p.neighbours);
                }
                return s;
            }
            void swap_support(Support& s) noexcept {
                for (std::size_t i = 0; i < patches_.size(); ++i) {
                    std::swap(patches_[i].chart, s.charts[i]);
                    patches_[i].neighbours.swap(s.neighbours[i]);
                }
                dark_.swap(s.dark);
            }
            void form_charts();
            const std::vector<int>& edges(int i) const { return shape_->adjacent.at(i); }

            // By patch: 1 where fix_support found it dark (empty before it).
            const std::vector<char>& dark_patches() const { return dark_; }

            // The reconstruction of a point of patch `p`: a surface patch is read by ITSELF alone, weight 1 on p, so
            // that its value at the point is its own mean and its own slope (below): the slope term integrates to zero
            // over the patch (the centroid is the area centroid of its fragments), so the mean of the read over the
            // patch is exactly its solved mean and no light moves from one patch to another. (A medium box keeps the
            // blend of its neighbours' boxes: w_r = (1 - n_r^2)^2 for n_r < 1, n_r the distance of the point from the
            // box's centroid over its radius, normalised.)
            void reconstruction(int p, Vec3 point, std::vector<std::pair<int, Real>>* out) const;
            // The same over the support of the light rows (Patch::row_neighbours).
            void row_reconstruction(int p, Vec3 point, std::vector<std::pair<int, Real>>* out) const;

            // The LINEAR reconstruction (5.5): the weights phi_r (a partition of unity: for a surface patch the one
            // node p with weight 1) with the place of the point in each node's own frame, so that the read value is
            //   u(x) = sum_r phi_r (u_r + g_r . (x - c_r)),
            // exact for every linear field wherever g is exact. `dx`, `dy` are (x - c_r) along the node's two surface
            // axes (a node that is a box has none: 0).
            struct Node {
                int patch = 0;
                Real phi = 0.0, dx = 0.0, dy = 0.0;
            };
            void reconstruction_nodes(int p, Vec3 point, std::vector<Node>* out) const;

            // The slope of a uniform side's arrival (irradiance, by arriving state) along its two
            // surface axes: the least-squares slope over its neighbours (Patch::neighbours: the patches joined to
            // it by open surface within the reach; one-sided where they are missing; the direction no neighbour
            // gives is 0), CONSTRAINED (no factor): the minimiser of the same least-squares residual subject to
            // two sets of linear constraints per colour channel, the patch's own piece at each neighbour's centroid
            // inside the range of the stencil's means (the patch included) and not negative on any vertex of the
            // patch's fragments; it is the projection of the unconstrained fit onto the admissible polygon, continuous
            // in the data, equal to the fit where the fit is admissible (an affine field that is not negative on the
            // patch is reproduced exactly where the stencil has full rank in the plane; a stencil on one line gives
            // the slope along it and none across). The entry of arriving state a and axis k is at 2 a + k.
            void arrival_slopes(const std::vector<Colour>& arrival, std::vector<Colour>* slopes) const;

            // The slope of a patch's leaving density along its two surface axes by a LEAST-SQUARES
            // fit over its neighbours (the patch's own centroid offsets in its t1, t2): the slope
            // is g_a = sum over the neighbours r of c_a(r) (u_r - u_p), the coefficients of
            // A^-1 d_r with A the sum of d d^T over the neighbours (a direction whose eigenvalue
            // is below SLOPE_EIGENVALUE_FLOOR of the largest has no coefficient: its slope is 0).
            // A neighbour off the axes (diagonal) is counted by its own offset in both. Returns the
            // neighbours of patch `p` (not a box, not itself) and their two coefficients.
            struct Fit {
                int patch = 0;
                Real c[2] = {0.0, 0.0};
                // The neighbour's centroid offset in the patch's t1, t2 (for the one-sided range of
                // the limiter).
                Real d[2] = {0.0, 0.0};
            };
            void slope_fit(int p, std::vector<Fit>* out) const;
            // The leaving unknown of patch `r` that corresponds to the state `s` (its index in
            // patch `p`) of the patch `p`: `r`'s one state where it is uniform, else the state that
            // holds the direction of the square `s` stands for; -1 where `r` holds none.
            int neighbour_state(int p, int s, int r) const;

            // The named product `neighbours` (docs/implementation.md 5.5): by leaving unknown and
            // axis, the unknown before and the unknown after along the axis and the spacing of
            // each, for the read's use of (CURV). AXES slots a unknown: 0, 1 the surface's two
            // axes (a box: the cell frame's x, y), 2 a box's z (a patch: none), 3, 4 the two
            // axes of the direction square (a side or box of squares only). The entry of unknown
            // l and axis a is at 2 (AXES l + a): {before, after, 0}, then {spacing before,
            // spacing after, 0} at the next place; a missing unknown is -1 with spacing 0. A
            // neighbour is put on the axis its offset lies nearest, with its offset's length along
            // it: a stencil of two (the read's); the first-moment correction takes its patches'
            // surface slopes from `slope_fit` and no longer from slots 0, 1.
            static constexpr int AXES = 5;
            void neighbour_table(std::vector<Colour>* out) const;

        private:
            // The snapshot store's access (formula_snapshot.cpp): every member below, the pointers rebound on load.
            friend struct PatchSetSnapshot;
            PatchSet() = default;
            int state_of(int p, Vec3 away, const std::vector<int>& first) const;
            int K_ = 1;
            Real sigma_ = 0.0, medium_g_ = 0.0;
            Colour medium_albedo_{};
            int leaving_count_ = 0, arriving_count_ = 0;
            std::vector<int> leaving_first_, arriving_first_;
            // The geometry's part, shared; this set's own patches (the shape's, with the cell's
            // attributes and its supports as fix_support left them); and the dark patches.
            long shape_probes_ = 0;
            std::shared_ptr<const PatchShape> shape_;
            std::vector<Patch> patches_;
            std::vector<char> dark_;
            const std::vector<Piece>* pieces_ = nullptr;
            const CellGeometry* geometry_ = nullptr;
        };

        // The cell's patches through the snapshot store (bolt/core/snapshot.hpp): `make()` itself, unless the test
        // pipeline records or replays them; a replayed set stands on `pieces` and `geometry`.
        std::shared_ptr<PatchSet> recall_patch_set(const std::string& name, const CellEntries& entries,
                                                   const std::vector<Piece>& pieces, const CellGeometry& geometry,
                                                   const std::function<std::shared_ptr<PatchSet>()>& make);

    }  // namespace detail

}  // namespace bolt
