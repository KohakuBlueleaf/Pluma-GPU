// The interface (docs/implementation.md 3): faces, parts, open supports, position pieces,
// direction squares, entries, the entry of a face point and direction, and the hand-over
// across a shared part (HAND).
#pragma once

#include <functional>
#include <array>
#include <vector>

#include "bolt/geometry/convex_region.hpp"
#include "bolt/geometry/plane.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    // The empty space as the other cell of an exposed part.
    constexpr int EMPTY_SPACE = -1;
    constexpr int SIDE_IN = 0;
    constexpr int SIDE_OUT = 1;

    // A part of a face: shared with one other region (the intersection of the two faces), or
    // exposed (the rest of a face, shared with the empty space). One object, referred to by
    // both cells; its sets are held in the coordinates of side a's face.
    struct Part {
        bool shared = false;
        int cell_a = 0, face_a = 0;
        int cell_b = EMPTY_SPACE, face_b = -1;
        ConvexSet region;  // the part, in side a's face coordinates (s, t)
        ConvexSet open;    // the part minus its blocked set, in side a's coordinates
        // The open support divided by contact class (side a's coordinates; the part's
        // classes, the same from both sides): neither side's footprint, a's only, b's only,
        // both, those that exist. Empty when the open support is one class (then it is
        // `open` itself).
        std::vector<ConvexSet> classes;
        Real area = 0.0, open_area = 0.0;
    };

    // One connected component of one grid cell of a cell's face with one part's open support.
    struct PositionPiece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        // In the cell's own face coordinates (s, t), in the canonical form (geometry's
        // canonical): a polygon under 1e-12 of the piece's area is left out, its area kept in
        // `area`, so `area` exceeds the polygons' sum by under 1e-12 of itself.
        ConvexSet polygons;
        Real area = 0.0;
    };

    // A grid cell's share of a part's open support too small to exist (under 1e-12 of the
    // grid cell's area): its area belongs to no entry.
    struct DroppedPiece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        Real area = 0.0;
    };

    // A line that cuts a face (section 3, "Cut by the planes of the cells that touch a
    // face"), in the face's (s, t): the line is the boundary of `line`; `a` to `b` is its
    // stretch, from the first contact to the last.
    struct FaceCut {
        HalfPlane line;
        Vec2 a, b;
    };

    // Joins the polygons of each set given, as merge_convex does (the same area, fewer polygons), elsewhere;
    // where it returns false, the threads here do.
    using ClassMerger = std::function<bool(const std::vector<ConvexSet*>&)>;
    struct Interface;
    struct AssemblyCell;
    // Makes what the parts' stages after the cut lines make (open supports, pieces, twins; the parts' `classes` may
    // stay empty), elsewhere; where it returns false, with the interface unchanged, the threads here do.
    using PieceMaker =
        std::function<bool(Interface&, const std::vector<AssemblyCell>&, const std::vector<std::vector<FaceCut>>&)>;

    struct Interface {
        // The run's defaults. A cell's own counts are n_of(cell) and K_of(cell); n and K
        // here are the default only (kept for callers not yet moved to K_of).
        int n = 0;
        int K = 0;
        // By cell: its own position count n and direction count K (squares K x K).
        std::vector<int> cell_n, cell_K;
        // By piece: its first entry (its cell's 2 K^2 entries follow, in then out); one more
        // at the end, the entry count. By entry: its piece.
        std::vector<int> piece_entry_start, entry_piece_of;
        // A face's grid, by face index: n_u x n_v in its own (s, t), the counts of the
        // region's two axes along s and t.
        std::vector<int> face_nu, face_nv;
        std::vector<Region> regions;
        std::vector<Part> parts;
        std::vector<PositionPiece> pieces;
        std::vector<DroppedPiece> dropped;
        // Common pieces (section 3): a shared part has the same pieces on both sides, and
        // `twin` is by piece the piece of the other side that is the same piece (-1: a piece
        // of an exposed part).
        std::vector<int> twin;
        // For face index cell * 6 + face: the parts on it, and for each grid cell
        // (iu + n_u * iv) the pieces in it.
        std::vector<std::vector<int>> face_parts;
        // By face index: the lines that cut it (build_interface's; the files do not hold them).
        std::vector<std::vector<FaceCut>> face_cuts;
        // Counts of the work build_interface did (not products): face pairs tested for a
        // shared part, shared parts, shared parts scanned for a face's own, those subtracted, grid cells
        // intersected with an open support, cut lines.
        struct Counts {
            long face_pairs = 0, shared = 0, shared_scanned = 0, subtractions = 0, grid_cells = 0, cut_lines = 0;
        } counts;
        std::vector<std::vector<std::vector<int>>> grid;

        // By cell: the index of its first face (its faces follow; one more at the end, the
        // number of faces): cell * 6 + face while every region is a box.
        std::vector<int> face_start;
        int face_index(int cell, int face) const { return face_start[cell] + face; }
        int face_count(int cell) const { return face_start[cell + 1] - face_start[cell]; }
        int face_total() const { return face_start.empty() ? 0 : face_start.back(); }
        // A cell's own counts.
        int n_of(int cell) const { return cell_n[cell]; }
        int K_of(int cell) const { return cell_K[cell]; }
        int squares_of(int cell) const { return cell_K[cell] * cell_K[cell]; }
        // The default's K x K (a cell's own is squares_of).
        int squares() const { return K * K; }
        // Entry (piece, side, square), side SIDE_IN or SIDE_OUT, square in the piece's cell's
        // own K x K.
        int entry(int piece, int side, int square) const {
            return piece_entry_start[piece] + side * squares_of(pieces[piece].cell) + square;
        }
        int entry_count() const { return piece_entry_start.empty() ? 0 : piece_entry_start.back(); }
        int entry_piece(int e) const { return entry_piece_of[e]; }
        int entry_side(int e) const {
            const int p = entry_piece_of[e];
            return (e - piece_entry_start[p]) / squares_of(pieces[p].cell);
        }
        int entry_square(int e) const {
            const int p = entry_piece_of[e];
            return (e - piece_entry_start[p]) % squares_of(pieces[p].cell);
        }
        // The entries' offsets from the pieces and the cells' K (build_interface and the
        // reader call it).
        void number_entries();
        // The area of the grid cell a piece lies in.
        Real cell_area(int piece) const;
        // (BIN) nu = area x pi / K^2, K the entry's cell's own.
        Real measure(int e) const;
        // The coordinates of a cell's face as a plane, (s, t) in [0, 1]^2.
        PlaneCoords plane(int cell, int face) const;
    };

    // A region's counts along its three axes: max(1, round(n * extent / largest extent)).
    std::array<int, 3> axis_counts(const Region& r, int n);

    // A rigid placement: the images of the cell's own three unit vectors and of its origin
    // in the world. The default is the identity (the region is already given in the world).
    struct AssemblyPose {
        std::array<Vec3, 3> axes{Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        Vec3 shift{0.0, 0.0, 0.0};
        bool identity() const {
            auto same = [](Vec3 a, Vec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
            return same(axes[0], {1.0, 0.0, 0.0}) && same(axes[1], {0.0, 1.0, 0.0}) && same(axes[2], {0.0, 0.0, 1.0}) &&
                   same(shift, {0.0, 0.0, 0.0});
        }
        Vec3 direction(Vec3 d) const { return d.x * axes[0] + d.y * axes[1] + d.z * axes[2]; }
        Vec3 point(Vec3 p) const { return shift + direction(p); }
    };

    // The region carried to the world by a placement: its box centre and axes, its planes,
    // polygons and rectangles. The identity leaves it as it is.
    Region place_region(const Region& r, const AssemblyPose& pose);

    // One cell as the assembly takes it (docs/implementation.md 5.1, geometry): its region
    // (faces, each with its own two axes) in the cell's own frame, its placement, its own
    // grid (the count n, and the leaves where a face's grid is refined) and K x K direction
    // squares, its blocked set and its in-plane footprint a face. Nothing else of the cell
    // is read.
    struct AssemblyCell {
        Region region;
        AssemblyPose pose;
        // n > 0 gives every face its grid by the rule of section 3 (the largest extent of
        // any face over n); a cell that gives its grid as counts instead gives, by face,
        // the grid cells (n_u, n_v) along its two axes in `grid_counts` and has n = 0.
        int n = 0, K = 0;
        std::vector<std::array<int, 2>> grid_counts;
        // By face: the face's polygon in its own (s, t), counter-clockwise, as the cell
        // gives it; empty: the region's (face_polygon_st).
        std::vector<Polygon> face_polygons;
        // By face: where the face lies inside the cell's own opaque content, as convex
        // polygons in the face's (s, t), within the face's polygon; empty for none.
        std::vector<ConvexSet> blocked;
        // By face: the cell's in-plane footprint (unified geometry), as convex polygons in
        // the face's (s, t); empty for none at all.
        std::vector<ConvexSet> footprint;
    };

    // Faces, parts, open supports, pieces and entries of the cells (section 3): from the
    // cells' placements and geometry alone: each face's grid is the cell's own. `n` and `K` of
    // the result (the run's defaults) are left 0 for the caller.
    //
    // A shared part has the same pieces on both sides: each piece is one connected component
    // of a leaf of one cell's face, a leaf of the other's and the part's open support, cut by
    // the lines of both faces (section 3, common pieces); the two sides of a piece have one
    // area and are each other's `twin`.
    Interface build_interface(const std::vector<AssemblyCell>& cells, const ClassMerger& merger = {},
                              const PieceMaker& maker = {});

    // A piece's neighbours (for the first difference of 6.2): the pieces of the same part on
    // the same cell's face that share an edge of positive length with it (two edges on one
    // line to 1e-12 of the pair's extent, overlapping by more than that), whatever their
    // leaves, with the length shared (in the scene's units), in increasing piece order.
    struct Neighbour {
        int piece = 0;
        Real length = 0.0;
    };
    std::vector<std::vector<Neighbour>> piece_neighbours(const Interface& itf);
    // The same for the pieces of one face of DIFFERENT parts (a part's border is not always a
    // discontinuity of the light: the read joins across it where the light is continuous).
    std::vector<std::vector<Neighbour>> piece_neighbours_across(const Interface& itf);

    // The entry of cell `cell` that holds the face point st (face coordinates) and the
    // direction w (out of the cell if w . normal > 0, else in; the square in the face's own
    // frame), by rule 0.4: exactly one on
    // the open support, -1 outside it (blocked, dropped, outside the face) or for w in the
    // plane. `settled` (if given) is set when rounding left the point on no tile or on
    // several and the nearest tile was taken.
    int find_entry(const Interface& itf, int cell, int face, Vec2 st, Vec3 w, bool* settled = nullptr);
    // The same for a point in space on the face's plane.
    int find_entry_at(const Interface& itf, int cell, int face, Vec3 x, Vec3 w, bool* settled = nullptr);

    // A sparse matrix as triplets: value at (row, column).
    struct Triplets {
        std::vector<int> rows, cols;
        std::vector<Real> vals;
    };

    // The squares (iu + K iv) of a face's own K x K that hold the direction w, and their
    // shares: its square, or, when its square point lies within 1e-12 of an interior
    // boundary of the K x K (between faces turned against each other by a symmetry of the
    // square a rule's points can fall exactly there), the two or four squares that meet
    // there, equally, so that rounding decides nothing.
    std::vector<std::pair<int, Real>> squares_holding(const Frame& f, Vec3 w, int K);
    // The same into `out` (room for 4): the number of squares, with no allocation.
    int squares_holding_into(const Frame& f, Vec3 w, int K, std::pair<int, Real>* out);

    // The direction part of the hand-over across a shared part (section 3.2, Q): out of the
    // face of side a (a_to_b) or of side b, element [k' + K_r^2 k] the share of square k of the
    // sending face (its cell's K_s) that the receiving face names k' (its cell's K_r), from an
    // m x m lattice of midpoints in
    // each sending square. `on_boundary` (if given) counts the lattice points whose image
    // lies within 1e-12 of a square's boundary (settled by the half-open interval rule).
    std::vector<Real> direction_hand_over(const Interface& itf, const Part& part, bool a_to_b, int m,
                                          long* on_boundary = nullptr);

    // (HAND) in entries: out-entry (piece i of c, square k) to in-entry (the twin j of the piece
    // on the other cell, square k'); the position part is the identity: the value is 1
    // (exactly) times the direction part's share of k to k' (m x m lattice); rows are
    // in-entries, columns out-entries; shared parts only.
    Triplets hand_over(const Interface& itf, int m, long* on_boundary = nullptr);

}  // namespace bolt
