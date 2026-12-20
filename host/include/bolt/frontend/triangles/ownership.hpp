// Ownership (A4, docs/implementation.md 2): every triangle clipped by the regions, each
// piece owned by one cell; a surface in a face's plane belongs to the cell its front
// side looks out of.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // A piece of one triangle owned by one cell, with its parent's frame and material.
    struct Piece {
        int triangle = -1;
        std::array<Vec3, 3> p;
        Frame frame;
        int material = 0;
        bool two_sided = false;
        int mesh = -1;
        // The plane the parent lies in: triangles of one plane share the number.
        int plane = -1;
        // The face of the region the piece lies in, looking out of it, or -1; its
        // corners in that face's two coordinates. The piece's `frame` and corner order
        // always agree (its front is the side its counter-clockwise normal looks out of):
        // the back of a two-sided surface that lies in a face is a piece of its own, its
        // corners 1 and 2 swapped, one-sided.
        int face = -1;
        std::array<Vec2, 3> st{};
        // A piece of a TWO-SIDED triangle lying in a face (face >= 0) whose other side (the side that faces this
        // cell's interior) is owned by the cell across: that side's piece is the neighbour's (section 2: a two-sided
        // surface in a face is two one-sided surfaces, one for each cell). A line that reaches the face from inside
        // meets nothing of this piece here: it leaves, and the cell across meets the side it owns at distance 0. False
        // for every other piece, and for a two-sided surface whose other side has no cell across (then the cell's own
        // answer for it is as for any back).
        bool back_across = false;
        Real area = 0.0;
    };

    // The cells' pieces where their maker keeps them (a device): the host holds of each cell the pieces it reads
    // itself, those lying in a face or of a material that emits, as Ownership::cells would hold them, and the numbers
    // below.
    class KeptPieces {
    public:
        struct Some {
            // Each piece's place in its cell, ascending, and the piece.
            std::vector<int> place;
            std::vector<Piece> pieces;
        };
        virtual ~KeptPieces() = default;
        // Cell c's pieces are first[c] .. first[c + 1] of all.
        std::vector<int> first;
        std::vector<Some> some;
        // By cell: the sum of the placed content hashes of its pieces not in `some` (triangle_region.hpp), and the
        // materials of all its pieces, ascending.
        std::vector<std::uint64_t> hash;
        std::vector<std::vector<int>> materials;
        // Every piece of a cell, in the cell's frame and two-sided as the cell meets it (met_from_both_sides).
        virtual std::vector<Piece> all(int cell) const = 0;
        // Sets Piece::back_across of the pieces (cell, place).
        virtual void mark_back_across(const std::vector<std::pair<int, int>>& cell_and_place) = 0;
    };

    struct Ownership {
        // The pieces of each region's cell, in the order of the scene's regions.
        std::vector<std::vector<Piece>> cells;
        // Set where the cut's maker keeps the pieces: the cells above are then empty.
        std::shared_ptr<KeptPieces> kept;
        // Per triangle: the area its pieces own, its own area, the area of slivers
        // dropped. Empty where the cut's maker took the account (TriangleCut::accounted).
        std::vector<Real> owned_area, area, dropped_area;
        // The sum of dropped_area.
        Real dropped_sum = 0.0;
        // The area of surface that no cell owns (strips of a triangle outside every
        // region, below UNOWNED_SHARE of it: more is refused by own_scene).
        Real unowned_area = 0.0;
    };

    // The question of the triangles' cut as flat arrays, for a maker of it outside own_scene. A face: the plane its two
    // cells share with the sign that turns its normal outward (a point's distance is sign x normal . (p - point)); the
    // region's own plane (turn x along . (p - base) - half); its outward normal. A region: its faces, and whether it is
    // too thin for the tolerance (a triangle in a plane of its faces is then refused).
    struct CutFace {
        Vec3 normal, point, base, along, outward;
        Real sign = 1.0, turn = 1.0, half = 0.0;
    };
    struct CutRegion {
        int face = 0, faces = 0;
        bool thin = false;
    };
    struct CutScene {
        const Scene& scene;
        std::vector<CutRegion> regions;
        std::vector<CutFace> faces;
        // The tolerance of "in a face's plane", the share of a triangle below which a piece is dropped, and the share
        // of one that no cell may own.
        Real tolerance = 0.0, sliver = 0.0, unowned = 0.0;
    };
    // The answer: the pieces by triangle, region and place in the fan, and by triangle the area kept and dropped.
    struct CutPiece {
        std::array<Vec3, 3> p;
        Real area = 0.0;
        int triangle = -1, region = -1, face = -1, flipped = 0;
    };
    struct TriangleCut {
        std::vector<CutPiece> pieces;
        std::vector<Real> owned_area, dropped_area;
        // Set where the maker has held the areas to the triangles' own itself, none being refused: the two lists above
        // are then empty, and these the sums own_scene takes of them.
        bool accounted = false;
        Real unowned_sum = 0.0, dropped_sum = 0.0;
        // Set where the maker keeps the pieces itself (`pieces` is then empty): gives them, once, from the triangles'
        // plane numbers.
        std::function<std::shared_ptr<KeptPieces>(const std::vector<int>&)> keep;
    };
    using CutMaker = std::function<bool(const CutScene&, TriangleCut&)>;

    // Refuses a scene the specification does not admit (std::invalid_argument, saying
    // why): an albedo outside [0, 1) in a channel (docs/implementation.md 1), or two
    // triangles of one plane facing the same way that overlap with a positive area (one
    // surface given twice, section 2).
    void refuse_invalid(const Scene& scene);

    // Refuses a scene with two regions whose interiors intersect in a positive volume
    // (std::invalid_argument naming both): every surface point has one owner, and two
    // intersecting volumes are not a legal framing. Regions that touch in a face are legal.
    void refuse_overlapping_regions(const Scene& scene);

    // The pieces of every triangle in every region, by exact clipping with the region's
    // planes (after refuse_overlapping_regions). Refuses (std::invalid_argument, naming the
    // triangle and the region face) a scene with a triangle of which more than
    // UNOWNED_SHARE (1e-3) of the area no cell owns: a surface in the empty space, or one
    // that lies in a region's face and looks INTO the region where no region lies across
    // (it belongs to the cell across, the empty space, which owns none: section 2, A3).
    // A two-sided surface lying in a face's plane is two one-sided surfaces: the
    // cell each side looks out of owns that side (a piece whose corners are turned over
    // where it is the back), after the clipping to the region.
    // `grouper`, when given, makes the plane numbers (plane_groups') elsewhere; where it returns false, the threads
    // here do. Where it leaves the list empty it keeps them for `cut` and `none_twice`, which are given the empty list:
    // the threads here make them if one of those declines. `cut`, when given, is asked for the triangles' cut beside
    // the grouping; where it gives none the threads here make it.
    using PlaneGrouper = std::function<bool(const Scene&, std::vector<int>&)>;
    // `none_twice`, when given, is asked for refuse_invalid's search; true: no surface is given twice; false: the
    // threads here search.
    using TwiceCheck = std::function<bool(const Scene&, const std::vector<int>&)>;
    // `size_of`, when given, tells the largest |coordinate| of the triangles' corners, which the threads here look for
    // else.
    using TrianglesSize = std::function<Real(const Scene&)>;
    Ownership own_scene(const Scene& scene, const PlaneGrouper& grouper = {}, const CutMaker& cut = {},
                        const TwiceCheck& none_twice = {}, const TrianglesSize& size_of = {});

    // The plane number of every triangle: triangles whose corners lie in one plane (to
    // plane_group_distance of the scene's extent) share it.
    std::vector<int> plane_groups(const Scene& scene);

    // The face of region r whose plane holds the triangle p and that p looks out of, or
    // -1.
    int face_lying_in(const Region& r, const std::array<Vec3, 3>& p);
    // The same for region `region` of the scene, with the plane of the face it shares with the cell across (one plane
    // for both cells: they reach the same answer, which own_scene's classification is): what a caller that holds the
    // scene asks.
    int face_lying_in(const Scene& scene, int region, const std::array<Vec3, 3>& p);

    // How many cells own the point p of triangle i by the rules of section 2 (the owner
    // in *owner); -1 when p lies on a region's boundary that the triangle crosses (a
    // null set).
    int point_owner_count(const Scene& scene, int i, Vec3 p, int* owner);

}  // namespace bolt
