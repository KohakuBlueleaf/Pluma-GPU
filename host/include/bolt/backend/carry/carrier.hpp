// The carrier (docs/implementation.md 5, 5.1): what takes a world line from one unified
// cell to the next. It is built from the cells' placements and geometry and reads
// nothing else of a cell (no operator, no content, no kind).
//   (a) where a line that travels through the empty space first meets a cell's region
//       (a tree over the regions' boxes in the world), or that it leaves the scene;
//   (b) what lies across a face point: the cell whose coplanar face with the opposite
//       normal holds the point (a shared part: the line leaves one cell and ENTERS the
//       other at the same point), or the empty space.
// A point on an edge between parts of one face is a null set: of the cells that hold it
// the line goes into one chosen by a keyed number (core/keyed.hpp), never by rounding.
#pragma once

#include "bolt/xport/access.hpp"
#include <cstdint>
#include <vector>

#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // Where a world line first meets a cell's region.
    struct CarrierHit {
        int cell = -1;
        // The face it enters by and the point's coordinates in that face of the cell's
        // own frame.
        int face = -1;
        Vec2 st;
        // The world point and the distance along the (unit) line.
        Vec3 point{};
        Real distance = 0.0;
    };

    // What lies across a face point.
    struct Across {
        // The cell entered (-1: the empty space), the face of that cell and the
        // point's coordinates in it.
        int cell = -1;
        int face = -1;
        Vec2 st;
    };

    class Carrier {
        friend struct xport::Access;
    public:
        // The cells (their placements and geometry are read; the cells must outlive the
        // carrier). Regions have disjoint interiors. A cell with no region (the empty
        // space, CellGeometry::has_region() false) is never met: it has no face.
        explicit Carrier(std::vector<const UnifiedCell*> cells);

        int count() const { return static_cast<int>(cells_.size()); }
        // Whether the carrier holds exactly the cells of `v`, by address (a vector moved keeps its
        // buffer: a carrier made on the cells before they were moved into the frame still stands).
        bool stands_on(const std::vector<UnifiedCell>& v) const {
            if (v.size() != cells_.size()) {
                return false;
            }
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (cells_[i] != &v[i]) {
                    return false;
                }
            }
            return true;
        }
        const UnifiedCell& cell(int i) const { return *cells_[static_cast<std::size_t>(i)]; }

        // (a) The first region the world line from o along the unit d meets, the cell
        // `skip` (the one the line has just left; -1: none) left out, or false: the
        // line leaves the scene. Of two regions met at the very same distance (an edge)
        // the one with the lower keyed number: the numbers are a function of `key` and
        // the cell only.
        // `faces_tested` (if given) is added the faces of the regions it tested.
        bool first_region(Vec3 o, Vec3 d, int skip, std::uint64_t key, CarrierHit* hit,
                          long* faces_tested = nullptr) const;

        // Test one region from a channel list, with the same padded box and
        // positive-length chord rule as the tree search.
        bool enter_candidate(int cell, Vec3 o, Vec3 d, Real limit, Real* t, int* face) const;

        // Depth buffer at the actual samples of a directional lattice. An uncovered
        // sample has hit.cell == -1. The key is the one at the empty crossing.
        struct DirectionSample {
            Vec3 direction;
            std::uint64_t key;
            CarrierHit hit;
        };
        bool compact_view() const { return !order_.empty() && order_.size() <= 32; }
        void raster_directions(Vec3 origin, int skip, std::vector<DirectionSample>& samples) const;

        // (b) What lies across the face `face` of cell `c` at the world point p of that
        // face: the cell whose coplanar opposite face holds p (closed), else the empty
        // space. Of several that hold p, one chosen by the keyed number of `key`.
        // `faces_tested` (if given) is added the faces whose polygon it tested.
        Across across(int c, int face, Vec3 p, std::uint64_t key, long* faces_tested = nullptr) const;

        // The cell that holds the world point p strictly inside (every face's plane at
        // more than camera_inside of the region's scale), or -1.
        int inside(Vec3 p) const;

    private:
        friend struct ReadCarrierView;
        struct WorldFace {
            Vec3 point{}, normal{};
            // The face polygon's box in the world.
            Vec3 lo{}, hi{};
            // The (cell, face) pairs lying in the same plane with the opposite normal
            // whose polygons' boxes overlap this one's.
            std::vector<std::pair<int, int>> across;
        };
        struct WorldCell {
            std::vector<WorldFace> faces;
            Vec3 lo{}, hi{};
            Real scale = 0.0;
        };
        struct Node {
            Vec3 lo{}, hi{};
            // A leaf: cells [first, first + count) of order_; else the two children.
            int first = 0, count = 0, left = -1, right = -1;
        };

        int build(int begin, int end);
        // The entry of the line into cell c: the distance and the face; false if the
        // line does not enter it.
        bool enter(int c, Vec3 o, Vec3 d, Real* t, int* face) const;
        std::size_t face_count(int c) const { return world_[static_cast<std::size_t>(c)].faces.size(); }
        // The cells whose tree box meets the box [lo, hi].
        void overlapping(Vec3 lo, Vec3 hi, std::vector<int>* out) const;

        std::vector<const UnifiedCell*> cells_;
        std::vector<WorldCell> world_;
        std::vector<int> order_;
        std::vector<Node> nodes_;
    };

}  // namespace bolt
