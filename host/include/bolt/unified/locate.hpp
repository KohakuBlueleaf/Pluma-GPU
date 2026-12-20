// The entry of a unified cell that holds a point of a face and a direction (the rule of
// docs/implementation.md 0.4 on the cell's own pieces): what the framework's builder
// and a reader of a cell's ray part use to turn a line's crossing of a face into an
// entry.
#pragma once

#include "bolt/xport/access.hpp"
#include <vector>

#include "bolt/unified/answer_batch.hpp"
#include "bolt/unified/entries.hpp"

namespace bolt {

    struct EntryLocatorAccess;

    class EntryLocator {
        friend struct xport::Access;
    public:
        // The geometry and the entries must outlive the locator.
        EntryLocator(const CellGeometry& geometry, const CellEntries& entries);

        // The entry holding the face point st of face `face` and the direction w: an
        // OUT-entry when w leaves the cell (w . normal > 0), an IN-entry when it
        // enters; its index in that side's numbering. -1 when no piece holds the point
        // (blocked, dropped, outside the face) or w lies in the face's plane. *out (if
        // given) says the side. A point that rounding left on no piece takes the
        // nearest within numerics().entry_settle of the grid cell's side.
        int find(int face, Vec2 st, Vec3 w, bool* out = nullptr) const;
        // The locator's tables and the entries' (polygons, groups, refs) into a cell's plain-data tables
        // (answer_batch.hpp), whose faces are there already.
        void export_to(AnswerTables* t) const;

    private:
        // The device's stage (frontend/formula/device/operator) makes the grid itself.
        friend struct EntryLocatorAccess;
        EntryLocator() = default;
        struct Face {
            Vec2 lo, hi;
            Frame frame;
            // The pieces of each grid cell (iu + nu * iv).
            std::vector<std::vector<int>> pieces;
        };
        // BOLT_LOCATE_FAST=1 (off by default): the same choice with less work: a polygon's margin is
        // cut short once it is below the settle margin (it can then name no piece), the half-open
        // test is made only where the margin is not negative (it cannot hold elsewhere), and the
        // edges' lengths are kept (by piece, polygon and edge, the same sqrt).
        bool fast_ = false;
        std::vector<std::vector<std::vector<Real>>> lengths_;
        const CellGeometry* geometry_;
        const CellEntries* entries_;
        std::vector<Face> faces_;
    };

}  // namespace bolt
