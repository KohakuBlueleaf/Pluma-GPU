// What prepare_operators may have made elsewhere than on the host (frontend/triangles/optix makes it on a GPU,
// from the builds it holds there): the receivers' spreads and ray shares under HandOn::NONE, and the builder's
// cells' sparse blocks. The backend knows only this interface.
#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "bolt/backend/channels/bundle_reach.hpp"
#include "bolt/backend/solve/operators.hpp"

namespace bolt {

    // A line that leaves a cell through an exposed part, in the world.
    struct LandingRay {
        Vec3 origin, direction;
    };

    class OperatorMaker {
    public:
        virtual ~OperatorMaker() = default;
        // Whether every build of `built` (by cell, null where none) is one this maker holds.
        virtual bool holds(const std::vector<std::shared_ptr<const BuiltFieldPart>>& built) const = 0;
        // The builds' exits, which may still be on their way to the host, present on return.
        virtual void built_complete() = 0;
        // What finds the channels' lists for the landing rule, when it makes its own (empty: the host).
        virtual BundleLister bundle_reach() = 0;
        // Whether the maker finds by itself where the landing rule's lines go (then no channels are made).
        virtual bool traces() const = 0;
        // By ray the in-entry (global) it reaches first, -1 none.
        virtual std::vector<int> land_rays(const std::vector<LandingRay>& rays) = 0;
        // The landing rule's sums over the columns of the table's `values` values, when the maker holds them (false:
        // the host's). By entry, added onto what is given: reach += sum vals f, column += sum vals,
        // kept += sum vals (1 - f), f = fine[row].
        virtual bool column_sums(std::size_t values, const std::vector<Real>& fine, std::vector<Real>& reach,
                                 std::vector<Real>& column, std::vector<Real>& kept) = 0;
        // After column_sums, by column with reach > 0 and not all_lines: sum M f / denominator (Table::lines_moment).
        virtual void line_moments(const std::vector<Real>& fine, const std::vector<Real>& reach,
                                  const std::vector<char>& all_lines, const std::vector<Real>& denominator,
                                  std::vector<std::array<Real, 4>>& moments) = 0;
        // ops.spread on the out-entries (the hand-over's weighted mean of ops.spread_direct, the table's own
        // spread where nothing is handed over) and ops.shares.slots and .r by cell, under HandOn::NONE.
        virtual void shares(Operators& ops, const AssembledScene& scene, ShareSetting setting) = 0;
        // make_field_part of ops.built[u] with ops.shares.r[u] and ops.exit_fine[u], for every u of `cells`,
        // in their order.
        virtual std::vector<std::shared_ptr<const FieldPart>> parts(const Operators& ops, const AssembledScene& scene,
                                                                    const std::vector<std::size_t>& cells) = 0;
    };

}  // namespace bolt
