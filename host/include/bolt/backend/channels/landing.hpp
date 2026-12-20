// Where a line lands one cell-to-cell step after it leaves a cell (docs/implementation.md 5.2,
// the landing rule): the in-entry of the next cell that holds the line's point and direction, by
// the channels' own step. The share of the light that must arrive as a line (content finer than
// the entries, ray_part.hpp Answer::Fine) is asked of the in-entry a line lands on.
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    class Lander {
    public:
        // The carrier, scene and channels must outlive this.
        Lander(const Carrier& carrier, const AssembledScene& scene, const Channels& channels);
        Lander(const Carrier& carrier, const AssembledScene& scene, const Channels& channels,
               const std::vector<std::unique_ptr<EntryLocator>>& locators);

        // The global in-entry that a line lands on after it leaves the cell `cell` by the face
        // `face` at the face point `st` (the world point and the unit world direction, the
        // line's key for the step's own tie rule); -1 where it lands on no entry (the sink, the
        // empty space, a point no piece holds).
        int in_entry(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key) const;

    private:
        const Carrier* carrier_;
        const AssembledScene* scene_;
        const Channels* channels_;
        std::vector<std::unique_ptr<EntryLocator>> owned_;
        const std::unique_ptr<EntryLocator>* locators_;
    };

}  // namespace bolt
