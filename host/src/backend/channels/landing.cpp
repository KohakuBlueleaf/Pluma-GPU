#include "bolt/backend/channels/landing.hpp"

namespace bolt {

    Lander::Lander(const Carrier& carrier, const AssembledScene& scene, const Channels& channels)
        : carrier_(&carrier), scene_(&scene), channels_(&channels), owned_(static_cast<std::size_t>(carrier.count())),
          locators_(owned_.data()) {
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (cell.geometry.has_region()) {
                owned_[static_cast<std::size_t>(c)] =
                    std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
            }
        }
    }

    Lander::Lander(const Carrier& carrier, const AssembledScene& scene, const Channels& channels,
                   const std::vector<std::unique_ptr<EntryLocator>>& locators)
        : carrier_(&carrier), scene_(&scene), channels_(&channels), locators_(locators.data()) {
    }

    int Lander::in_entry(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key) const {
        Leaving line;
        line.cell = cell;
        line.face = face;
        line.st = st;
        line.point = point;
        line.direction = direction;
        line.key = key;
        const NextCell next = channels_->next(line, nullptr);
        if (next.cell < 0) {
            return -1;
        }
        const UnifiedCell& c = carrier_->cell(next.cell);
        const int in = locators_[static_cast<std::size_t>(next.cell)]->find(next.face, next.st,
                                                                            c.placement.to_local_direction(direction));
        return in < 0 ? -1
                      : scene_->numbering.in_global[static_cast<std::size_t>(next.cell)][static_cast<std::size_t>(in)];
    }

}  // namespace bolt
