#pragma once
#include "bolt/unified/answer_light.hpp"
#include "src/kept/field_read/ray_tail.hpp"

namespace bolt::read2 {
    // Compare the guarded RADIANCE table with the optional LIGHT export.
    // A class is assigned only if all flagged pieces have the same proof.
    inline std::shared_ptr<const AnswerTables> classify_pieces(const UnifiedCell& c, const AnswerTables& t,
                                                               TailCell& cell) {
        const auto guarded = [](const auto& p) { return (p.flags & AnswerTables::HOST_MEETING) != 0; };
        const auto count = std::count_if(t.pieces.begin(), t.pieces.end(), guarded);
        if (!count)
            return {};
        answer_detail::Support support;
        answer_detail::LightExport scope(support);
        auto alt = c.rays.tables();
        if (!alt || !alt->covered || alt->pieces.size() != t.pieces.size())
            return {};
        if (support.mask.factor > 0)
            cell.reason = TailCell::Mask;
        else if (support.glass.ior > 0)
            cell.reason = TailCell::Glass;
        else if (c.source.toward && std::none_of(alt->pieces.begin(), alt->pieces.end(), guarded))
            cell.reason = TailCell::Emitter;
        else
            cell.reason = TailCell::Other;
        return cell.reason == TailCell::Emitter ? alt : nullptr;
    }
}  // namespace bolt::read2
