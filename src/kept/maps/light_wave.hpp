#pragma once
#include "bolt/unified/answer_batch.hpp"

namespace bolt::read2 {
    struct LightInput {
        int cell = -1, face = -1;
        Vec2 st{};
        Vec3 direction{};
        Colour power{};
        std::uint64_t key = 0;
    };
    using LightTables = std::vector<std::shared_ptr<DeviceAnswerTables>>;
    void light_wave(const LightTables&, const std::vector<LightInput>&, AnswerBatchOut&);
}  // namespace bolt::read2
