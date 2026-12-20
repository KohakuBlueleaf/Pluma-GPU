#pragma once
#include "deposit.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"

namespace bolt::read2 {
    struct LampLog {
        struct Landing {
            std::vector<int> key;
            int entry;
            Colour power;
        };
        std::vector<Delta> flux;
        std::vector<std::pair<Colour LampLedger::*, Colour>> book;
        std::vector<Landing> landings;
        std::vector<std::pair<size_t, Colour>> after;
        LampLedger counts;
    };
}  // namespace bolt::read2
