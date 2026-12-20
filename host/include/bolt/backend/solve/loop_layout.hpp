#pragma once

#include <vector>

namespace bolt {
    namespace resident {
        struct SceneTables;

        // Private field rows precede public entry rows.
        // H covers entries only. Columns and field vectors always use logical IDs.
        inline constexpr int colour_sweeps = 7;
        struct LoopLayout {
            const int* device_f_logical = nullptr;
            // X rows by colour and length, including remote G origins.
            const int* device_x = nullptr;
            int x_end[2][4] = {};
            int h_terms[2] = {};
            std::vector<int> f_logical;  // packed row -> logical receiver
            int f_first = 0;             // number of colour 0 rows
        };

        const LoopLayout* loop_layout(const SceneTables&);
    }  // namespace resident
}  // namespace bolt
