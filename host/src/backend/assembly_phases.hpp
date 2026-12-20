// Private timing data for one invocation of assemble. No global counters or changes
// to the persisted interface or table.
#pragma once

#include <chrono>
#include <cstdlib>
#include "bolt/backend/interface/interface.hpp"

namespace bolt::assembly_phases {
    inline bool enabled() {
        const char* v = std::getenv("BOLT_ASSEMBLY_PHASES");
        return v && v[0] == '1' && !v[1];
    }
    using Clock = std::chrono::steady_clock;
    inline double ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    struct InterfaceTimes {
        double grids, shared, exposed, supports, cuts, pieces, twins, number;
    };
    Interface build(const std::vector<AssemblyCell>& cells, InterfaceTimes& times, const ClassMerger& merger = {},
                    const PieceMaker& maker = {});
}  // namespace bolt::assembly_phases
