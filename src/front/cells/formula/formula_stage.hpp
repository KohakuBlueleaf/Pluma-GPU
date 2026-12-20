// The formula kind's own stage (S8) on the device, for all the cells of a scene at once, between assemble and
// prepare_operators: the patches (device/patch_*), tau (device/tau) and the operator stage (device/operator), each by
// its device entry, the results put where each cell's `express` finds them (formula_stage_give), so that
// prepare_operators only finishes the cells. The parts are switched on one by one; a part a device entry refuses by
// name is made by the host for the scene (one line says so). Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bolt/frontend/formula/formula_cell.hpp"

namespace bolt {

    struct FormulaStageParts {
        bool patches = false, tau = false, op = false;
        bool any() const { return patches || tau || op; }
    };

    // "host" (none), "device" (all three) or a list of "patches", "tau", "operator" separated by commas; false and the
    // reason in `error` otherwise.
    bool parse_formula_stage_parts(const std::string& text, FormulaStageParts* parts, std::string* error);

    // What the driver measured (seconds of its own wall, a stage after the other) and what it did.
    struct FormulaStageTimes {
        Real patches = 0.0, tau = 0.0, op = 0.0, total = 0.0;
        // Of the whole, the operator stage's reserve (on its own thread: its wall, and what the call waited for it),
        // what was given back at the end, and the device pool's high marks (MiB) of the three stages.
        Real reserve = 0.0, reserve_wait = 0.0, release = 0.0, pool_used_high = 0.0, pool_reserved_high = 0.0;
        int cells = 0;
        // What each part was made by ("device", "host" where the device refused it or it was not asked for).
        std::string patches_by = "host", tau_by = "host", op_by = "host";
        // The one line of a refusal, if any.
        std::string refusal;
        // The laps of the stage, in the order they ran: the driver's own (views, room, release, give), and each part's
        // own report (patches' prefill, tau's host parts and kernels, the operator's times), in seconds, named
        // "part.lap". The order of the operator stage's reserve is `reserve_mode` ("early", "bounds" or "late").
        std::vector<std::pair<std::string, Real>> laps;
        // The wall of what was given back on its thread (set when the hold is let go and the thread is joined).
        std::shared_ptr<Real> release_wall;
        std::string reserve_mode;
    };

    // Makes the asked parts for every formula cell of `cells` (the assembly's entries beside them). The result holds
    // what the cells' shapes need to live until prepare_operators has returned: keep it until then.
    std::shared_ptr<void> formula_stage(const std::vector<UnifiedCell>& cells, const std::vector<CellEntries>& entries,
                                        const FormulaStageParts& parts, FormulaStageTimes* times);

}  // namespace bolt
