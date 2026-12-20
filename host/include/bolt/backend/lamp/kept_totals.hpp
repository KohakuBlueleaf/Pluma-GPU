#pragma once

#include "bolt/core/colour.hpp"

namespace bolt {
    // Weighted public ledger and unweighted public/private kept shares.
    struct KeptTotals {
        Colour emitted{}, dropped{}, kept{}, landed{}, absorbed{}, sink{}, cut{}, unresolved{}, lost{}, laid{};
        Colour g_kept{}, h_kept{};
    };
}  // namespace bolt
