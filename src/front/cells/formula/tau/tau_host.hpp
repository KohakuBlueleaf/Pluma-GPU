// The host's flattening of a batch of cells for the device (private to
// frontend/formula/device/tau): every table the walk and the back end read, in
// the batch's global numbering (tau_types.hpp).
#pragma once

#include <memory>
#include <vector>

#include "tau_device.hpp"
#include "tau_host_data.hpp"

namespace bolt::tau {

    // What is made from the cells' inputs alone, before the flattening and on any thread: the refusal by name, the
    // entry pieces' lattices (the flattening takes them instead of making them again) and the number of lines and
    // pieces (the call's room is sized from them).
    struct TauPre;
    std::shared_ptr<TauPre> prepare_batch(const std::vector<TauCellInput>& cells);
    long long prepared_lines(const TauPre& pre);
    std::size_t prepared_pieces(const TauPre& pre);
    double prepared_seconds(const TauPre& pre);

    // Throws std::invalid_argument naming what the device does not read yet. `pre` (prepare_batch's, consumed) saves
    // the lattices' making.
    TauHostData flatten_batch(const std::vector<TauCellInput>& cells, TauPre* pre = nullptr);

} // namespace bolt::tau
