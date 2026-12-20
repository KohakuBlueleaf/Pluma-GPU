// The walks of a run as they lie on the device once walked (private to frontend/triangles/optix): what the walk
// (walk_host.cpp) hands to the work that follows it while its arrays are held, the download of the walks by cell
// (device_walks) or the field parts made on the device (device_fields).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"
#include "start_lines.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    struct WalkedRun {
        const std::vector<DeviceWalkCell>* jobs = nullptr;
        cudaStream_t stream = nullptr;
        // The run's numbering (the walk's inputs hold it): cell c's in-entries from entry_first[c], by in-entry its
        // cell. Where its lines start is on the device (run.line_start).
        std::span<const int> entry_first, cell_of_entry;
        int entries = 0;
        std::size_t lines = 0;
        // The device's arrays: the run as launched (its cells, lines, lines' counts and ledgers), the exits made
        // (unordered; each knows its place in its in-entry, `seq`) in a room of `exit_room`, their count on the device
        // (made_count, at most exit_room): the host has not read it, the work that follows reads it on `stream`
        // behind the walks.
        Run run{};
        const Exit* exits = nullptr;
        // On the device, every cell's entry pieces in turn, their starting lines' plans (each its count of strata).
        const LinePiece* line_pieces = nullptr;
        std::size_t exit_room = 0;
        const unsigned long long* made_count = nullptr;
        // The block of the lines' counts and the ledgers (run.exits_after to run.ledgers lie in it).
        const char* out = nullptr;
        std::size_t out_size = 0;
        // The device's memory the walk holds, and the most held at once (the work that follows adds its own).
        std::size_t held = 0;
        std::size_t* peak = nullptr;
    };

    // Walks the cells against `structures`, reading `inputs` (device_walks' checks), and calls `then` with the walks
    // put on the run's stream, not waited for: `then` puts its work behind them on the same stream.
    void walk_cells(const std::vector<DeviceWalkCell>& jobs, const WalkStructures& structures, const WalkInputs& inputs,
                    const FieldBuildCounts& counts, DeviceWalkTimes* times,
                    const std::function<void(WalkedRun&)>& then);

    // The walks by cell (build_field_part's FieldWalks), each in-entry's exits in their order (`seq`).
    std::vector<FieldWalks> download_walks(WalkedRun& run, DeviceWalkTimes* times);

    // After the walks of `run` (`lines` starting lines; its exits in a room of `room`, their count on the device,
    // run.exit_count): each in-entry's exits numbered (`seq`) by starting line, then key; the lines' exits, passes and
    // blocks made running sums, the landed weight summed in that order, each ledger's exits counted. Gives the
    // device's memory it held, in bytes (order_bytes: the same for `entries` in-entries).
    std::size_t order_exits(const Run& run, std::size_t lines, std::size_t room, cudaStream_t stream);
    std::size_t order_bytes(std::size_t entries, std::size_t lines, std::size_t room);

}  // namespace bolt::device_walk
