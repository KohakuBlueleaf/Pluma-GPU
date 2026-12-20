// The public face of tau on the device: the host's compute_tau for a batch of
// cells (private to frontend/formula). The result of cell i is what
// `detail::compute_tau` would return for it (the same Tau, in the host's own
// structures).
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include <memory>

#include "../tau_handover.hpp"
#include "frontend/formula/formula_tau.hpp"

namespace bolt::tau {

    // The inputs of the host's compute_tau for one cell, by pointer (all must
    // outlive the call).
    struct TauCellInput {
        const bolt::UnifiedCell* lines = nullptr;
        const bolt::Scene* scene = nullptr;
        bolt::Vec3 world_origin{};
        const bolt::detail::PatchSet* patches = nullptr;
        const std::vector<bolt::Piece>* pieces = nullptr; // in the cell's frame, as State::pieces
        const bolt::CellEntries* entries = nullptr;
        const bolt::FormulaCounts* counts = nullptr;
        const bolt::LobeBudgetFn* lobe = nullptr; // null: the law gives no budgets
        const bolt::EventStartFn* start = nullptr;
    };

    // What the call measured (device milliseconds by kernel name, host milliseconds
    // of the parts between the kernels, peak device bytes) and what it counted.
    struct TauDeviceReport {
        struct Kernel {
            std::string name;
            long launches = 0;
            float ms = 0.0f;
        };
        std::vector<Kernel> kernels;
        std::vector<std::pair<std::string, float>> host_ms;
        float wall_ms = 0.0f;
        std::size_t peak_device_bytes = 0;
        // the calls of the device's pool in the call and the host's time in them
        long allocations = 0, releases = 0;
        float allocation_ms = 0.0f;
        long long lines = 0, crossings = 0, segments = 0, arrivals = 0, law_lines = 0, triples = 0, reduced = 0;
    };

    // The tau of every cell, one batch for all of them. Throws (by name) for
    // content the device does not read yet. Resets the clocks of tau_buffer.hpp at
    // its start and puts them in `report` at its end.
    std::vector<bolt::detail::Tau> compute_tau_device(const std::vector<TauCellInput>& cells,
                                                      TauDeviceReport* report = nullptr);

    // The product of tau as it stands on the device (device/tau_handover.hpp), kept: `owner` holds the device buffers
    // that the pointers of `product` name, and frees them with the last copy.
    struct TauKept {
        bolt::tau_handover::TauDeviceProduct product;
        std::shared_ptr<void> owner;
    };

    // Gives the pool's blocks back to the system (the pool keeps what tau took, for the next call, until this is
    // called).
    void tau_release_pool();

    // The same call, keeping the buffers of the hand-over instead of freeing them (the host `Tau` is filled as always).
    std::vector<bolt::detail::Tau> compute_tau_device_kept(const std::vector<TauCellInput>& cells,
                                                           TauDeviceReport* report, TauKept* kept);

    // THE ENTRY THE FRAME CALLS: tau's product on the device, the scalars, a finiteness flag, no table brought down.

    // The numbers that give the operator's room, known before the balance.
    struct TauCounts {
        long long nodes = 0, nslots = 0, nstates = 0, nlaw = 0;
    };

    // The room of the call taken early (tau_take_room): what was made from the cells' inputs alone and the pool's room.
    // Opaque; hand it to the call through TauProductOptions::early.
    std::shared_ptr<void> tau_take_room(const std::vector<TauCellInput>& cells, double* seconds = nullptr);

    // Takes `bytes` of room in the pool, and gives them back to it at once (the call's own blocks are cut from it);
    // safe to call from a thread of its own, once, before the call.
    void tau_reserve_room(std::size_t bytes);

    struct TauProductOptions {
        // Called once, from the thread that calls, when the counts are known: after the law, before the back end's
        // balance.
        std::function<void(const TauCounts&)> on_counts;
        // From tau_take_room (the same cells); without it the call takes its room itself, beside the flattening.
        std::shared_ptr<void> early;
        // For the check only: one number of the product is made not finite on the device before the flag is made.
        bool inject_non_finite = false;
    };

    struct TauProduct {
        TauKept kept;
        // One `Tau` a cell with the scalars filled (the ledger's and the law's numbers, the balance's sweeps, stop,
        // residuals, components and factors, the response's fault) and NO table: the columns and matrices are empty.
        // `table_fault` holds the response's fault only; the kind's hard tests over the tables are not made on this
        // entry.
        std::vector<bolt::detail::Tau> scalars;
        bool finite = true; // made on the device over the tables the operator reads (tau_finite.hpp)
        TauCounts counts;
        float counts_ms = 0.0f; // from the start of the call to the callback
    };

    TauProduct compute_tau_device_product(const std::vector<TauCellInput>& cells, TauDeviceReport* report = nullptr,
                                          const TauProductOptions& options = {});

} // namespace bolt::tau
