// The back end of tau on the device: the records reduced by key, the slot
// graph, the balance and the hand-out (formula_tau.cpp 1479 to 2085), the
// product downloaded as plain arrays (private to frontend/formula/device/tau).
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "tau_buffer.hpp"
#include "tau_host_data.hpp"
#include "tau_walk_run.hpp"

namespace bolt::tau {

    // What the device hands back, by global node / slot / arriving state / cell.
    struct BackOut {
        std::vector<int> slot_start; // by node (+1): the node's slots, the arriving
                                     // states first, then the out-entries
        std::vector<int> slot_dest;  // by slot: the LOCAL destination (arriving state
                                     // d, or nA + out-entry)
        std::vector<float> slot_tau; // by slot: the transfer handed out (the host's
                                     // arrive_tau / out_tau)
        std::vector<float> slot_mom; // by slot: MOMENTS floats
        std::vector<float> node_sink, node_loss, node_loss_weight, node_lr; // by node
        std::vector<float> node_sink_mom, node_loss_mom,
            node_mean; // by node: MOMENTS floats each
        std::vector<char> node_active;
        // by arriving state
        std::vector<float> arrived, arrived_x, arrived_z, albedo,
            reached; // albedo: 3 floats
        std::vector<int> x_ops, z_ops, x_nt, z_nt;
        std::vector<float> rays, allowance; // rays: 3 floats a state
        // by cell
        std::vector<int> sweeps, stop, components, components_raw, components_unequal, note_code, note_sweeps;
        std::vector<float> residual_before, residual, factor_min, factor_max;
        std::vector<std::string> note;
        std::vector<std::vector<std::pair<int, float>>> choice;
        std::vector<int> cell_comp_first, cell_comp_count;
        long long triples_in = 0, triples_reduced = 0, slots = 0;
    };

    // The device buffers the hand-over keeps (device/tau_handover.hpp): the product as it stands on the device when the
    // back end has made it, which `run_back` hands over instead of freeing.
    struct BackKept {
        DeviceBuf<int> slot_start, slot_dest;
        DeviceBuf<float> slot_tau, slot_mom, node_exact, node_mean;
        DeviceBuf<char> node_active;
        DeviceBuf<float> arrived, arrived_x, arrived_z, albedo, rays, reached;
        // the tables that the finiteness test reads besides (by node; MOMENTS floats for the sink's moments)
        DeviceBuf<float> node_sink, node_loss, node_sink_mom;
    };

    // Consumes the records (they are freed as soon as they are reduced). With `kept` the buffers of the hand-over are
    // moved into it.
    // `tables` false: the tables of the product are not downloaded (only the numbers of the cells: the sweeps, the
    // stops, the residuals, the components, the factors); `on_slots` is called with the number of slots as soon as the
    // triples are reduced (before the balance).
    BackOut run_back(const TauHostData& H, WalkRecords* rec, BackKept* kept = nullptr, bool tables = true,
                     const std::function<void(long long)>& on_slots = {});

    // The finiteness test of the product on the device (tau_finite.hpp, the host's test of the columns and of B): sets
    // `flag` (one int, 1 at the start) to 0 where a number the operator reads is not finite. `law` are the records of
    // the law's lines (TauLawRec: l, a, from_entry, v[3]), `nodes` the number of nodes, `exact_positive` is read from
    // `kept->node_exact`.
    void launch_finite_check(const BackKept& kept, const void* law, long long nlaw, int nodes, long long nslots,
                             int nstates, int* flag);

} // namespace bolt::tau
