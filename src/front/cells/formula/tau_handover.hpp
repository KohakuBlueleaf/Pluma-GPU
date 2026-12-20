// The hand-over of tau's product to the operator stage, on the device (private to frontend/formula/device). This header
// is the contract between the two stages: tau's side fills `TauDeviceProduct` from buffers it KEEPS instead of
// downloading and freeing them; the operator stage (device/operator, `OperatorMaker::make_from_device`) reads it and
// makes from it the columns of S_x, S_z, E_x, E_z with their moments, B_x and B_z and the first rays. Plain structures,
// no kind's headers: both stages include it.
//
// The numbering is tau's own (tau_types.hpp): the batch's cells side by side in the order of the cells given to both
// stages. A NODE is a source: in each cell the in-entries first, then the leaving states (`nin + nL` nodes a cell; the
// cell's first node is `node_base`). An ARRIVING STATE is numbered from `arrive_base`; a LEAVING STATE from
// `leave_base`. A slot's destination is LOCAL to its cell: an arriving state `d < nA`, or the out-entry `o` as `nA +
// o`.
//
// For every pointer: its element type, its length, its order, which of tau's present buffers it is (tau_back.cu
// `run_back` and tau_driver.cpp `compute_tau_device`, at 7ed1190), and whether tau has it on the device today
// ("device") or only as a host vector or table ("host": then the keeping call uploads it once).
#pragma once

#include <vector>

namespace bolt::tau_handover {

    // One record of the law's leaving lines, as tau's `TauLawRec` (tau_types.hpp): the weight times the line's weight
    // summed by (from_entry, a, l).
    struct TauLawD {
        int l;           // GLOBAL leaving state (tau's numbering: cell's `leave_base` + the cell's own number)
        int a;           // GLOBAL arriving state (`arrive_base` + own)
        int from_entry;  // 1: the arrival came from an in-entry's line (a term of B_x), 0: from inside (B_z)
        float v[3];      // the sum of w * the line's weight, three channels
    };
    static_assert(sizeof(TauLawD) == 6 * sizeof(float), "TauLawD is tau's TauLawRec: l, a, from_entry, v[3]");

    struct TauDeviceProduct {
        // counts over the batch
        long nodes = 0, nslots = 0, nstates = 0, nlaw = 0;

        // ---- the columns' slots (the sums G handed out): a node's destinations ----
        // int[nodes + 1]. The slots of node g are slot_start[g] .. slot_start[g + 1] - 1, in the order tau made them
        // (the arrivals' and exits' lists of the host's `Column` are these split stably by destination). tau: `h_start`
        // in run_back, a HOST vector; keep it on the device (an upload of the nodes + 1 ints).
        const int* slot_start = nullptr;
        // int[nslots]: the slot's LOCAL destination (see above). tau: `g_dest`, device.
        const int* slot_dest = nullptr;
        // float[nslots]: the transfer handed out (the host's arrive_tau / out_tau). tau: `slot_tau`, device.
        const float* slot_tau = nullptr;
        // float[5 * nslots]: the slot's first moments (MOMENTS = 5, the slot's own five floats in order). tau:
        // `slot_mom`, device.
        const float* slot_mom = nullptr;

        // ---- the nodes ----
        // float[nodes]: the element's exact measure (the column's `nu` where positive). tau: `H.exact` (host; uploaded
        // as `d_exact` inside run_back and freed there).
        const float* node_exact = nullptr;
        // float[5 * nodes]: the mean place of all the element's lines (the host's Column::mean). tau: `n_mean`, device.
        const float* node_mean = nullptr;
        // unsigned char[nodes]: 1 where the node has a line at all (the balance's `active`). tau: `h_active` in
        // run_back, a HOST vector (char).
        const unsigned char* node_active = nullptr;
        // float[2 * nodes]: an in-entry's piece's area centroid (x, y), 0 for a leaving state (the host's
        // Column::exact_mean[0..1], used where the node is active). tau: `H.epiece[..].centroid` through `H.in_piece`,
        // HOST only.
        const float* node_exact_xy = nullptr;

        // ---- the arriving states ----
        // float[nstates] each: the weight that arrived, of it from the in-entries, of it from inside. tau: `d_arrived`,
        // `d_arrived_x`, `d_arrived_z`, device.
        const float* arrived = nullptr;
        const float* arrived_x = nullptr;
        const float* arrived_z = nullptr;
        // float[3 * nstates]: the albedo summed with the arrival weights (a uniform side's B is albedo / arrived). tau:
        // `d_albedo`, device.
        const float* albedo = nullptr;
        // float[3 * nstates]: the first rays summed (the host's first_rays before its division by arrived_x). tau:
        // `d_rays`, device.
        const float* rays = nullptr;
        // float[nstates]: the weight that reached the state (tau's unreached count). Not read by the operator stage;
        // listed so that the call keeps what the hand-over names. tau: `d_reached`, device.
        const float* reached = nullptr;

        // ---- the law ----
        // TauLawD[nlaw], sorted by (from_entry, a, l) (tau's key `from_entry << 62 | a << 31 | l`), summed by that key.
        // tau: `law.laws` (LawRecords, device) before its download `h_laws`.
        const TauLawD* law = nullptr;

        // ---- the cells (host vectors, one value a cell, in the order of the cells) ----
        // The first node, the first arriving state and the first leaving state of each cell in tau's numbering (tau:
        // TauCellDesc node_base, arrive_base, leave_base; `H.desc` on the host, `d_desc` on the device).
        std::vector<int> node_base, arrive_base, leave_base;
    };

}  // namespace bolt::tau_handover
