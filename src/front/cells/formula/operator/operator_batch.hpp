// The flat arrays of the operator stage on the device (private to frontend/formula/device/operator): the cells of one
// launch side by side (Batch), what the device leaves (BatchResult), and what the device-fed entry takes from tau
// (TauDeviceProduct). Plain structures read by operator_host.cpp and operator_kernels.cu alike; the arrays that cross
// to or from the device are page-locked (operator_pin.hpp). Every index inside a cell is the cell's own; every start in
// a list is global in the batch.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../tau_handover.hpp"
#include "operator_pin.hpp"

namespace bolt::detail::op_device {

    // A stencil as the correction holds it.
    struct StencilD {
        int lo, hi;
        float d_lo, d_hi;
    };

    // A cell of the launch: its counts and the first of each of its lists in the batch; `tn0`, `ta0`, `tl0` are the
    // cell's first node, arriving state and leaving state in tau's own numbering (the device-fed entry).
    struct CellDev {
        int K, nin, nl, npatch, npiece, nface, col0, st0, in0, pt0, pc0, fc0;
        int tn0, ta0, tl0;
    };

    // What the host holds of one cell for the stage's counts (phase 0 of the host-fed pack).
    struct CellCount {
        int nin = 0, nl = 0, nout = 0, npiece = 0, nface = 0, npatch = 0;
        long nnb = 0, npv = 0, npoly = 0, nvtx = 0, npn = 0, ngrid = 0, nq = 0;
        long nfit = 0, arr = 0, out = 0, nmx = 0, nmz = 0, records = 0;
    };

    // The cells of one launch, side by side.
    struct Batch {
        int cells = 0;
        Pin<CellDev> cell;
        long ncol = 0, nin = 0, nst = 0, narr = 0, nout = 0, npiece = 0, npatch = 0, nface = 0, ngrid = 0, nfit = 0,
             nnb = 0, npv = 0, npoly = 0, nvtx = 0, npn = 0, nmx = 0, nmz = 0, nq = 0;
        int max_state = 1;  // the most leaving states of a cell (the row bits of a key)
        float settle = 0.0f;
        // tau's tables: columns (in-entries then leaving states of each cell), their arrivals and exits (a start and a
        // length each), B by arriving state, the first rays. Filled by the host (host-fed) or by the device
        // (device-fed: then the host's copies are what came down).
        Pin<int> arr_start, arr_len, out_start, out_len, arr_idx, out_idx;
        Pin<float> arr_tau, out_tau, arr_mom, out_mom, col_nu, col_mean, col_exact;
        Pin<int> mx_start, mx_len, mz_start, mz_len, mx_l, mz_l;
        Pin<float> mx_b, mz_b, first_rays;
        // the patches, the entries, the pieces, the faces: always the host's
        Pin<int> p_lfirst;
        Pin<char> p_uniform, p_box;
        Pin<float> p_area, p_measure, p_emitted, p_frame, p_centroid, p_extent, p_rho;
        Pin<int> p_nb_start, p_nb_len, p_nb, p_pv_start, p_pv_len;
        Pin<float> p_pv;
        Pin<int>
            st_fit_off;  // by leaving state: where its fit list starts (capacity: its patch's neighbours; 0 for a box)
        Pin<int> in_piece, in_square;
        Pin<float> in_measure;
        Pin<int> in_gfirst, in_gcount, out_gfirst, out_gcount;
        Pin<int> pc_face, pc_iu, pc_iv, pc_poly_start, pc_poly_len, pc_nb_start, pc_nb_len;
        Pin<int> poly_vtx_start, poly_vtx_len;
        Pin<float> vtx;
        Pin<int> pn_piece;
        Pin<float> pn_length;
        Pin<float> f_eu, f_ev, f_lo, f_hi, f_frame;
        Pin<int> f_nu, f_nv, f_grid0;
        // queries of the locator: face (global), x y, w (3); the first query of each cell
        Pin<int> q_face;
        Pin<float> q_st, q_w;
        Pin<long> q0;
    };

    // What the device leaves, as flat arrays of the batch.
    struct BatchResult {
        // The products B S: the segments in the order of (column, row); the cell's range of each (2 a cell + 1
        // boundaries).
        long nseg = 0;
        Pin<int> bs_row, bs_col, bs_range;
        Pin<float> bs_val;
        // By arrival record and by exit record: the local column, the moments (5), and for the exits the value (3).
        Pin<int> arr_col_local, out_col_local;
        Pin<float> arr_mom_out, out_mom_out, out_val3;
        Pin<float> first_rays_out;  // by in-entry
        Pin<float> st_area, st_albedo, priv_measure, source, in_nu;
        Pin<char> st_uniform;
        Pin<int> st_leaving_of;
        Pin<char> by_law, emits;
        Pin<float> gap_max, gap_mean;
        // the correction
        Pin<StencilD> in_stencil, l_stencil;
        Pin<float> in_width, in_reach, l_width, l_reach, nu_l, nbt;
        Pin<int> fit_count, fit_q;
        Pin<float> fit_c;  // 4 a member: c0, c1, d0, d1
        Pin<float> residual;
        // the locator
        Pin<int> loc_first, loc_piece;
        Pin<int> q_result;
        Pin<char> q_side;
        long peak_bytes = 0;
    };

    // What the device-fed entry takes of tau's product: the contract of ../tau_handover.hpp.
    using tau_handover::TauDeviceProduct;
    using tau_handover::TauLawD;

    struct KernelStat {
        std::string name;
        int launches = 0;
        float ms = 0.0f;
    };

    // Host seconds spent in each part of a call (the device's kernels are in KernelStat). `context`, `pinned_alloc` and
    // `device_alloc` are what the call spent starting the card, taking page-locked memory and taking device blocks
    // (inside the other parts).
    struct DeviceTimes {
        float pack = 0.0f, upload = 0.0f, layout = 0.0f, download_wait = 0.0f, unpack = 0.0f, converter = 0.0f,
              context = 0.0f, pinned_alloc = 0.0f, device_alloc = 0.0f;
        // thread-seconds of the unpack by part, summed over its threads: the arrival tables and the four blocks, the
        // correction (and the neighbour table), the locator
        float unpack_blocks = 0.0f, unpack_correction = 0.0f, unpack_locator = 0.0f;
    };

    // What a call counted: the chunks of records of the products B S (the cap on the records held at once) and the
    // records.
    struct DeviceCounts {
        int record_chunks = 0;
        long records = 0;
        // What came down, in bytes, by what it is: the blocks' triplets (and the columns of the arrivals and exits),
        // the moments, the neighbour table, the locator's grid and answers, the correction's stencils, widths, reaches,
        // measures and fits, the rest (arrival tables, first rays, sources, the declared measure); and what the layout
        // phase brought (the columns' and B's starts and lengths of a device-fed call).
        long down_blocks = 0, down_moments = 0, down_neighbours = 0, down_locator = 0, down_correction = 0,
             down_rest = 0, down_layout = 0;
    };

    // The sizes a call needs, for the room to be taken before it: counts of the lists of the batch (the cells of one
    // launch) and of tau's tables, and the records of the products B S (the most held at once is `min(records, cap)`).
    struct Room {
        long cells = 0, ncol = 0, nin = 0, nst = 0, narr = 0, nout = 0, npiece = 0, npatch = 0, nface = 0, ngrid = 0,
             nfit = 0, nnb = 0, npv = 0, npoly = 0, nvtx = 0, npn = 0, nmx = 0, nmz = 0, nq = 0, records = 0;
    };

    // What a maker holds: the device's pool (reserved, in use) and the page-locked arrays, in bytes.
    struct DeviceHeld {
        long pool_reserved = 0, pool_high = 0, pinned = 0, plain = 0;
    };

    // The device's persistent state of a maker: its second stream and events, and the device's kept pool.
    class DeviceState {
    public:
        DeviceState();
        ~DeviceState();
        DeviceState(const DeviceState&) = delete;
        DeviceState& operator=(const DeviceState&) = delete;
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

    // In operator_kernels.cu: the device's part of one batch. `tau` null: the tau tables are in the batch (host-fed);
    // else they are made from it on the device. `on_cells(c0, c1)` is called, in order, when the product of the cells
    // c0 .. c1 - 1 is in `out` (page-locked), while the next pieces are still coming down. The records of the products
    // B S are held at most `max_records` at a time (a cell is never split).
    void run_batch(DeviceState& state, Batch& batch, const TauDeviceProduct* tau, BatchResult* out, long max_records,
                   std::vector<KernelStat>* kernels, DeviceTimes* times, DeviceCounts* counts,
                   const std::function<void(int, int)>& on_cells);

    // The result's arrays sized for a call of these counts (page-locked).
    void size_result(BatchResult* out, const Batch& batch, long narr, long nout, long nseg, long nq);

    // The device's context, its pool, its second stream; once (the time it took goes to `times->context`).
    void start_device(DeviceState& state, DeviceTimes* times);

    // The device's start, its pool, and the blocks a call of this room takes, taken into the pool and given back so
    // that the pool keeps them: a call then takes them from the pool. May be called early, on a thread of its own.
    void reserve_device(DeviceState& state, const Room& room, bool host_fed, long max_records, DeviceTimes* times);

    // Gives the pool's memory back to the driver.
    void release_device(DeviceState& state);

    DeviceHeld held_device(DeviceState& state);

}  // namespace bolt::detail::op_device
