// The operator stage of the formula kind's cells on the device (private to frontend/formula/device/operator): what the
// host hands it (the cells' tables, by pointer), what it gives back (the cell's `Operator`, `Correction`, neighbour
// table and locator in the host's own structures), and the report of its time and memory. One call makes all the cells
// it is given; there are two entries: `make_from_host` takes tau's tables from the host's `Tau` (packed in parallel
// straight into page-locked arrays that go up), `make_from_device` takes them from tau's device arrays
// (`TauDeviceProduct`).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "operator_batch.hpp"
#include "frontend/formula/formula_correction.hpp"
#include "frontend/formula/formula_operator.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt::detail::op_device {

    struct DeviceReport {
        std::vector<KernelStat> kernels;
        DeviceTimes times;
        long peak_bytes = 0;
        int chunks = 0;
        DeviceCounts counts;
        long records = 0, segments = 0;
        // Of the blocks' grouping: the blocks whose columns were not in the order of their groups (the host's stable
        // sort made them).
        long regrouped = 0;
        float wall = 0.0f;
    };

    // One query of the locator: a face point and a direction.
    struct LocateQuery {
        int face = 0;
        float s = 0.0f, t = 0.0f;
        float w[3] = {0.0f, 0.0f, 0.0f};
    };

    // One cell: the host's tables (all by pointer, alive during the call). `tau` is read by the host-fed entry only.
    struct HostCell {
        const Tau* tau = nullptr;
        const PatchSet* patches = nullptr;
        const CellEntries* entries = nullptr;
        const CellGeometry* geometry = nullptr;
        const std::vector<LocateQuery>* queries = nullptr;
    };

    struct CellProduct {
        Operator op;
        std::shared_ptr<const Correction> correction;
        std::vector<Colour> neighbours;
        std::shared_ptr<const EntryLocator> locator;
        // The locator's answers to the queries: the entry, and 1 where it is an out-entry.
        std::vector<int> found;
        std::vector<char> outs;
    };

    // What bounds tau's tables before tau is made: its slots, arriving states and law records (the counts of its
    // product).
    struct TauBounds {
        long nslots = 0, nstates = 0, nlaw = 0;
    };

    class OperatorMaker {
    public:
        // `mode`: which of the stage's host arrays are page-locked (operator_pin.hpp): none by default (a caller that
        // calls once), all for a caller that calls many times; `bulk`: with BULK, the smallest array (bytes) that is.
        explicit OperatorMaker(long max_records = 24000000, PinMode mode = PinMode::NONE,
                               std::size_t bulk = std::size_t{32} << 20);
        ~OperatorMaker();
        // The tau tables from the host's `Tau`.
        std::vector<CellProduct> make_from_host(const std::vector<HostCell>& cells, DeviceReport* report);
        // The tau tables from tau's device arrays; `cells` give the patches, entries and geometry (tau of a cell is not
        // read).
        std::vector<CellProduct> make_from_device(const std::vector<HostCell>& cells, const TauDeviceProduct& tau,
                                                  DeviceReport* report);

        // The room a call needs: from the host's tables (host-fed, exact: tau's columns are counted) or from the cells'
        // patches, entries and geometry with tau's tables bounded by `bounds` (device-fed; the records of the products
        // B S at most 16 for an arrival, and never more than the cap).
        Room room_for(const std::vector<HostCell>& cells, bool exact_tau, const TauBounds* bounds) const;
        // Starts the device, takes the room into the device's pool and the page-locked arrays, so that a call only
        // computes; may be called early on a thread of its own (nothing else of the maker may run meanwhile). A call
        // that needs more takes more.
        void reserve(const Room& room, bool host_fed, DeviceReport* report);
        // Gives back the page-locked arrays and the device's pool: for when the product is down.
        void release();
        DeviceHeld held() const;
        struct Impl;

    private:
        std::unique_ptr<Impl> impl_;
    };

    // tau's device product made from the host's `Tau` and uploaded (tau gives none yet): what the device-fed entry
    // takes, in tau's layout. It stands in for tau's own arrays in the check; its upload is not part of the entry's
    // time.
    class EmulatedTau {
    public:
        explicit EmulatedTau(const std::vector<HostCell>& cells);
        ~EmulatedTau();
        EmulatedTau(const EmulatedTau&) = delete;
        EmulatedTau& operator=(const EmulatedTau&) = delete;
        const TauDeviceProduct& product() const { return product_; }

    private:
        TauDeviceProduct product_;
        std::vector<void*> blocks_;
    };

    // A correction's private state as flat arrays, to compare two of them (the host's and the device's).
    struct CorrectionFlat {
        int nin = 0, nl = 0, na = 0, nout = 0;
        long stored = 0;
        float residual = 0.0f;
        std::vector<float> nu_in, nu_in_hat, nu_l, nu_l_hat, first_rays;
        std::vector<StencilD> in_stencil, l_stencil;  // 4 an in-entry, 5 a leaving state
        std::vector<float> in_width, in_reach, l_width, l_reach;
        std::vector<char> l_fitted;
        std::vector<int> fit_count, fit_q;
        std::vector<float> fit_c;  // 4 a member
        // The four tables sx, ex, sz, ez: rows, columns, five moments an entry.
        std::vector<int> row[4], col[4];
        std::vector<float> mom[4];
    };
    CorrectionFlat flatten(const Correction& correction);

}  // namespace bolt::detail::op_device
