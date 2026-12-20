#pragma once
#include "bolt/backend/lamp/kept_totals.hpp"

// R2 whole-device publication for the bulk GPU sweep (behind BOLT_KEPT_SWEEP=1).
// Replaces host scatter + finish + publication (kept_publish.hpp / publish.cuh)
// in one device pipeline:
//   - resolves winning pass per unknown (host patch > final > pilot) on device,
//   - builds device-only DeviceRelation CSRs for G (by_source + by_target),
//     crossings (by_source), and private incidents (by_target, receiver >= entry_count),
//   - computes kept / lost / landed accounting on device (account_g),
//   - extracts flat straight_inc (when flight == true) without 200K host vectors.

#include "bolt/backend/solve/device_relation.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "resident.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <vector>

namespace bolt::resident::sweep {

    struct PreparedDownload;
    struct RegisteredOutputs;
    std::shared_ptr<PreparedDownload> prepare_download(int unknowns, bool want_flight, bool reduced);

    // Device-resident pass output kept alive at the end of sweep::run_pass.
    struct PassDeviceOutput {
        const Entry* d_rows = nullptr;      // contiguous per origin [r.first, r.first + r.count)
        const Result* d_results = nullptr;  // length n, indexed by active slot z
        const int* d_active = nullptr;      // length n, maps z -> index in d_all_origins
        int n = 0, folded_rows = 0;
    };

    // Flat host patch payload for the small (<1%) subset of origins redone on host
    // (Follower retries, stopped mixed beams, private sources, missing-channel patches).
    struct PatchLedger {
        Colour dropped, absorbed, cut, unresolved, sink, lost, laid;
    };
    struct HostPatchInput {
        std::vector<PatchLedger> ledger;
        std::vector<int> raw_start;
        std::vector<Entry> raw_entries;
        std::vector<int> unknowns;   // length P: global unknown id g of each patched origin
        std::vector<int> row_start;  // length P + 1
        std::vector<Entry> row_entries;
        std::vector<int> cross_start;  // length P + 1
        std::vector<Entry> cross_entries;
        std::vector<int> inc_start;  // length P + 1 (already filtered receiver >= entry_count)
        std::vector<Entry> inc_entries;
        std::vector<int> straight_start;  // optional length P + 1 (when want_flight == true)
        std::vector<Entry> straight_entries;
        std::vector<Colour> kept;  // length P: kept[g] override for each patched unknown
    };

    // Small additive Row delta for device-complete missing-channel origins (r.stopped == 0):
    // Crossing/Incident/Straight stay 100% on device; only the 1-3 missing Row entries are merged on device.
    struct AdditiveRowPatch {
        std::vector<int> unknowns;       // length A: global unknown id g
        std::vector<int> row_start;      // length A + 1
        std::vector<Entry> row_entries;  // sorted unique by receiver within each unknown
    };

    struct PublishInput {
        PassDeviceOutput pilot;
        PassDeviceOutput final_pass;
        const Origin* d_all_origins = nullptr;            // device: indexed by active[z]
        const char* d_incoming = nullptr;                 // device: length unknowns (1 iff SIDE_IN)
        const std::vector<char>* h_incoming = nullptr;    // optional host fallback if d_incoming == nullptr
        const HostPatchInput* host_patches = nullptr;     // optional (<0.1% stopped/retried origins)
        const AdditiveRowPatch* additive_rows = nullptr;  // optional missing-channel additive Row deltas
        int unknowns = 0;
        int entry_count = 0;
        bool want_flight = false;
        bool want_landed = false;
        const Real* entry_measure = nullptr;
        const int* column_start = nullptr;
        const Entry* column_entries = nullptr;
        const std::vector<Real>* exit_scale = nullptr;
        const std::vector<char>* by_lines = nullptr;
        cudaStream_t stream = nullptr;
        PreparedDownload* download = nullptr;
        size_t column_count = 0;
        const DeviceRelation* base_target = nullptr;
        const std::vector<int>* excluded_sources = nullptr;
    };

    struct PublishOutput {
        KeptTotals totals{};
        std::shared_ptr<const DeviceRelation> device_g;
        std::shared_ptr<const DeviceRelation> device_crossings;
        std::shared_ptr<const DeviceRelation> device_incidents;
        std::vector<int> row_start;
        std::vector<int> col_start;
        std::vector<int> cross_start;
        std::vector<int> inc_start;
        std::vector<Colour> kept;
        std::vector<Colour> lost;
        std::vector<Colour> landed;
        std::vector<Colour> ledger_kept;
        std::vector<RelationValue> straight_inc;
        int g_nnz = 0;
        int cross_nnz = 0;
        int inc_nnz = 0;
        int straight_nnz = 0;
        double resolve_ms = 0.0;
        double csr_ms = 0.0;
        double account_ms = 0.0;
        double copy_ms = 0.0;
        std::shared_ptr<RegisteredOutputs> registration;
    };

    std::shared_ptr<const DeviceRelation> publish_base_target(const PublishInput& in, const TargetReady& ready);
    PublishOutput publish_device(const PublishInput& in, const TargetReady& ready);

}  // namespace bolt::resident::sweep
