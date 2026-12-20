// Geometry batches for the look-up picture. One ready packet per sample, in
// the same depth-first order as Reader::sample_meeting. The host owns each
// sample's callback state and row order until it is collected by its pixel.
#pragma once

#ifdef BOLT_CUDA_READ
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/read/row_ledger.hpp"
#include "src/kept/relation/geometry.hpp"

namespace bolt::gpu_read {
    // One geometry upload per picture, also used by the carrier comparison.
    kept_gpu::Storage walk_geometry(const Carrier& carrier);

    struct WalkSample {
        FirstMeeting meeting;
        int line = 0;
        ReadStats stats;
        LookupTally tally;
        Colour light{};
        RowLedger rows;

        void append_rows(RowLedger& ledger) const;
    };

    struct WalkCounts {
        long long content = 0, device_content = 0, outgoing = 0, passes = 0, empty = 0, mirrors = 0;
    };

    class Walks {
    public:
        explicit Walks(const Carrier& carrier);
        void run(const Reader& reader, std::vector<WalkSample>& samples, const RowValues& values);
        void report(const ReadStats& total) const;

    private:
        void trace(const kept_gpu::Query* queries, kept_gpu::Hit* hits, int n);
        const Carrier& carrier_;
        kept_gpu::Storage storage_;
        std::unique_ptr<kept_gpu::Device, decltype(&kept_gpu::release)> device_{nullptr, kept_gpu::release};
        bool check_ = false;
        long long batches_ = 0, queries_ = 0, device_queries_ = 0, samples_ = 0, covered_ = 0;
        long long geometry_errors_ = 0, crossing_errors_ = 0;
        double seconds_ = 0;
        WalkCounts counts_;
    };
}  // namespace bolt::gpu_read
#endif
