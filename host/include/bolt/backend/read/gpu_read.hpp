// The read's picture with its linear rows summed on the GPU (row_ledger.hpp, cuda_row_sums.hpp). Chosen by the
// environment: BOLT_GPU_READ=1 keeps the rows and sums them on the device (on the host, by the same function,
// in a build without CUDA or in the fp64 build); BOLT_GPU_READ_CHECK=1 also makes the CPU picture in the same
// process and prints the difference. Off, the read is as it was.
#pragma once

#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "bolt/backend/read/row_ledger.hpp"

namespace bolt::read_cuda {
    class Device;
}

namespace bolt::gpu_read {

    bool enabled();
    bool check_against_cpu();
    // Bytes a set of row ledgers may hold (BOLT_GPU_READ_LEDGER_MB, default 2048).
    std::size_t ledger_budget_bytes();

    // The sums of the rows of blocks of pixels on the device that holds `values` (or on the host), each on a thread
    // of its own while the caller reads the next block.
    class Summer {
    public:
        explicit Summer(const RowValues& values);
        ~Summer();
        Summer(const Summer&) = delete;
        Summer& operator=(const Summer&) = delete;
        // Starts the sum of a block: `ledgers` (by thread) and `table` (by pixel of the block) are read until
        // finish() returns and must not change before.
        void start(const std::vector<RowLedger>& ledgers, const std::vector<PixelRows>& table);
        // Waits for the block started last: field and magnitude (double) and span, three a pixel. False when
        // nothing was started.
        bool finish(std::vector<double>& field, std::vector<double>& magnitude, std::vector<Real>& span);
        bool on_device() const { return device_ != nullptr; }
        // Seconds of the sums (on their own thread), seconds the caller waited in finish(), counts.
        double seconds = 0.0, waited = 0.0;
        long long events = 0, items = 0, overflow = 0;
        // The device's seconds (copies included) and the bytes copied.
        double device_seconds() const;
        double device_bytes() const;

    private:
        void run(const std::vector<RowLedger>& ledgers, const std::vector<PixelRows>& table);
        const RowValues& values_;
        std::unique_ptr<read_cuda::Device> device_;
        std::thread worker_;
        std::vector<double> field_, magnitude_;
        std::vector<Real> span_;
    };

    // Prints the mean and largest absolute and relative differences of a against ref (a picture, three a pixel).
    void report_picture(std::FILE* out, const char* what, const std::vector<Real>& a, const std::vector<Real>& ref);

}  // namespace bolt::gpu_read
