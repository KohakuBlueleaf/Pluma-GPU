// The sums of the read's linear rows on an NVIDIA GPU (CUDA, single precision values, double precision field
// sums): the solution's values held on the device for a picture; a block's per-thread ledgers copied as they are
// with the table of where each pixel's rows are; one thread a pixel running row_sum_pixel (row_ledger.hpp).
// Built only with -DBOLT_WITH_CUDA_READ=ON.
#pragma once

#include <cstdint>
#include <memory>

namespace bolt::read_cuda {

    // One thread's ledger (RowLedger's arrays).
    struct ThreadRows {
        const std::int64_t* event_first = nullptr;  // events + 1
        const float* event_scale = nullptr;
        std::int64_t events = 0;
        const std::uint32_t* item_index = nullptr;
        const float* item_weight = nullptr;  // three an item
        std::int64_t items = 0;
    };

    class Device {
    public:
        virtual ~Device() = default;
        // The rows of `pixels` pixels: pixel_rows (PixelRows, `pixels` of them) names the ledger of `threads` and
        // the events of each; field and magnitude (double) and span (float), three a pixel. False (outputs
        // untouched) on a CUDA error, which it prints. Called from one host thread at a time.
        virtual bool sum(int pixels, const void* pixel_rows, int threads, const ThreadRows* rows, double* field,
                         double* magnitude, float* span) = 0;
        // Seconds the device spent (copies and kernels) and bytes copied to it, summed over the calls.
        double seconds = 0.0;
        double bytes = 0.0;
    };

    // The device holding `count` colours (three floats each); null (after a message) when there is no
    // usable GPU or the upload fails.
    std::unique_ptr<Device> make_device(const float* values, std::int64_t count);

}  // namespace bolt::read_cuda
