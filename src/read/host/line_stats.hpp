// The research record of the lines (counting build only, docs/research/rounds/05-ray-cores.md): what each walk line and each visibility line did
// (programs/params.cuh LineRecord), gathered after every launch, and the time of each launch against the lines it held.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/read/programs/params.cuh"

namespace bcu {

    class LineStats {
    public:
        enum Kind : int { CAMERA = 0, LATER, VISIBILITY, KINDS };

        // The device's record array holds `lines` lines or segments (grown when a launch needs more).
        unsigned* device(std::size_t lines);

        // Zeroes the record of the next launch of `lines` threads and starts its timer.
        void before(std::size_t lines, cudaStream_t stream);
        // Stops the timer, takes the record of the first `active` threads (the walk's lines or the visibility segments) and keeps them.
        void after(bool visibility, std::size_t active, std::size_t launched, cudaStream_t stream);

        // Prints the quantiles of each quantity of each kind; writes the launches (kind, lines, ms) to `launches_csv` when it is not empty.
        void report(std::FILE* out, const std::string& launches_csv) const;

    private:
        struct Launch {
            int kind;
            long long lines;
            float ms;
        };
        unsigned* record_ = nullptr;
        std::size_t capacity_ = 0;
        cudaEvent_t start_ = nullptr, stop_ = nullptr;
        std::vector<unsigned> values_[KINDS][bcu::LR_COUNT];
        std::vector<Launch> launches_;
        // The warps of the walk launches (round 27): a warp is 32 consecutive threads of a launch. By passes (optixTrace calls of the line) and by cycles of the thread's whole program: the sum
        // over the lines, the sum over the warps of the warp's largest, and for each pass k the lanes still walking in the warps that have a pass k.
        static constexpr int PASSES_MOST = 40;
        unsigned long long warps_ = 0, lines_ = 0, sum_passes_ = 0, sum_most_passes_ = 0, sum_cycles_ = 0, sum_most_cycles_ = 0;
        unsigned long long by_passes_[PASSES_MOST + 1] = {}, walking_[PASSES_MOST + 1] = {}, warps_at_[PASSES_MOST + 1] = {};
        struct WarpLaunch {
            long long lines, warps;
            float lanes_by_cycles;
        };
        std::vector<WarpLaunch> warp_launches_;
    };

}  // namespace bcu
