// The record of the long lines of a read (the counting build, BCU_WALK_COUNTERS; device/long_lines.cuh): made while the walk runs, the contributions of the lines added when their
// slots are read, written to files at the end. In the normal build every call is nothing.
#pragma once
#include <string>
#include <vector>

#include "src/read/programs/params.cuh"

namespace bcu {

#ifdef BCU_WALK_COUNTERS
    class LongLinesRecord {
    public:
        // Takes the buffers for `batch` slots and puts them in `params`; `follow`: up to three pixels whose deep lines are followed.
        void begin(WalkParams& params, int batch, const std::vector<int>& follow);
        // The contributions of the first `n` slots (before the scatter adds them to the pixels).
        void contributions(const Lines& lines, const Picture& picture, int n, cudaStream_t stream);
        // The slots are read: their numbers start again.
        void clear(int batch, cudaStream_t stream);
        // The tables to stdout and the records to `prefix`_lines.csv and `prefix`_steps.csv.
        void finish(const std::string& prefix);

    private:
        LongLines device_{};
        int batch_ = 0;
        std::vector<float> bucket_light_ = std::vector<float>(LONG_BUCKETS + 1, 0.0f);  // (the last: the camera's lines, not walked)
        std::vector<float> records_light_;
        float total_light_ = 0.0f;
    };
#else
    class LongLinesRecord {
    public:
        void begin(WalkParams&, int, const std::vector<int>&) {}
        void contributions(const Lines&, const Picture&, int, cudaStream_t) {}
        void clear(int, cudaStream_t) {}
        void finish(const std::string&) {}
    };
#endif

}  // namespace bcu
