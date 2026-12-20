// The per-stage report of `--profile`: launches, items, mean items a launch and time (docs/design.md 3).
#pragma once
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace bcu {

    class Profile {
    public:
        // Times a launch (and what it was given to do) between two events on `stream`; call begin before, end after.
        struct Mark {
            cudaEvent_t start, stop;
        };

        // Off, the profile times nothing and never waits for the device (a timed launch is a wait for its end).
        void enable(bool on) {
            enabled_ = on;
        }

        Mark begin(cudaStream_t stream) const {
            Mark m{};
            if (!enabled_) {
                return m;
            }
            cudaEventCreate(&m.start);
            cudaEventCreate(&m.stop);
            cudaEventRecord(m.start, stream);
            return m;
        }

        // `also`: a second stage the launch is counted in too (a part of the first: the launches of one kind of step), where given.
        float end(Mark m, cudaStream_t stream, const std::string& stage, long long items, const char* also = nullptr) {
            if (!enabled_) {
                return 0.0f;
            }
            cudaEventRecord(m.stop, stream);
            cudaEventSynchronize(m.stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, m.start, m.stop);
            cudaEventDestroy(m.start);
            cudaEventDestroy(m.stop);
            add(stage, items, ms);
            if (also != nullptr) {
                add(also, items, ms);
            }
            return ms;
        }

        void print(std::FILE* out) const {
            std::fprintf(out, "%-24s %9s %14s %14s %10s\n", "stage", "launches", "items", "items/launch", "ms");
            for (const Row& r : rows_) {
                const float mean = r.launches ? static_cast<float>(r.items) / static_cast<float>(r.launches) : 0.0f;
                std::fprintf(out, "%-24s %9lld %14lld %14s %10s\n", r.stage.c_str(), r.launches, r.items, fixed(mean, 1).c_str(),
                             fixed(r.ms, 3).c_str());
            }
            for (const Row& r : rows_) {
                std::fprintf(out, "longest launch of %s: %s ms (%lld items)\n", r.stage.c_str(), fixed(r.most, 3).c_str(), r.most_items);
            }
        }

        // A real as text with `places` decimals (printf would promote it to double).
        static std::string fixed(float v, int places) {
            std::ostringstream s;
            s << std::fixed << std::setprecision(places) << v;
            return s.str();
        }

    private:
        struct Row {
            std::string stage;
            long long launches, items;
            float ms;
            float most = 0.0f;       // the longest launch, and the items it had
            long long most_items = 0;
        };
        void add(const std::string& stage, long long items, float ms) {
            Row* row = nullptr;
            for (Row& r : rows_) {
                if (r.stage == stage) {
                    row = &r;
                }
            }
            if (!row) {
                rows_.push_back({stage, 0, 0, 0.0f});
                row = &rows_.back();
            }
            ++row->launches;
            row->items += items;
            row->ms += ms;
            if (ms > row->most) {
                row->most = ms;
                row->most_items = items;
            }
        }
        std::vector<Row> rows_;
        bool enabled_ = true;
    };

}  // namespace bcu
