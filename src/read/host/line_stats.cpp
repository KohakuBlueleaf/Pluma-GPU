#include "src/read/host/line_stats.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "src/read/host/profile.hpp"

namespace bcu {

    namespace {

        const char* const NAMES[LR_COUNT] = {"optixTrace calls", "any-hit calls", "partly covered met", "clock64 cycles", "mode",
                                             "any-hit ignored (skipped plane)"};
        const char* const KIND_NAMES[LineStats::KINDS] = {"camera lines", "later walk lines", "visibility lines"};

        const char* const LAUNCH_NAMES[LineStats::KINDS] = {"walk launches", "", "visibility launches"};

        void check(cudaError_t e) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("line stats: ") + cudaGetErrorString(e));
            }
        }

    }  // namespace

    unsigned* LineStats::device(std::size_t lines) {
        if (lines > capacity_) {
            if (record_ != nullptr) {
                cudaFree(record_);
            }
            check(cudaMalloc(reinterpret_cast<void**>(&record_), lines * LR_COUNT * sizeof(unsigned)));
            capacity_ = lines;
        }
        if (start_ == nullptr) {
            check(cudaEventCreate(&start_));
            check(cudaEventCreate(&stop_));
        }
        return record_;
    }

    void LineStats::before(std::size_t lines, cudaStream_t stream) {
        check(cudaMemsetAsync(record_, 0, lines * LR_COUNT * sizeof(unsigned), stream));
        check(cudaEventRecord(start_, stream));
    }

    void LineStats::after(bool visibility, std::size_t active, std::size_t launched, cudaStream_t stream) {
        check(cudaEventRecord(stop_, stream));
        check(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start_, stop_));
        std::vector<unsigned> rows(active * LR_COUNT);
        check(cudaMemcpy(rows.data(), record_, rows.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        long long by_kind[KINDS] = {};
        for (std::size_t i = 0; i < active; ++i) {
            const unsigned* r = rows.data() + i * LR_COUNT;
            const int kind = visibility ? VISIBILITY : (r[LR_MODE] == static_cast<unsigned>(LINE_CAMERA) ? CAMERA : LATER);
            ++by_kind[kind];
            for (int q = 0; q < LR_COUNT; ++q) {
                if (q != LR_MODE) {
                    values_[kind][q].push_back(r[q]);
                }
            }
        }
        if (!visibility) {
            unsigned long long cyc = 0, most_cyc_total = 0;
            // (the walked lines are the first threads of the launch; the others are the camera's lines, which the first hits answered)
            std::size_t walked = 0;
            while (walked < active && rows[walked * LR_COUNT + LR_MODE] == static_cast<unsigned>(LINE_LEAVE)) {
                ++walked;
            }
            for (std::size_t w0 = 0; w0 < walked; w0 += 32) {
                unsigned most_passes = 0, most_cycles = 0;
                unsigned lanes_at[PASSES_MOST + 1] = {};
                for (std::size_t i = w0; i < std::min(walked, w0 + 32); ++i) {
                    const unsigned* r = rows.data() + i * LR_COUNT;
                    const unsigned passes = std::min<unsigned>(r[LR_TRACES], PASSES_MOST);
                    most_passes = std::max(most_passes, passes);
                    most_cycles = std::max(most_cycles, r[LR_CYCLES]);
                    ++by_passes_[passes];
                    for (unsigned k = 0; k < passes; ++k) {
                        ++lanes_at[k];
                    }
                    sum_passes_ += r[LR_TRACES];
                    sum_cycles_ += r[LR_CYCLES];
                    cyc += r[LR_CYCLES];
                    ++lines_;
                }
                for (unsigned k = 0; k < most_passes; ++k) {
                    walking_[k] += lanes_at[k];
                    ++warps_at_[k];
                }
                sum_most_passes_ += most_passes;
                sum_most_cycles_ += most_cycles;
                most_cyc_total += most_cycles;
                ++warps_;
            }
            warp_launches_.push_back({static_cast<long long>(walked), static_cast<long long>((walked + 31) / 32), most_cyc_total > 0 ? static_cast<float>(cyc) / (32.0f * static_cast<float>(most_cyc_total)) : 0.0f});
        }
        // (a walk launch holds camera and later lines together: one launch, kept under CAMERA)
        launches_.push_back({visibility ? VISIBILITY : CAMERA, static_cast<long long>(active), ms});
        (void)launched;
        (void)by_kind;
    }

    void LineStats::report(std::FILE* out, const std::string& launches_csv) const {
        for (int k = 0; k < KINDS; ++k) {
            const std::size_t n = values_[k][LR_TRACES].size();
            std::fprintf(out, "line stats: %s: %zu lines\n", KIND_NAMES[k], n);
            if (n == 0) {
                continue;
            }
            for (int q = 0; q < LR_COUNT; ++q) {
                if (q == LR_MODE) {
                    continue;
                }
                std::vector<unsigned> v = values_[k][q];
                std::sort(v.begin(), v.end());
                const auto at = [&](std::size_t percent_tenths) { return v[std::min(n - 1, n * percent_tenths / 1000)]; };
                unsigned long long total = 0;
                for (unsigned x : v) {
                    total += x;
                }
                std::fprintf(out, "line stats:   %-32s mean %s median %u 99%% %u largest %u", NAMES[q], Profile::fixed(static_cast<float>(total) / static_cast<float>(n), 3).c_str(), at(500), at(990),
                             v.back());
                if (q == LR_CYCLES) {
                    // the share of all cycles in the heaviest 1 % and 0.1 % of the lines
                    unsigned long long top = 0, top_tenth = 0;
                    const std::size_t one = std::max<std::size_t>(1, n / 100), tenth = std::max<std::size_t>(1, n / 1000);
                    for (std::size_t i = 0; i < one; ++i) {
                        top += v[n - 1 - i];
                        if (i < tenth) {
                            top_tenth += v[n - 1 - i];
                        }
                    }
                    std::fprintf(out, "; heaviest 1 %% of the lines hold %s %% of the cycles, heaviest 0.1 %% %s %%", Profile::fixed(100.0f * static_cast<float>(top) / static_cast<float>(total), 1).c_str(),
                                 Profile::fixed(100.0f * static_cast<float>(top_tenth) / static_cast<float>(total), 1).c_str());
                }
                std::fprintf(out, "\n");
            }
        }
        if (warps_ > 0) {
            std::fprintf(out, "walk warps: %llu launches of the steps, %llu warps, %llu lines; passes a line mean %.3f; lanes at work by passes %.4f, by cycles %.4f (sums over the lines / (32 x the sum of the warps' largest))\n",
                         static_cast<unsigned long long>(warp_launches_.size()), warps_, lines_, static_cast<float>(sum_passes_) / static_cast<float>(lines_),
                         static_cast<float>(sum_passes_) / (32.0f * static_cast<float>(sum_most_passes_)), static_cast<float>(sum_cycles_) / (32.0f * static_cast<float>(sum_most_cycles_)));
            std::fprintf(out, "walk warps: lines by passes:");
            for (int k = 0; k <= PASSES_MOST; ++k) {
                if (by_passes_[k] > 0) {
                    std::fprintf(out, " %d:%llu", k, by_passes_[k]);
                }
            }
            std::fprintf(out, "\nwalk warps: at pass k, the warps that have a pass k and the lanes still walking in them (mean):");
            for (int k = 0; k < PASSES_MOST; ++k) {
                if (warps_at_[k] > 0) {
                    std::fprintf(out, " %d:%llu warps %.1f lanes;", k, warps_at_[k], static_cast<float>(walking_[k]) / static_cast<float>(warps_at_[k]));
                }
            }
            std::fprintf(out, "\n");
            for (const WarpLaunch& l : warp_launches_) {
                std::fprintf(out, "walk warps launch: %lld lines, %lld warps, lanes at work by cycles %.4f\n", l.lines, l.warps, l.lanes_by_cycles);
            }
        }
        // The launch time against the lines: a fit time = a + b * lines over the launches of each kind (centred sums).
        for (int k = 0; k < KINDS; ++k) {
            float count = 0.0f, mean_x = 0.0f, mean_y = 0.0f, sum_y = 0.0f;
            for (const Launch& l : launches_) {
                if (l.kind == k) {
                    count += 1.0f;
                    mean_x += static_cast<float>(l.lines);
                    sum_y += l.ms;
                }
            }
            if (count < 2.0f || k == LATER) {
                continue;
            }
            mean_x /= count;
            mean_y = sum_y / count;
            float sxx = 0.0f, sxy = 0.0f;
            for (const Launch& l : launches_) {
                if (l.kind == k) {
                    sxx += (static_cast<float>(l.lines) - mean_x) * (static_cast<float>(l.lines) - mean_x);
                    sxy += (static_cast<float>(l.lines) - mean_x) * (l.ms - mean_y);
                }
            }
            if (sxx > 0.0f) {
                const float b = sxy / sxx, a = mean_y - b * mean_x;
                std::fprintf(out, "line stats: launches of %s: %s, %s ms in all, fit time = %s ms + %s ms per 1000 lines\n", LAUNCH_NAMES[k],
                             Profile::fixed(count, 0).c_str(), Profile::fixed(sum_y, 1).c_str(), Profile::fixed(a, 3).c_str(), Profile::fixed(1000.0f * b, 4).c_str());
            }
        }
        if (!launches_csv.empty()) {
            if (std::FILE* f = std::fopen(launches_csv.c_str(), "w")) {
                std::fprintf(f, "kind,lines,ms\n");
                for (const Launch& l : launches_) {
                    std::fprintf(f, "%s,%lld,%s\n", LAUNCH_NAMES[l.kind], l.lines, Profile::fixed(l.ms, 4).c_str());
                }
                std::fclose(f);
            }
        }
    }

}  // namespace bcu
