#include "src/read/host/long_lines.hpp"

#ifdef BCU_WALK_COUNTERS
#include <algorithm>
#include <cstdio>

#include "src/read/host/device_memory.hpp"

namespace bcu {

    namespace {
        constexpr int RECORD_CAPACITY = 1 << 20, STEP_CAPACITY = 1 << 16;

        template <class T>
        std::vector<T> download(const T* device, std::size_t n) {
            std::vector<T> v(n);
            cudaMemcpy(v.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost);
            return v;
        }
    }  // namespace

    void LongLinesRecord::begin(WalkParams& params, int batch, const std::vector<int>& follow) {
        batch_ = batch;
        device_.record = device_array<LongRecord>(RECORD_CAPACITY);
        device_.count = device_array<int>(1);
        device_.capacity = RECORD_CAPACITY;
        device_.slot_record = device_array<int>(batch);
        device_.slot_bucket = device_array<int>(batch);
        device_.hist = device_array<unsigned long long>(2 * LONG_BUCKETS);
        for (int k = 0; k < 3; ++k) {
            device_.follow[k] = k < static_cast<int>(follow.size()) ? follow[static_cast<std::size_t>(k)] : -1;
        }
        const bool any = !follow.empty();
        device_.steps = any ? device_array<FollowStep>(STEP_CAPACITY) : nullptr;
        device_.step_count = device_array<int>(1);
        device_.step_capacity = any ? STEP_CAPACITY : 0;
        cudaMemset(device_.count, 0, sizeof(int));
        cudaMemset(device_.step_count, 0, sizeof(int));
        cudaMemset(device_.hist, 0, 2 * LONG_BUCKETS * sizeof(unsigned long long));
        cudaMemset(device_.slot_record, 0xff, static_cast<std::size_t>(batch) * sizeof(int));
        cudaMemset(device_.slot_bucket, 0xff, static_cast<std::size_t>(batch) * sizeof(int));
        params.long_lines = device_;
    }

    void LongLinesRecord::contributions(const Lines& lines, const Picture& picture, int n, cudaStream_t stream) {
        cudaStreamSynchronize(stream);
        const std::size_t m = static_cast<std::size_t>(n);
        const auto weight = download(lines.weight, m), extra = download(lines.extra, m), value = download(picture.value, m);
        const auto share = download(lines.share, m);
        const auto bucket = download(device_.slot_bucket, m), record = download(device_.slot_record, m);
        if (records_light_.empty()) {
            records_light_.assign(RECORD_CAPACITY, 0.0f);
        }
        // (the sums are in single precision: a chunk of slots is summed, then the chunks)
        constexpr std::size_t CHUNK = 1024;
        for (std::size_t from = 0; from < m; from += CHUNK) {
            float chunk_total = 0.0f;
            std::vector<float> chunk_bucket(LONG_BUCKETS + 1, 0.0f);
            for (std::size_t q = from; q < std::min(m, from + CHUNK); ++q) {
                const float s = share[q];
                const float r = s * weight[q].x * value[q].x + extra[q].x, g = s * weight[q].y * value[q].y + extra[q].y, b = s * weight[q].z * value[q].z + extra[q].z;
                const float light = (r + g + b) / 3.0f;
                chunk_total += light;
                chunk_bucket[static_cast<std::size_t>(bucket[q] >= 0 ? bucket[q] : LONG_BUCKETS)] += light;
                if (record[q] >= 0) {
                    records_light_[static_cast<std::size_t>(record[q])] += light;
                }
            }
            total_light_ += chunk_total;
            for (int b = 0; b <= LONG_BUCKETS; ++b) {
                bucket_light_[static_cast<std::size_t>(b)] += chunk_bucket[static_cast<std::size_t>(b)];
            }
        }
    }

    void LongLinesRecord::clear(int batch, cudaStream_t stream) {
        cudaMemsetAsync(device_.slot_record, 0xff, static_cast<std::size_t>(batch) * sizeof(int), stream);
        cudaMemsetAsync(device_.slot_bucket, 0xff, static_cast<std::size_t>(batch) * sizeof(int), stream);
    }

    void LongLinesRecord::finish(const std::string& prefix) {
        cudaDeviceSynchronize();
        int count = 0, step_count = 0;
        cudaMemcpy(&count, device_.count, sizeof count, cudaMemcpyDeviceToHost);
        cudaMemcpy(&step_count, device_.step_count, sizeof step_count, cudaMemcpyDeviceToHost);
        const auto hist = download(device_.hist, 2 * LONG_BUCKETS);
        unsigned long long lines = 0, cycles = 0;
        for (int b = 0; b < LONG_BUCKETS; ++b) {
            lines += hist[2 * b];
            cycles += hist[2 * b + 1];
        }
        static const char* const names[LONG_BUCKETS] = {"0", "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", ">256"};
        std::printf("long lines: the events a path has had when its launch ends (lines, thread cycles, light; the share of each in all)\n");
        std::printf("events      lines  share_lines   cycles_share  light_share\n");
        for (int b = 0; b < LONG_BUCKETS; ++b) {
            std::printf("%-9s %9llu  %11.5f  %12.5f  %11.5f\n", names[b], hist[2 * b], lines > 0 ? static_cast<float>(hist[2 * b]) / static_cast<float>(lines) : 0.0f,
                        cycles > 0 ? static_cast<float>(hist[2 * b + 1]) / static_cast<float>(cycles) : 0.0f, total_light_ != 0.0f ? bucket_light_[static_cast<std::size_t>(b)] / total_light_ : 0.0f);
        }
        std::printf("camera lines (not walked): light share %.5f; total light (mean of the channels, summed over the lines) %.6g\n",
                    total_light_ != 0.0f ? bucket_light_[LONG_BUCKETS] / total_light_ : 0.0f, total_light_);
        const int kept = std::min(count, RECORD_CAPACITY);
        std::printf("long lines recorded: %d of %d (events >= %d at the end of a launch)\n", kept, count, LONG_MIN_EVENTS);
        const auto records = download(device_.record, static_cast<std::size_t>(kept));
        if (std::FILE* f = std::fopen((prefix + "_lines.csv").c_str(), "w")) {
            std::fprintf(f, "pixel,events,passes,steps,cell,material,end_kind,reason,self_close,same_piece,total_reflect,traces,min_t,max_t,sum_t,min_ratio,wr,wg,wb,share,contribution,cycles,close_t,close_cos,hit_cell,hit_plane,hit_face,hit_row,start_cell,start_plane,start_face,start_row\n");
            for (int i = 0; i < kept; ++i) {
                const LongRecord& r = records[static_cast<std::size_t>(i)];
                std::fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%llu,%.9g,%.9g,%d,%d,%d,%d,%d,%d,%d,%d\n", r.pixel, r.events, r.passes, r.steps, r.cell, r.material, r.end_kind, r.reason,
                             r.self_close, r.same_piece, r.total_reflect, r.traces, r.min_t, r.max_t, r.sum_t, r.min_ratio, r.weight[0], r.weight[1], r.weight[2], r.weight[3],
                             records_light_.empty() ? 0.0f : records_light_[static_cast<std::size_t>(i)], r.cycles, r.close_t, r.close_cos, r.close_hit_cell,
                             r.close_hit_plane, r.close_hit_face, r.close_hit_row, r.close_start_cell, r.close_start_plane, r.close_start_face, r.close_start_row);
            }
            std::fclose(f);
        }
        const int steps_kept = std::min(step_count, device_.step_capacity);
        if (steps_kept > 0) {
            const auto steps = download(device_.steps, static_cast<std::size_t>(steps_kept));
            if (std::FILE* f = std::fopen((prefix + "_steps.csv").c_str(), "w")) {
                std::fprintf(f, "pixel,key,events,steps,info,px,py,pz,t,inx,iny,inz,in_cos_side,outx,outy,outz,out_cos_side,sx,sy,sz,lx,ly,lz,in_cos_law,wr,wg,wb,share\n");
                for (const FollowStep& s : steps) {
                    std::fprintf(f, "%d,%llu,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", s.pixel, s.key, s.events, s.steps,
                                 s.info, s.point[0], s.point[1], s.point[2], s.point[3], s.incoming[0], s.incoming[1], s.incoming[2], s.incoming[3], s.outgoing[0], s.outgoing[1], s.outgoing[2],
                                 s.outgoing[3], s.side[0], s.side[1], s.side[2], s.law[0], s.law[1], s.law[2], s.law[3], s.weight[0], s.weight[1], s.weight[2], s.weight[3]);
                }
                std::fclose(f);
            }
        }
        std::printf("followed steps: %d of %d\n", steps_kept, step_count);
    }

}  // namespace bcu
#endif
