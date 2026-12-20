#include "bolt/unified/scope_budget.hpp"
#include "source_statistics.cuh"
#include "bolt/unified/kept_arena.cuh"
#include "kept_survey.hpp"
#include "bolt/unified/ray_share.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <stdexcept>

namespace bolt::resident {
namespace {
    void check_survey(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    struct Pool {
        std::vector<void*> buffers;
        bool async_pool = false;
        Pool() {
            const char* sw = std::getenv("BOLT_KEPT_SWEEP");
            async_pool = sw && *sw == '1';
        }
        template<class T> T* get(size_t n) {
            buffers.push_back(nullptr);
            if (kept_arena)
                bolt::note_pool_alloc("kept_survey", n * sizeof(T));
            if (kept_arena)
                check_survey(cudaMallocFromPoolAsync(&buffers.back(), n * sizeof(T), kept_arena->pool, nullptr));
            else if (async_pool)
                check_survey(cudaMallocAsync(&buffers.back(), n * sizeof(T), nullptr));
            else
                check_survey(cudaMalloc(&buffers.back(), n * sizeof(T)));
            return static_cast<T*>(buffers.back());
        }
        template <class T> T* copy(const std::vector<T>& h) {
            auto* p = get<T>(h.size());
            if (async_pool)
                check_survey(kept_copy_async(p, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice, nullptr));
            else
                check_survey(kept_copy(p, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
            return p;
        }
        ~Pool() {
            for (auto p : buffers) {
                if (kept_arena || async_pool)
                    cudaFreeAsync(p, nullptr);
                else
                    cudaFree(p);
            }
        }
    };
    __global__ void gather_events(int n, const EventRange* ranges, const Event* src, const int* base,
                                  const SurveySample* host, SurveySample* dst) {
        int w = blockIdx.x*blockDim.x + threadIdx.x;
        if (w >= n) return;
        auto r = ranges[w];
        for (int i=0;i<r.count;++i) {
            auto e = src[r.start+i];
            dst[r.offset+i] = {base[e.cell]+e.piece,r.bundle,e.st,e.weight};
        }
        for (int i=0;i<r.host_count;++i) dst[r.offset+r.count+i] = host[r.host_start+i];
    }
    __global__ void invalidate_prefix(int n, const EventRange* ranges, const SurveySample* samples,
                                      const SurveyValue* result, char* invalid) {
        int w = blockIdx.x*blockDim.x + threadIdx.x;
        if (w >= n) return;
        auto r = ranges[w];
        invalid[w] = 0;
        for (int i=0;i<r.count;++i)
            if (result[samples[r.offset+i].piece].share > 0) { invalid[w]=1; break; }
    }
    __global__ void survey_keys(int n, const SurveySample* input, int* piece, int* src) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            piece[i] = input[i].piece;
            src[i] = i;
        }
    }
    __global__ void survey_heads(int n, const SurveySample* input, const int* order,
                                 const int* piece, const SurveyGrid* grids, unsigned char* head) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            head[i] = grids[piece[i]].receiver > 0 &&
                      (!i || piece[i] != piece[i-1] || input[order[i]].bundle != input[order[i-1]].bundle);
    }
    // The four-cell specialization of raw_estimate and needed_share.
    // Arithmetic order matches ray_share.cpp, including both normalizations.
    __device__ float spread4(const float bin[4], const float* measure, float sum, float neff) {
        float chi = 0;
        int m = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (measure[k] > 0) {
                float d = bin[k] / sum - measure[k];
                chi += d * d / measure[k];
                ++m;
            }
        }
        float spread = chi - float(m-1)/neff;
        float sd = sqrtf(2.f * float(m-1))/neff;
        return spread > SIGNIFICANT_SDS * sd ? spread : 0.f;
    }
    __global__ void survey_bundles(int n, const SurveySample* input, const int* order, const int* heads,
                                   const int* count, const SurveyGrid* grids, SurveyValue* result) {
        // One lane per channel per bundle. The stable sort leaves the order
        // within a bundle intact. The only inter-bundle reduction is max.
        int id = blockIdx.x * blockDim.x + threadIdx.x;
        if (id / 3 >= *count) return;
        const int start = heads[id/3], channel = id%3;
        const auto& first = input[order[start]];
        const auto& grid = grids[first.piece];
        float bins[4]{}, sum = 0, square = 0, all = 0, all_square = 0;
        for (int j = start; j < n; ++j) {
            const auto& e = input[order[j]];
            if (e.piece != first.piece || e.bundle != first.bundle) break;
            float mean = (e.weight.x + e.weight.y + e.weight.z)/3.f;
            all += mean;
            all_square += mean*mean;
            float x = channel == 0 ? e.weight.x : channel == 1 ? e.weight.y : e.weight.z;
            int bin = (e.st.x >= grid.median.x) + 2*(e.st.y >= grid.median.y);
#pragma unroll
            for (int k = 0; k < 4; ++k) if (bin == k) bins[k] += x;
            sum += x;
            square += x*x;
        }
        if (all_square > 0 && sqrtf((all*all/all_square)/CHI_SQUARE_MIN_EXPECTED) >= 3.f) {
            atomicExch(&result[first.piece].adaptive, 1);
            return;
        }
        if (!(sum > 0 && square > 0)) return;
        float neff = sum*sum/square;
        float spread = fmaxf(spread4(bins, grid.quarter, sum, neff), spread4(bins, grid.measure, sum, neff));
        float c = grid.receiver, a = neff * spread * c;
        if (!(a > 1.f)) return;
        float root = a+c-a*c;
        float share = 1.f - (root >= 0 ? (c+sqrtf(root))/(a+c) : c/(a+c));
        if (share > 0)
            atomicMax(reinterpret_cast<unsigned*>(&result[first.piece].share), __float_as_uint(share));
    }
}
std::vector<SurveyValue> survey_gpu(const std::vector<SurveyGrid>& grids, std::vector<SurveySample>& input, EventBatch& batch, const std::vector<int>& base) {
    std::vector<SurveyValue> out(grids.size());
    const int n = batch.data ? batch.size : int(input.size());
    if (!n) return out;
    Pool tmp;
    auto* data = batch.data ? tmp.get<SurveySample>(n) : tmp.copy(input);
    EventRange* ranges = nullptr;
    const int rows = int(batch.ranges.size());
    if (batch.data) {
        ranges = tmp.copy(batch.ranges);
        auto* host = input.empty() ? nullptr : tmp.copy(input);
        gather_events<<<(rows+255)/256,256>>>(rows,ranges,batch.data,tmp.copy(base),host,data);
        check_survey(cudaGetLastError());
    }
    auto* g = tmp.copy(grids);
    auto* result = kept_arena ? tmp.get<SurveyValue>(out.size()) : tmp.copy(out);
    if (kept_arena)
        check_survey(cudaMemsetAsync(result, 0, out.size() * sizeof(SurveyValue)));
    auto* key = tmp.get<int>(n);
    auto* sorted = tmp.get<int>(n);
    auto* src = tmp.get<int>(n);
    auto* order = tmp.get<int>(n);
    auto* flags = tmp.get<unsigned char>(n);
    auto* heads = tmp.get<int>(n);
    auto* count = tmp.get<int>(1);
    const int bits = std::max(1, int(std::bit_width(unsigned(grids.size()-1))));
    size_t a = 0, b = 0;
    auto sort = [&](void* buffer) {
        check_survey(cub::DeviceRadixSort::SortPairs(buffer,a,key,sorted,src,order,n,0,bits));
    };
    auto select = [&](void* buffer) {
        check_survey(cub::DeviceSelect::Flagged(buffer,b,src,flags,heads,count,n));
    };
    sort(nullptr);
    select(nullptr);
    auto* buffer = tmp.get<unsigned char>(std::max(a,b));
    survey_keys<<<(n+255)/256,256>>>(n,data,key,src);
    sort(buffer);
    survey_heads<<<(n+255)/256,256>>>(n,data,order,sorted,g,flags);
    select(buffer);
    survey_bundles<<<(3*n+255)/256,256>>>(n,data,order,heads,count,g,result);
    check_survey(cudaGetLastError());
    check_survey(kept_copy(out.data(), result, sizeof(SurveyValue) * out.size(), cudaMemcpyDeviceToHost));
    if (batch.data) {
        if (std::any_of(out.begin(),out.end(),[](auto x){return x.adaptive != 0;})) {
            input.resize(n);
            check_survey(kept_copy(input.data(), data, n * sizeof(SurveySample), cudaMemcpyDeviceToHost));
        } else {
            auto* flags = tmp.get<char>(rows);
            invalidate_prefix<<<(rows+255)/256,256>>>(rows,ranges,data,result,flags);
            batch.invalidate.resize(rows);
            check_survey(kept_copy(batch.invalidate.data(), flags, rows, cudaMemcpyDeviceToHost));
        }
    }
    return out;
}
}

namespace bolt::resident {
namespace {
    static_assert(SUB_CELLS == 16);
    struct UnitCount { float bins[SUB_CELLS], sum; };
    struct WeightedCount { float bins[3][SUB_CELLS], sum[3], sum_sq[3]; };
    // Weighted 3-channel departure statistics (matches stage_shares for glass/fog attenuated cells).
    __global__ void count_departures_weighted(int n, const BeamSample* samples, const BeamEntry* beams,
                                              WeightedCount* counts, float* pooled, float* grid_sq, int msize,
                                              int ngrids) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        const auto x = samples[i];
        const int g = beams[x.beam].grid;
        const float w[3] = {x.w.x, x.w.y, x.w.z};
        for (int ch = 0; ch < 3; ++ch) {
            if (w[ch] > 0.f) {
                atomicAdd(&counts[x.beam].sum[ch], w[ch]);
                atomicAdd(&counts[x.beam].sum_sq[ch], w[ch] * w[ch]);
                atomicAdd(&counts[x.beam].bins[ch][x.sub], w[ch]);
                atomicAdd(&pooled[ch * msize + x.bin], w[ch]);
                atomicAdd(&grid_sq[ch * ngrids + g], w[ch] * w[ch]);
            }
        }
    }
    __global__ void departure_grids_weighted(int n, const BeamGrid* grids, const float* bins, const float* grid_sq,
                                             const float* measure, int msize, float* position) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        const auto g = grids[i];
        for (int ch = 0; ch < 3; ++ch) {
            const float* cb = bins + ch * msize + g.offset;
            float sum = 0.f;
            for (int k = 0; k < g.size; ++k) sum += cb[k];
            const auto stat = unit_spread_neff(cb, measure + g.offset, g.size, sum, grid_sq[ch * n + i]);
            position[ch * n + i] = stat.carries ? stat.spread : 0.f;
        }
    }
    __global__ void departure_beams_weighted(int n, int ngrids, const BeamEntry* beams, const WeightedCount* counts,
                                             const float* position, float* shares) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        const auto& b = beams[i];
        const auto& own = counts[i];
        float best = 0.f;
        if (b.receiver > 0.f) {
            float measure[4]{};
            for (int k = 0; k < SUB_CELLS; ++k) measure[k % 4] += b.measure[k];
            for (int ch = 0; ch < 3; ++ch) {
                if (!(own.sum[ch] > 0.f && own.sum_sq[ch] > 0.f)) continue;
                float folded[4]{};
                for (int k = 0; k < SUB_CELLS; ++k) folded[k % 4] += own.bins[ch][k];
                const auto entry = unit_spread_neff(own.bins[ch], b.measure, SUB_CELLS, own.sum[ch], own.sum_sq[ch]);
                const auto quarters = unit_spread_neff(folded, measure, 4, own.sum[ch], own.sum_sq[ch]);
                const float direction = entry.carries ? fmaxf(0.f, entry.spread - quarters.spread) : 0.f;
                const float spread = fmaxf(position[ch * ngrids + b.grid] + direction, entry.carries ? entry.spread : 0.f);
                const float c = b.receiver, a = entry.neff * spread * c;
                if (a > 1.f) {
                    const float root = a + c - a * c;
                    const float s = 1.f - (root >= 0.f ? (c + sqrtf(root)) / (a + c) : c / (a + c));
                    best = fmaxf(best, s);
                }
            }
        }
        shares[i] = best;
    }

    // Each increment is exactly one, and the host bounds every cell pool
    // to at most 2^24 samples. Thus atomic ordering cannot change any sum.
    __global__ void count_departures(int n, const BeamSample* samples, UnitCount* counts, float* pooled) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        auto x = samples[i];
        atomicAdd(&counts[x.beam].sum, 1.f);
        atomicAdd(&counts[x.beam].bins[x.sub], 1.f);
        atomicAdd(&pooled[x.bin], 1.f);
    }
    __global__ void departure_grids(int n, const BeamGrid* grids, const float* bins,
                                    const float* measure, float* position) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        auto g = grids[i];
        float sum = 0;
        for (int k=0; k<g.size; ++k) sum += bins[g.offset+k];
        auto stat = unit_spread(bins+g.offset, measure+g.offset, g.size, sum);
        position[i] = stat.carries ? stat.spread : 0.f;
    }
    __global__ void departure_beams(int n, const BeamEntry* beams, const UnitCount* counts,
                                    const float* position, float* shares) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        const auto& b = beams[i];
        const auto& own = counts[i];
        shares[i] = 0;
        if (!(b.receiver > 0 && own.sum > 0)) return;
        float measure[4]{}, folded[4]{};
        for (int k=0; k<SUB_CELLS; ++k) {
            measure[k%4] += b.measure[k];
            folded[k%4] += own.bins[k];
        }
        auto entry = unit_spread(own.bins, b.measure, SUB_CELLS, own.sum);
        auto quarters = unit_spread(folded, measure, 4, own.sum);
        float direction = entry.carries ? fmaxf(0.f,entry.spread-quarters.spread) : 0.f;
        float spread = fmaxf(position[b.grid]+direction,entry.carries ? entry.spread : 0.f);
        float c=b.receiver, a=entry.neff*spread*c;
        if (!(a>1.f)) return;
        float root = a+c-a*c;
        shares[i] = 1.f - (root >= 0 ? (c+sqrtf(root))/(a+c) : c/(a+c));
    }
}
std::vector<Real> source_shares_gpu(const std::vector<BeamSample>& samples, const std::vector<BeamEntry>& beams,
                                    const std::vector<BeamGrid>& grids, const std::vector<Real>& measure,
                                    bool weighted) {
    std::vector<Real> shares(beams.size());
    if (samples.empty()) return shares;
    Pool tmp;
    auto* d_samples = tmp.copy(samples);
    auto* d_beams = tmp.copy(beams);
    auto* d_grids = tmp.copy(grids);
    auto* d_measure = tmp.copy(measure);
    auto* out = tmp.get<float>(beams.size());
    if (weighted) {
        const int msize = int(measure.size());
        const int ngrids = int(grids.size());
        auto* counts = tmp.get<WeightedCount>(beams.size());
        auto* pooled = tmp.get<float>(size_t(3) * msize);
        auto* grid_sq = tmp.get<float>(size_t(3) * ngrids);
        auto* positions = tmp.get<float>(size_t(3) * ngrids);
        check_survey(cudaMemsetAsync(counts, 0, sizeof(WeightedCount) * beams.size(), nullptr));
        check_survey(cudaMemsetAsync(pooled, 0, sizeof(float) * 3 * msize, nullptr));
        check_survey(cudaMemsetAsync(grid_sq, 0, sizeof(float) * 3 * ngrids, nullptr));
        count_departures_weighted<<<(samples.size()+255)/256,256>>>(int(samples.size()), d_samples, d_beams, counts, pooled, grid_sq, msize, ngrids);
        departure_grids_weighted<<<(ngrids+255)/256,256>>>(ngrids, d_grids, pooled, grid_sq, d_measure, msize, positions);
        departure_beams_weighted<<<(beams.size()+255)/256,256>>>(int(beams.size()), ngrids, d_beams, counts, positions, out);
    } else {
        auto* counts = tmp.get<UnitCount>(beams.size());
        auto* pooled = tmp.get<float>(measure.size());
        auto* positions = tmp.get<float>(grids.size());
        check_survey(cudaMemsetAsync(counts,0,sizeof(UnitCount)*beams.size(), nullptr));
        check_survey(cudaMemsetAsync(pooled,0,sizeof(float)*measure.size(), nullptr));
        count_departures<<<(samples.size()+255)/256,256>>>(int(samples.size()),d_samples,counts,pooled);
        departure_grids<<<(grids.size()+255)/256,256>>>(int(grids.size()),d_grids,pooled,d_measure,positions);
        departure_beams<<<(beams.size()+255)/256,256>>>(int(beams.size()),d_beams,counts,positions,out);
    }
    check_survey(cudaGetLastError());
    check_survey(kept_copy(shares.data(), out, sizeof(float) * shares.size(), cudaMemcpyDeviceToHost));
    return shares;
}
}
