#include "bolt/backend/solve/setup_gpu.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>

namespace bolt::cuda {
    namespace {
        template <class T> struct GpuBuf {
            T* p = nullptr;
            std::size_t cap = 0;
            bool reserve(std::size_t n) {
                if (n <= cap) return true;
                if (p) cudaFree(p);
                p = nullptr;
                cap = 0;
                const std::size_t want = std::max(n, n + (n >> 2));
                if (cudaMalloc(&p, want * sizeof(T)) != cudaSuccess) return false;
                cap = want;
                return true;
            }
            ~GpuBuf() {
                if (p) cudaFree(p);
            }
        };

        struct SetupPool {
            std::mutex mu;
            cudaStream_t stream = nullptr;
            GpuBuf<int> rows[2], cols_in, cols_out, idx[2], counts, start;
            GpuBuf<float> vals_in, vals_out, col_sum;
            GpuBuf<unsigned char> temp;
            bool ensure_stream() {
                if (!stream) {
                    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                        return false;
                }
                return true;
            }
            ~SetupPool() {
                if (stream) cudaStreamDestroy(stream);
            }
        };

        SetupPool& pool() {
            static SetupPool p;
            return p;
        }

        __global__ void init_idx_hist_colsum(const int* rows, const int* cols, const float* vals,
                                             std::size_t n, int* idx, int* row_counts, float* col_sum) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) return;
            idx[i] = static_cast<int>(i);
            atomicAdd(row_counts + rows[i], 1);
            atomicAdd(col_sum + cols[i], vals[i]);
        }

        __global__ void gather_csr(const int* idx_sorted, const int* cols_in, const float* vals_in,
                                   std::size_t n, int* cols_out, float* vals_out) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const int src = idx_sorted[i];
            cols_out[i] = cols_in[src];
            vals_out[i] = vals_in[src];
        }

        __global__ void set_last_start(int* start, int rows, int total) {
            if (threadIdx.x == 0 && blockIdx.x == 0) start[rows] = total;
        }
    }  // namespace

    bool build_transport_csr_gpu(int rows, const int* h_r, const int* h_c, const float* h_v, std::size_t nh,
                                 const int* g_r, const int* g_c, const float* g_v, std::size_t ng,
                                 int* out_start, int* out_cols, float* out_vals, float* out_col_sum) {
        const std::size_t n = nh + ng;
        if (rows <= 0) return false;
        if (n == 0) {
            std::fill(out_start, out_start + rows + 1, 0);
            std::fill(out_col_sum, out_col_sum + rows, 0.0f);
            return true;
        }
        if (n > static_cast<std::size_t>(INT32_MAX)) return false;

        auto& P = pool();
        std::lock_guard<std::mutex> lock(P.mu);
        if (!P.ensure_stream()) return false;
        cudaStream_t s = P.stream;

        if (!P.rows[0].reserve(n) || !P.rows[1].reserve(n) || !P.cols_in.reserve(n) || !P.cols_out.reserve(n) ||
            !P.vals_in.reserve(n) || !P.vals_out.reserve(n) || !P.idx[0].reserve(n) || !P.idx[1].reserve(n) ||
            !P.counts.reserve(rows) || !P.start.reserve(rows + 1) || !P.col_sum.reserve(rows)) {
            return false;
        }

        if (nh > 0) {
            if (cudaMemcpyAsync(P.rows[0].p, h_r, nh * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(P.cols_in.p, h_c, nh * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(P.vals_in.p, h_v, nh * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess)
                return false;
        }
        if (ng > 0) {
            if (cudaMemcpyAsync(P.rows[0].p + nh, g_r, ng * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(P.cols_in.p + nh, g_c, ng * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(P.vals_in.p + nh, g_v, ng * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess)
                return false;
        }
        if (cudaMemsetAsync(P.counts.p, 0, std::size_t(rows) * sizeof(int), s) != cudaSuccess ||
            cudaMemsetAsync(P.col_sum.p, 0, std::size_t(rows) * sizeof(float), s) != cudaSuccess)
            return false;

        const int blocks = static_cast<int>((n + 255) / 256);
        init_idx_hist_colsum<<<blocks, 256, 0, s>>>(P.rows[0].p, P.cols_in.p, P.vals_in.p, n, P.idx[0].p,
                                                    P.counts.p, P.col_sum.p);

        int end_bit = 1;
        while ((1u << end_bit) <= static_cast<unsigned>(rows) && end_bit < 32) ++end_bit;

        size_t sort_bytes = 0, scan_bytes = 0;
        if (cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, P.rows[0].p, P.rows[1].p, P.idx[0].p, P.idx[1].p,
                                            static_cast<int>(n), 0, end_bit, s) != cudaSuccess)
            return false;
        if (cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, P.counts.p, P.start.p, rows, s) != cudaSuccess)
            return false;
        const size_t temp_bytes = std::max<size_t>(1, std::max(sort_bytes, scan_bytes));
        if (!P.temp.reserve(temp_bytes)) return false;

        if (cub::DeviceScan::ExclusiveSum(P.temp.p, scan_bytes, P.counts.p, P.start.p, rows, s) != cudaSuccess)
            return false;
        set_last_start<<<1, 1, 0, s>>>(P.start.p, rows, static_cast<int>(n));

        if (cub::DeviceRadixSort::SortPairs(P.temp.p, sort_bytes, P.rows[0].p, P.rows[1].p, P.idx[0].p, P.idx[1].p,
                                            static_cast<int>(n), 0, end_bit, s) != cudaSuccess)
            return false;

        gather_csr<<<blocks, 256, 0, s>>>(P.idx[1].p, P.cols_in.p, P.vals_in.p, n, P.cols_out.p, P.vals_out.p);

        if (cudaMemcpyAsync(out_start, P.start.p, std::size_t(rows + 1) * sizeof(int), cudaMemcpyDeviceToHost, s) !=
                cudaSuccess ||
            cudaMemcpyAsync(out_cols, P.cols_out.p, n * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(out_vals, P.vals_out.p, n * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(out_col_sum, P.col_sum.p, std::size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost, s) !=
                cudaSuccess)
            return false;

        return cudaStreamSynchronize(s) == cudaSuccess;
    }
}  // namespace bolt::cuda
