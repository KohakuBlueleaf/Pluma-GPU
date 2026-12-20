#include "kept_native_pub.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>

namespace bolt::kept_native {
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

        struct PubPool {
            std::mutex mu;
            cudaStream_t stream = nullptr;
            GpuBuf<int> row_start, col_in[2], idx[2], src_row, col_counts, col_start, col_row;
            GpuBuf<float> rgb_in, rgb_out;
            GpuBuf<unsigned char> temp;
            bool ensure_stream() {
                if (!stream) {
                    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                        return false;
                }
                return true;
            }
            ~PubPool() {
                if (stream) cudaStreamDestroy(stream);
            }
        };

        PubPool& pool() {
            static PubPool p;
            return p;
        }

        // Expand row index for each CSR entry (warp-per-row for coalesced, full-warp writes).
        __global__ void expand_rows(const int* row_start, int n_rows, int* src_row) {
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int lane = threadIdx.x & 31;
            const int stride = (gridDim.x * blockDim.x) >> 5;
            for (int r = warp; r < n_rows; r += stride) {
                const int b = row_start[r], e = row_start[r + 1];
                for (int k = b + lane; k < e; k += 32) src_row[k] = r;
            }
        }

        __global__ void init_idx_and_hist(const int* col_in, std::size_t nnz, int* idx, int* col_counts) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= nnz) return;
            idx[i] = static_cast<int>(i);
            atomicAdd(col_counts + col_in[i], 1);
        }

        __global__ void gather_csc_rgb(const int* idx_sorted, const int* src_row, const float* rgb_in,
                                       std::size_t nnz, int* col_row, float* rgb_out) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= nnz) return;
            const int s = idx_sorted[i];
            col_row[i] = src_row[s];
            const std::size_t so = std::size_t(s) * 3;
            const std::size_t d = i * 3;
            rgb_out[d] = rgb_in[so];
            rgb_out[d + 1] = rgb_in[so + 1];
            rgb_out[d + 2] = rgb_in[so + 2];
        }

        __global__ void set_last(int* p, int n, int val) {
            if (threadIdx.x == 0 && blockIdx.x == 0) p[n] = val;
        }
    }  // namespace

    bool transpose_rgb_csr_to_csc_gpu(int n_rows, int n_cols, const int* row_start, const int* row_col,
                                      const float* row_rgb, std::size_t nnz, int* col_start, int* col_row,
                                      float* col_rgb) {
        if (n_rows <= 0 || n_cols <= 0) return false;
        if (nnz == 0) {
            std::fill(col_start, col_start + n_cols + 1, 0);
            return true;
        }
        if (nnz > static_cast<std::size_t>(INT32_MAX)) return false;

        auto& P = pool();
        std::lock_guard<std::mutex> lock(P.mu);
        if (!P.ensure_stream()) return false;
        cudaStream_t s = P.stream;

        if (!P.row_start.reserve(n_rows + 1) || !P.col_in[0].reserve(nnz) || !P.col_in[1].reserve(nnz) ||
            !P.idx[0].reserve(nnz) || !P.idx[1].reserve(nnz) || !P.src_row.reserve(nnz) ||
            !P.col_counts.reserve(n_cols) || !P.col_start.reserve(n_cols + 1) || !P.col_row.reserve(nnz) ||
            !P.rgb_in.reserve(nnz * 3) || !P.rgb_out.reserve(nnz * 3))
            return false;

        if (cudaMemcpyAsync(P.row_start.p, row_start, std::size_t(n_rows + 1) * sizeof(int), cudaMemcpyHostToDevice,
                            s) != cudaSuccess ||
            cudaMemcpyAsync(P.col_in[0].p, row_col, nnz * sizeof(int), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(P.rgb_in.p, row_rgb, nnz * 3 * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemsetAsync(P.col_counts.p, 0, std::size_t(n_cols) * sizeof(int), s) != cudaSuccess)
            return false;

        int dev = 0, sm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
        const int exp_blocks = std::min(sm * 8, (n_rows + 7) / 8);
        expand_rows<<<exp_blocks, 256, 0, s>>>(P.row_start.p, n_rows, P.src_row.p);

        const int nnz_blocks = static_cast<int>((nnz + 255) / 256);
        init_idx_and_hist<<<nnz_blocks, 256, 0, s>>>(P.col_in[0].p, nnz, P.idx[0].p, P.col_counts.p);

        int end_bit = 1;
        while ((1u << end_bit) <= static_cast<unsigned>(n_cols) && end_bit < 32) ++end_bit;

        size_t sort_bytes = 0, scan_bytes = 0;
        if (cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, P.col_in[0].p, P.col_in[1].p, P.idx[0].p, P.idx[1].p,
                                            static_cast<int>(nnz), 0, end_bit, s) != cudaSuccess ||
            cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, P.col_counts.p, P.col_start.p, n_cols, s) !=
                cudaSuccess)
            return false;
        const size_t temp_bytes = std::max<size_t>(1, std::max(sort_bytes, scan_bytes));
        if (!P.temp.reserve(temp_bytes)) return false;

        if (cub::DeviceScan::ExclusiveSum(P.temp.p, scan_bytes, P.col_counts.p, P.col_start.p, n_cols, s) !=
            cudaSuccess)
            return false;
        set_last<<<1, 1, 0, s>>>(P.col_start.p, n_cols, static_cast<int>(nnz));

        if (cub::DeviceRadixSort::SortPairs(P.temp.p, sort_bytes, P.col_in[0].p, P.col_in[1].p, P.idx[0].p, P.idx[1].p,
                                            static_cast<int>(nnz), 0, end_bit, s) != cudaSuccess)
            return false;

        gather_csc_rgb<<<nnz_blocks, 256, 0, s>>>(P.idx[1].p, P.src_row.p, P.rgb_in.p, nnz, P.col_row.p, P.rgb_out.p);

        if (cudaMemcpyAsync(col_start, P.col_start.p, std::size_t(n_cols + 1) * sizeof(int), cudaMemcpyDeviceToHost,
                            s) != cudaSuccess ||
            cudaMemcpyAsync(col_row, P.col_row.p, nnz * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(col_rgb, P.rgb_out.p, nnz * 3 * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess)
            return false;

        return cudaStreamSynchronize(s) == cudaSuccess;
    }
}  // namespace bolt::kept_native
