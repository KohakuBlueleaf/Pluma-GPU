#pragma once
#include <cstddef>

namespace bolt::cuda {
    // Build sparse transport CSR H = h + g and per-column sums on the GPU
    // using a stable radix sort (preserving exact triplet order within each row).
    // Returns false if no CUDA device is available or allocation fails.
    bool build_transport_csr_gpu(int rows, const int* h_r, const int* h_c, const float* h_v, std::size_t nh,
                                 const int* g_r, const int* g_c, const float* g_v, std::size_t ng, int* out_start,
                                 int* out_cols, float* out_vals, float* out_col_sum);
}  // namespace bolt::cuda
