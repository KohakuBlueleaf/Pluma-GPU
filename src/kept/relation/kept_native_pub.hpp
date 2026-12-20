#pragma once
#include <cstddef>

namespace bolt::kept_native {
    // GPU CSR -> CSC transpose for RGB (3 floats per entry) using CUB stable radix sort.
    // Preserves source-row insertion order within every destination column.
    // Keeps device buffers resident in an internal grow-only pool.
    bool transpose_rgb_csr_to_csc_gpu(int n_rows, int n_cols, const int* row_start, const int* row_col,
                                      const float* row_rgb, std::size_t nnz, int* col_start, int* col_row,
                                      float* col_rgb);
}  // namespace bolt::kept_native
