#pragma once

#include <cstddef>
#include <vector>

struct float3;

namespace bolt::cuda {
    struct DenseGroupDesc {
        int rows, cols, row_offset, col_offset, partial_base;
        std::size_t coeff_offset;
    };

    struct LowRankGroupDesc {
        int rows, cols, rank, row_offset, col_offset, partial_base;
        std::size_t left_offset, right_offset;
    };

    struct MixedRowRef {
        int partial;
        bool scale_exit;
    };

    struct MixedRows {
        const int* row_start;
        const MixedRowRef* refs;
        const float* exit_scale;
        float3* partial_rgb;
    };

    struct MixedGroupView {
        const int* row_ids;
        const int* col_ids;
        const DenseGroupDesc* dense;
        const LowRankGroupDesc* factors;
        const float3* dense_rgb;
        const float3* left_rgb;
        const float3* right_rgb;
        int dense_count, factor_count;
    };

    // Private destinations precede OUT destinations in each descriptor array.
    // Partial slots and row references retain the original block/group/row order.
    struct MixedGroupInput {
        struct Rgb {
            float x, y, z;
        };
        std::vector<int> row_ids, col_ids, row_start;
        std::vector<DenseGroupDesc> dense;
        std::vector<LowRankGroupDesc> factors;
        std::vector<Rgb> dense_rgb, left_rgb, right_rgb;
        std::vector<MixedRowRef> refs;
        int private_dense = 0, private_factors = 0;
    };
}  // namespace bolt::cuda
