#pragma once

#include "mixed_groups.cuh"

#include <cuda_runtime.h>

namespace bolt::cuda {
    namespace low_rank {
        constexpr int lanes = 32;

        template <class Gate>
        __global__ void apply_groups(Gate gate, MixedGroupView groups, const float4* x, float3* partial) {
            if (gate.skip())
                return;
            const LowRankGroupDesc group = groups.factors[blockIdx.x];
            const int lane = threadIdx.x;
            __shared__ float3 rank_sum[lanes];

            // Contract one tile of right^T x at a time and reuse it for every row.
            // Each row's partial slot carries its own sum across tiles.
            int first = 0;
            do {
                const int count = min(lanes, group.rank - first);
                if (lane < count) {
                    float3 sum{};
                    for (int j = 0; j < group.cols; ++j) {
                        const auto input = x[groups.col_ids[group.col_offset + j]];
                        const auto k = group.right_offset + std::size_t(j) * group.rank + first + lane;
                        const auto weight = groups.right_rgb[k];
                        sum.x = fmaf(weight.x, input.x, sum.x);
                        sum.y = fmaf(weight.y, input.y, sum.y);
                        sum.z = fmaf(weight.z, input.z, sum.z);
                    }
                    rank_sum[lane] = sum;
                }
                __syncwarp();
                for (int i = lane; i < group.rows; i += lanes) {
                    auto& output = partial[group.partial_base + i];
                    float3 sum = first ? output : float3{};
                    const auto start = group.left_offset + std::size_t(i) * group.rank + first;
                    for (int r = 0; r < count; ++r) {
                        const auto weight = groups.left_rgb[start + r];
                        const auto t = rank_sum[r];
                        sum.x = fmaf(weight.x, t.x, sum.x);
                        sum.y = fmaf(weight.y, t.y, sum.y);
                        sum.z = fmaf(weight.z, t.z, sum.z);
                    }
                    output = sum;
                }
                __syncwarp();
                first += count;
            } while (first < group.rank);
        }

        // The caller chooses the whole factor list or one destination-colour slice.
        // Scaling and row accumulation belong to the epilogue.
        template <class Gate>
        void launch(cudaStream_t stream, Gate gate, MixedGroupView groups, const float4* x, float3* partial) {
            if (groups.factor_count)
                apply_groups<<<groups.factor_count, lanes, 0, stream>>>(gate, groups, x, partial);
        }
    }  // namespace low_rank
}  // namespace bolt::cuda
