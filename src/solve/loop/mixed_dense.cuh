// Include in the CUDA solver after mixed_groups.cuh, Gate and vec_blocks.
namespace mixed_dense {
    constexpr int warp_width = 32;

    // The slice contains the dense groups for this application. The row epilogue
    // owns destination IDs and scaling, so this launch writes only RGB partials.
    __global__ void apply_groups(Gate gate, const DenseGroupDesc* groups, int group_count, const int* columns,
                                 const float3* coefficients, const float4* input, float3* partial_rgb) {
        if (gate.skip())
            return;

        const int thread = blockIdx.x * blockDim.x + threadIdx.x;
        const int lane = threadIdx.x % warp_width;
        const int group_stride = gridDim.x * blockDim.x / warp_width;
        for (int id = thread / warp_width; id < group_count; id += group_stride) {
            const DenseGroupDesc group = groups[id];
            for (int i = lane; i < group.rows; i += warp_width) {
                const size_t first = group.coeff_offset + static_cast<size_t>(i) * group.cols;
                float3 sum{};
                for (int j = 0; j < group.cols; ++j) {
                    const float4 x = input[columns[group.col_offset + j]];
                    const float3 weight = coefficients[first + j];
                    sum.x += weight.x * x.x;
                    sum.y += weight.y * x.y;
                    sum.z += weight.z * x.z;
                }
                partial_rgb[group.partial_base + i] = sum;
            }
        }
    }

    inline void launch(cudaStream_t stream, Gate gate, const DenseGroupDesc* groups, int group_count,
                       const int* columns, const float3* coefficients, const float4* input, float3* partial_rgb) {
        if (group_count)
            apply_groups<<<vec_blocks(static_cast<long long>(group_count) * warp_width), THREADS, 0, stream>>>(
                gate, groups, group_count, columns, coefficients, input, partial_rgb);
    }
}  // namespace mixed_dense
