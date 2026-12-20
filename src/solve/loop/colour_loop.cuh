// Seven block Gauss-Seidel sweeps followed by a minimal residual combination.
// The history uses logical IDs so the correction can consume the result directly.
namespace colour {
    constexpr int sweeps = resident::colour_sweeps, dim = sweeps - 1, dots = dim * (dim + 1) / 2 + dim;
    struct Range {
        int start, warp, group, single, end;
    };

    template <class T>
    __global__ void xu(Range r, const int* order, const int* starts, const T* terms, const float4* in, float4* x) {
        compact::active<32>(r.start, r.warp, order, starts, terms, in, x);
        compact::active<8>(r.warp, r.group, order, starts, terms, in, x);
        compact::active<1>(r.group, r.single, order, starts, terms, in, x);
        for (int j = r.single + blockIdx.x * blockDim.x + threadIdx.x; j < r.end; j += gridDim.x * blockDim.x) {
            int i = order[j];
            x[i] = in[i];
        }
    }

    __device__ double warp_total(double x) {
        for (int d = 16; d; d >>= 1)
            x += __shfl_down_sync(0xffffffff, x, d);
        return x;
    }

    // Each thread forms one row of W and d0, loading the eight scalars once.
    // Store the lower triangle of W'W and W'd0 together. Fixed reduction order.
    __global__ void gram(int n, const float* z, double* partial) {
        const int c = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        double sum[dots] = {};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            double d[sweeps];
            double prev = z[4 * i + c];
#pragma unroll
            for (int j = 0; j < sweeps; ++j) {
                double next = z[4 * ((j + 1) * n + i) + c];
                d[j] = next - prev;
                prev = next;
            }
#pragma unroll
            for (int j = 0; j < dim; ++j) {
                double w = d[j] - d[j + 1];
#pragma unroll
                for (int k = 0; k <= j; ++k)
                    sum[j * (j + 1) / 2 + k] += w * (d[k] - d[k + 1]);
                sum[dots - dim + j] += w * d[0];
            }
        }
        __shared__ double block[THREADS / 32][dots];
#pragma unroll
        for (int j = 0; j < dots; ++j) {
            double v = warp_total(sum[j]);
            if (!lane)
                block[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < dots) {
            double v = 0;
            for (int w = 0; w < THREADS / 32; ++w)
                v += block[w][threadIdx.x];
            partial[(c * gridDim.x + blockIdx.x) * dots + threadIdx.x] = v;
        }
    }

    // One block per channel. Cholesky on the independent leading columns.
    // At breakdown the previous subspace still gives a valid combination.
    __global__ void solve(int blocks, const double* partial, double* coeff) {
        __shared__ double a[dots];
        int c = blockIdx.x;
        for (int j = threadIdx.x / 32; j < dots; j += blockDim.x / 32) {
            double v = 0;
            for (int i = threadIdx.x % 32; i < blocks; i += 32)
                v += partial[(c * blocks + i) * dots + j];
            v = warp_total(v);
            if (threadIdx.x % 32 == 0)
                a[j] = v;
        }
        __syncthreads();
        if (threadIdx.x)
            return;
        double l[dim][dim] = {}, y[dim] = {};
        int rank = 0;
        for (int i = 0; i < dim; ++i) {
            double rhs = a[dots - dim + i];
            for (int j = 0; j <= i; ++j) {
                double v = a[i * (i + 1) / 2 + j];
                for (int k = 0; k < j; ++k)
                    v -= l[i][k] * l[j][k];
                if (i == j) {
                    if (!(v > DBL_EPSILON * dim * a[0]))
                        break;
                    l[i][i] = sqrt(v);
                    y[i] = rhs / l[i][i];
                    ++rank;
                } else {
                    l[i][j] = v / l[j][j];
                    rhs -= l[i][j] * y[j];
                }
            }
            if (rank <= i)
                break;
        }
        for (int i = rank - 1; i >= 0; --i) {
            for (int j = i + 1; j < rank; ++j)
                y[i] -= l[j][i] * y[j];
            y[i] /= l[i][i];
        }
        for (int i = 0; i < dim; ++i)
            coeff[3 * i + c] = y[i];
    }

    __global__ void combine(int n, const float4* z, const double* coeff, float4* out) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
            float4 prev = z[i];
            double x = prev.x, y = prev.y, b = prev.z;
#pragma unroll
            for (int j = 0; j < dim; ++j) {
                float4 next = z[(j + 1) * n + i];
                x += coeff[3 * j] * (double(next.x) - prev.x);
                y += coeff[3 * j + 1] * (double(next.y) - prev.y);
                b += coeff[3 * j + 2] * (double(next.z) - prev.z);
                prev = next;
            }
            out[i] = make_float4(x, y, b, 0.f);
        }
    }

    // The published packed terms also serve correction. Partition the row
    // references, keeping a single copy of each term and its logical column.
    __global__ void classes(int n, int split, const int* rows, const int* starts, int* keys) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            int r = rows[i];
            keys[i] = 2 * (i >= split) + (starts[r + 1] - starts[r] <= 12);
        }
    }

    template <int W, bool Mixed, class L>
    __device__ void apply_range(int first, int end, const int* rows, const int* starts, L terms, const float4* x,
                                const float4* b, float4* out, MixedRows mixed) {
        int lane = threadIdx.x % 32;
        constexpr int per = 32 / W;
        int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        for (int base = first + warp * per; base < end; base += gridDim.x * blockDim.x / W) {
            int i = base + lane / W;
            int r = i < end ? rows[i] : -1;
            float a = 0, g = 0, c = 0;
            if (r >= 0)
                row_sum<W>(terms, x, starts[r], starts[r + 1], lane % W, a, g, c);
            group_sum<W>(a, g, c);
            if (lane % W == 0 && r >= 0) {
                auto value = make_float4(a, g, c, 0.f);
                if constexpr (Mixed)
                    add_mixed_row(mixed, r, value);
                const auto v = b[r];
                out[r] = make_float4(v.x + value.x, v.y + value.y, v.z + value.z, 0.f);
            }
        }
    }

    template <class L>
    __global__ void fb_mixed(int side, int first, int end, const int* bounds, const int* rows, const int* starts, L terms,
                             const float4* x, const float4* b, float4* out, MixedRows mixed) {
        int mid = bounds[side * 2];
        apply_range<32, true>(first, mid, rows, starts, terms, x, b, out, mixed);
        apply_range<4, true>(mid, end, rows, starts, terms, x, b, out, mixed);
    }

    template <class L>
    __global__ void fb(int side, int first, int end, const int* bounds, const int* rows, const int* starts, L terms,
                       const float4* x, const float4* b, float4* out) {
        const int mid = bounds[side * 2];
        apply_range<32, false>(first, mid, rows, starts, terms, x, b, out, {});
        apply_range<4, false>(mid, end, rows, starts, terms, x, b, out, {});
    }

    struct Work {
        Buf<int> keys, sorted, rows, bounds;
        Buf<unsigned char> scratch;
        Buf<float4> history;
        Buf<double> partial, coeff;

        template <bool Mixed>
        void run(cudaStream_t st, const resident::LoopLayout& layout, int n, const int* fs, const int* hs,
                 const compact::Plan& pack, const float2* h_plain, const float4* rhs, float4* x, float4* solution,
                 cudaEvent_t first_application, MixedRows mixed = {}, const MixedGroupView* groups = nullptr) {
            StageStorage stage(st);
            int blocks = vec_blocks(n);
            history.reset(size_t(sweeps + 1) * n);
            partial.reset(3 * blocks * dots);
            coeff.reset(3 * dim);
            keys.reset(n);
            sorted.reset(n);
            rows.reset(n);
            bounds.reset(3);
            size_t bytes = 0;
            auto sort = [&](void* data) {
                check(cub::DeviceRadixSort::SortPairs(data, bytes, keys.p, sorted.p, layout.device_f_logical, rows.p, n,
                                                      0, 2, st),
                      "colour rows");
            };
            sort(nullptr);
            scratch.reset(bytes);
            classes<<<blocks, THREADS, 0, st>>>(n, layout.f_first, layout.device_f_logical, fs, keys.p);
            sort(scratch.p);
            compact::boundaries<<<1, 32, 0, st>>>(n, sorted.p, bounds.p);
            check(cudaMemcpyAsync(history.p, rhs, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "colour rhs");
            for (int k = 0; k < sweeps; ++k) {
                float4* z = history.p + (k + 1) * n;
                // Preserve the old values of colour one until its H product
                // has read the new values of colour zero.
                check(cudaMemcpyAsync(z, z - n, n * sizeof(float4), cudaMemcpyDeviceToDevice, st), "colour iterate");
                if (k == 0 && first_application)
                    check(cudaEventRecord(first_application, st), "time first colour application");
                for (int side = 0; side < 2; ++side) {
                    const int* e = layout.x_end[side];
                    Range range{side ? layout.x_end[0][3] : 0, e[0], e[1], e[2], e[3]};
                    // H as packed words where its columns fit them, as plain pairs where not (pack.fit).
                    if (pack.mode & 4)
                        xu<<<blocks, THREADS, 0, st>>>(range, layout.device_x, hs, pack.h.p, z, x);
                    else
                        xu<<<blocks, THREADS, 0, st>>>(range, layout.device_x, hs, h_plain, z, x);
                    const int first = side ? layout.f_first : 0, end = side ? n : layout.f_first;
                    if constexpr (Mixed)
                        launch_group_partials(st, Gate{}, groups[side], x, mixed.partial_rgb);
                    // F as 15/15/14-bit words with a 20-bit column (mode 2), or a whole column beside three halves (mode 1).
                    auto apply = [&](auto terms) {
                        if constexpr (Mixed)
                            fb_mixed<<<blocks, THREADS, 0, st>>>(side, first, end, bounds.p, rows.p, fs, terms, x, rhs, z,
                                                                 mixed);
                        else
                            fb<<<blocks, THREADS, 0, st>>>(side, first, end, bounds.p, rows.p, fs, terms, x, rhs, z);
                    };
                    if (pack.mode & 2)
                        apply(compact::Terms{pack.f.p});
                    else
                        apply(HalfTerms{pack.cols.p, pack.rgb.p, 1.f});
                }
            }
            gram<<<dim3(blocks, 3), THREADS, 0, st>>>(n, reinterpret_cast<const float*>(history.p), partial.p);
            solve<<<3, THREADS, 0, st>>>(blocks, partial.p, coeff.p);
            combine<<<blocks, THREADS, 0, st>>>(n, history.p, coeff.p, solution);
            check_launch("colour minimal residual");
            std::printf("COLOUR_LOOP sweeps=%d first=%d second=%d x_rows=%d/%d h_terms=%d/%d history_bytes=%zu\n",
                        sweeps, layout.f_first, n - layout.f_first, layout.x_end[0][3],
                        layout.x_end[1][3] - layout.x_end[0][3], layout.h_terms[0], layout.h_terms[1],
                        history.n * sizeof(float4));
        }
    };
}  // namespace colour
