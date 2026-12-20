// The field iteration on the GPU (include/bolt/backend/solve/cuda_solver.hpp).
//
// Layout on the device:
//   F = B + G merged into one CSR by destination row with int32 row starts: a row holds its
//   B terms and then its G terms (`b_end[i]` ends the B part, so that B alone is a prefix).
//   A term is 16 bytes {r, g, b, column} (one aligned vector load, streamed past the L2).
//   H, P H: {weight, column} 8-byte terms, int32 starts. Iterates: float4 a colour (the
//   gathered vectors then fit one sector a term and stay resident in the L2).
// Kernels: a group of W lanes a row (W from the mean row length), grid-stride over rows,
//   the convergence sums reduced a block and added with one atomic a block and sum.
// Control: each round ends with a judge that applies the CPU loop's stopping rule on the
//   device (ctl.done). Every later kernel of the round and of later rounds returns at
//   once when done is set. Two rounds (the ping-pong directions) are one CUDA graph; the host
//   launches graph k+1 before it reads graph k's done flag, so the GPU never waits for the
//   host and the round counts are exactly those of the per-round check.
// Coarse: A_c^-1 P (a channel, nc x nc, from the uploaded LU) is formed once an upload with
//   cuBLAS trsm, so a correction is R T d, one dense gemv a channel and the prolongation.
//   BOLT_GPU_TRSV=1 keeps the substitution with cublasStrsv (inside the graph) instead.
// Env: BOLT_GPU_VERBOSE=1 prints device memory, row-length statistics, bytes a round and
//   the compressed loop's projected changes and fine residuals.
//   BOLT_GPU_NOGRAPH=1 launches the kernels directly; BOLT_GPU_FBW=4|8|16|32 forces the
//   lanes a row of F.
#include "bolt/backend/solve/cuda_solver.hpp"
#include "bolt/core/solve_fast.hpp"
#include "mixed_groups.cuh"
#include "low_rank_groups.cuh"

#include "cublas_lazy.hpp"
// the solver's six cuBLAS entries by the lazy loader (cublas_lazy.hpp)
#undef cublasCreate
#undef cublasDestroy
#undef cublasSetStream
#undef cublasStrsv
#undef cublasStrsm
#undef cublasSgeam
#define cublasCreate lazy_blas::create
#define cublasDestroy lazy_blas::destroy
#define cublasSetStream lazy_blas::set_stream
#define cublasStrsv lazy_blas::strsv
#define cublasStrsm lazy_blas::strsm
#define cublasSgeam lazy_blas::sgeam
#include <cuda_fp16.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

namespace bolt::cuda {
#include "field_moments.cuh"

    PackedScalar::PackedScalar(const std::vector<int>& starts, const std::vector<int>& cols,
                               const std::vector<float>& vals)
        : start(starts) {
        if ((!start.empty() && (start.front() != 0 || start.size() - 1 > INT32_MAX)) || cols.size() != vals.size() ||
            cols.size() != static_cast<std::size_t>(start.empty() ? 0 : start.back())) {
            throw std::invalid_argument("cuda solve: scalar CSR shape");
        }
        for (std::size_t i = 1; i < start.size(); ++i) {
            if (start[i] < start[i - 1])
                throw std::invalid_argument("cuda solve: decreasing scalar row starts");
            max_row = std::max(max_row, start[i] - start[i - 1]);
        }
        // Allocate without zero-filling. Each term is written once in the original row order.
        if (!cols.empty())
            terms.reset(new Term[cols.size()]);
        for (std::size_t k = 0; k < cols.size(); ++k)
            terms[k] = Term{vals[k], cols[k]};
    }

    namespace {

        void check(cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                std::string message = std::string("cuda solve: ") + what + ": " + cudaGetErrorString(e);
                if (e == cudaErrorNoKernelImageForDevice)
                    message += ". Rebuild with CMAKE_CUDA_ARCHITECTURES including this GPU";
                throw std::runtime_error(message);
            }
        }
        void check_blas(cublasStatus_t s, const char* what) {
            if (s != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("cuda solve: ") + what + ": cuBLAS status " + std::to_string(int(s)));
            }
        }
        void check_launch(const char* what) {
            check(cudaGetLastError(), what);
        }

        bool env_on(const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        }
        int env_int(const char* name, int fallback) {
            const char* v = std::getenv(name);
            return v && v[0] ? std::atoi(v) : fallback;
        }

        std::atomic<std::size_t> g_live_bytes{0}, g_peak_bytes{0};  // Buf bytes across solvers

        void check_allocation(cudaError_t status, const char* what, std::size_t bytes, bool pinned = false) {
            if (status != cudaErrorMemoryAllocation)
                return check(status, what);
            std::string message = std::string("cuda solve: ") + what + ": out of " +
                                  (pinned ? "pinned host" : "device") + " memory, requested " + std::to_string(bytes) +
                                  " bytes";
            std::size_t available, total;
            if (!pinned && cudaMemGetInfo(&available, &total) == cudaSuccess)
                message += ", free " + std::to_string(available) + " of " + std::to_string(total) + " bytes";
            throw std::runtime_error(message);
        }

        // The three operator producers own distinct nonblocking streams.
        // Order their temporary storage with their uploads, independent of
        // the sweep queue. Transferred buffers survive through consumption.
        thread_local cudaStream_t staging_stream = nullptr;
        struct StageStorage {
            cudaStream_t previous = staging_stream;
            explicit StageStorage(cudaStream_t stream) {
                const auto* scene = std::getenv("BOLT_KEPT_SCENE");
                const auto* t1 = std::getenv("BOLT_KEPT_T1");
                const auto* background = std::getenv("BOLT_DEPOSIT_WIRE");
                if (scene && *scene == '1' && ((t1 && *t1 == '1') || (background && *background == '1')))
                    staging_stream = stream;
            }
            ~StageStorage() { staging_stream = previous; }
        };
        template <class T> struct Buf {
            T* p = nullptr;
            std::size_t n = 0;
            void reset(std::size_t count, const char* what = "device buffer") {
                if (count == n && p)
                    return;
                release();
                if (count) {
                    if (count > SIZE_MAX / sizeof(T))
                        throw std::length_error("cuda solve: buffer size overflow");
                    const std::size_t bytes = count * sizeof(T);
                    check_allocation(staging_stream ? cudaMallocAsync(&p, bytes, staging_stream)
                                                    : cudaMalloc(&p, bytes),
                                     what, bytes);
                    n = count;
                    const auto live = (g_live_bytes += bytes);
                    auto peak = g_peak_bytes.load();
                    while (peak < live && !g_peak_bytes.compare_exchange_weak(peak, live)) {
                    }
                }
            }
            void release() {
                if (p) {
                    if (staging_stream)
                        cudaFreeAsync(p, staging_stream);
                    else
                        cudaFree(p);
                    g_live_bytes -= n * sizeof(T);
                }
                p = nullptr;
                n = 0;
            }
            void put(const T* src, std::size_t count) {
                reset(count);
                if (count)
                    check(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice), "copy to device");
            }
            void put(const std::vector<T>& v) { put(v.data(), v.size()); }
            void swap(Buf& other) {
                std::swap(p, other.p);
                std::swap(n, other.n);
            }
            Buf() = default;
            Buf(const Buf&) = delete;
            Buf& operator=(const Buf&) = delete;
            ~Buf() { release(); }
        };

        // A colour term (16 bytes) and a scalar term (8 bytes); the column's bits in the last float.
        struct alignas(16) Term3 {
            float r, g, b;
            int col;
        };
        static_assert(sizeof(Term3) == sizeof(float4) && sizeof(PackedScalar::Term) == sizeof(float2), "term layout");

        Term3* pin_slots(int& slots, std::size_t& cap, std::size_t min_cap) {
            Term3* staging = nullptr;
            // Keep both slots while shrinking the contiguous allocation. If two
            // longest rows cannot be pinned, reuse a single slot after its event.
            for (;;) {
                const auto bytes = slots * cap * sizeof(Term3);
                const auto status = cudaMallocHost(&staging, bytes);
                if (status != cudaErrorMemoryAllocation || (slots == 1 && cap == min_cap)) {
                    check_allocation(status, "F staging", bytes, true);
                    break;
                }
                // Clear the handled failure without swallowing a different CUDA error.
                const auto last = cudaGetLastError();
                if (last != cudaErrorMemoryAllocation)
                    check(last, "before staging retry");
                if (cap > min_cap)
                    cap = std::max(cap / 2, min_cap);
                else
                    slots = 1;
            }
            return staging;
        }

        // Row starts in int32 (the terms of one matrix stay below 2^31).
        std::vector<int> starts32(const HostCsr& h, const char* what) {
            if (h.rows == 0)
                return {0};
            const auto& s = h.start;
            if (h.rows < 0 || s.size() < static_cast<std::size_t>(h.rows) + 1)
                throw std::runtime_error(std::string("cuda solve: ") + what + ": short row starts");
            std::vector<int> out(static_cast<std::size_t>(h.rows) + 1);
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (s[i] < 0 || s[i] > INT32_MAX)
                    throw std::runtime_error(std::string("cuda solve: ") + what + ": over 2^31 terms");
                out[i] = static_cast<int>(s[i]);
            }
            return out;
        }

        // A scalar CSR on the device: int32 starts, {w, col} terms.
        struct DevScalar {
            int rows = 0;
            long long nnz = 0;
            int max_row = 0;
            Buf<int> start;
            Buf<PackedScalar::Term> terms;
            void put(const PackedScalar& h) {
                rows = h.rows();
                nnz = rows > 0 ? h.start.back() : 0;
                max_row = h.max_row;
                start.put(h.start);
                terms.put(h.terms.get(), static_cast<std::size_t>(nnz));
            }
        };

        // Accumulators of one round: sum |a - b| a channel, sum |a| a channel, a nonfinite count.
        struct Acc {
            double s[6];
            unsigned int nonfinite;
            unsigned int pad;
        };

        // The loop's state on the device.
        struct Ctl {
            Acc acc;
            int round, done, status, failed_round;
            int corrections, certificates, applications, cert;
            double last_change;
            int ordered_rechecks;
        };

        // A kernel returns at once when ctl->done (and, with `cert`, when no certificate is due).
        struct Gate {
            const int* done = nullptr;
            const int* cert = nullptr;
            __device__ bool skip() const { return (done && *done) || (cert && !*cert); }
        };

        constexpr int THREADS = 256;

        int lanes_for(long long nnz, long long rows) {
            if (rows <= 0)
                return 32;
            const double mean = static_cast<double>(nnz) / static_cast<double>(rows);
            return mean >= 24 ? 32 : mean >= 12 ? 16 : mean >= 6 ? 8 : 4;
        }

        __device__ __forceinline__ float& comp(float4& v, int ch) {
            return reinterpret_cast<float*>(&v)[ch];
        }
        __device__ __forceinline__ float comp(const float4& v, int ch) {
            return reinterpret_cast<const float*>(&v)[ch];
        }

        // CUDA 12 can still target devices without native FP64 atomic addition.
        __device__ void add_sum(double* sum, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
            auto* bits = reinterpret_cast<unsigned long long*>(sum);
            auto old = *bits;
            for (;;) {
                const auto expected = old;
                old = atomicCAS(bits, expected, __double_as_longlong(__longlong_as_double(expected) + value));
                if (old == expected)
                    return;  // Compare bits even for a nonfinite sum.
            }
#else
            atomicAdd(sum, value);
#endif
        }

        // Adds the block's sums into acc (one atomic a block and sum).
        __device__ void block_acc(Acc* acc, double v0, double v1, double v2, double v3, double v4, double v5,
                                  unsigned int bad) {
            __shared__ double sh[6][THREADS / 32];
            __shared__ unsigned int shb[THREADS / 32];
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, off);
                v1 += __shfl_down_sync(0xffffffffu, v1, off);
                v2 += __shfl_down_sync(0xffffffffu, v2, off);
                v3 += __shfl_down_sync(0xffffffffu, v3, off);
                v4 += __shfl_down_sync(0xffffffffu, v4, off);
                v5 += __shfl_down_sync(0xffffffffu, v5, off);
                bad += __shfl_down_sync(0xffffffffu, bad, off);
            }
            const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
            if (l == 0) {
                sh[0][w] = v0;
                sh[1][w] = v1;
                sh[2][w] = v2;
                sh[3][w] = v3;
                sh[4][w] = v4;
                sh[5][w] = v5;
                shb[w] = bad;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                double t[6] = {0, 0, 0, 0, 0, 0};
                unsigned int b = 0;
                for (int k = 0; k < THREADS / 32; ++k) {
                    for (int q = 0; q < 6; ++q)
                        t[q] += sh[q][k];
                    b += shb[k];
                }
                for (int q = 0; q < 6; ++q)
                    if (t[q] != 0.0)
                        add_sum(&acc->s[q], t[q]);
                if (b)
                    atomicAdd(&acc->nonfinite, b);
            }
        }

        __global__ void k_field_drift(int n, const float4* field, const float4* reference, Acc* acc) {
            double diff = 0, norm = 0;
            unsigned int bad = 0;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                const float4 a = field[i], b = reference[i];
                const double x = b.x, y = b.y, z = b.z;
                const double dx = a.x - x, dy = a.y - y, dz = a.z - z;
                diff += dx * dx + dy * dy + dz * dz;
                norm += x * x + y * y + z * z;
                bad += !isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z);
            }
            block_acc(acc, diff, norm, 0, 0, 0, 0, bad);
        }

        template <int W> __device__ __forceinline__ void group_sum(float& s0, float& s1, float& s2) {
#pragma unroll
            for (int off = W / 2; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, off, W);
                s1 += __shfl_xor_sync(0xffffffffu, s1, off, W);
                s2 += __shfl_xor_sync(0xffffffffu, s2, off, W);
            }
        }

        // The change of one unknown into the sums; bad where an input, the difference or a value is
        // not finite (the CPU's float sums would be).
        __device__ __forceinline__ void change_of(const float4& y, const float4& p, double& d0, double& d1, double& d2,
                                                  double& t0, double& t1, double& t2, unsigned int& bad) {
            const float a0 = fabsf(y.x - p.x), a1 = fabsf(y.y - p.y), a2 = fabsf(y.z - p.z);
            const bool ok = isfinite(y.x) && isfinite(y.y) && isfinite(y.z) && isfinite(p.x) && isfinite(p.y) &&
                            isfinite(p.z) && isfinite(a0) && isfinite(a1) && isfinite(a2);
            bad += ok ? 0u : 1u;
            d0 += a0;
            d1 += a1;
            d2 += a2;
            t0 += fabsf(y.x);
            t1 += fabsf(y.y);
            t2 += fabsf(y.z);
        }

        // The terms of a colour matrix: 16-byte {r, g, b, col} (Full) or, with BOLT_GPU_HALF, int32
        // columns and three fp16 weights scaled by a power of two (Half; 10 bytes a term).
        struct FullTerms {
            const float4* t;
            __device__ __forceinline__ float4 operator()(int k) const { return __ldcs(t + k); }
            __device__ __forceinline__ float scale() const { return 1.f; }
            float scale_host() const { return 1.f; }
        };
        struct HalfTerms {
            const int* c;
            const unsigned short* w;
            float inv_scale;
            __device__ __forceinline__ float4 operator()(int k) const {
                const int col = __ldcs(c + k);
                const unsigned short* q = w + 3 * static_cast<std::size_t>(k);
                const float r = __half2float(__ushort_as_half(__ldcs(q)));
                const float g = __half2float(__ushort_as_half(__ldcs(q + 1)));
                const float b = __half2float(__ushort_as_half(__ldcs(q + 2)));
                return make_float4(r, g, b, __int_as_float(col));
            }
            __device__ __forceinline__ float scale() const { return inv_scale; }
            float scale_host() const { return inv_scale; }
        };

        // y = F x + b over rows [0, n): the terms [rs[i], end) with end = b_end[i] (B only) or rs[i+1].
        // With `prev`: d = y - prev and the change sums of (y, prev) into acc. y, b, d may be null.
        __device__ void add_mixed_row(MixedRows rows, int i, float4& value) {
            for (int k = rows.row_start[i]; k < rows.row_start[i + 1]; ++k) {
                const auto ref = rows.refs[k];
                const auto partial = rows.partial_rgb[ref.partial];
                const float scale = ref.scale_exit && rows.exit_scale ? rows.exit_scale[i] : 1.f;
                value.x = fmaf(partial.x, scale, value.x);
                value.y = fmaf(partial.y, scale, value.y);
                value.z = fmaf(partial.z, scale, value.z);
            }
        }

        template <int W, class L, bool Mixed>
        __device__ __forceinline__ void
        fb_rows(Gate g, int n, const int* __restrict__ rs, const int* __restrict__ b_end, L terms,
                const float4* __restrict__ x, const float4* __restrict__ b, float4* __restrict__ y,
                const float4* __restrict__ prev, float4* __restrict__ d, Acc* acc, MixedRows mixed) {
            if (g.skip())
                return;
            const int lane = threadIdx.x & (W - 1);
            constexpr int PER_WARP = 32 / W;
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            double d0 = 0, d1 = 0, d2 = 0, t0 = 0, t1 = 0, t2 = 0;
            unsigned int bad = 0;
            for (int base = warp * PER_WARP; base < n; base += warps * PER_WARP) {
                const int i = base + ((threadIdx.x & 31) / W);
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                if (i < n) {
                    // Stored offsets fit signed int. A lane's one-past cursor and
                    // lookahead can exceed INT_MAX by up to two warp widths.
                    const unsigned beg = rs[i];
                    const unsigned end = b_end ? b_end[i] : rs[i + 1];
                    unsigned k = beg + lane;
                    for (; k + W < end; k += 2 * W) {
                        const float4 e0 = terms(k), e1 = terms(k + W);
                        const float4 x0 = __ldg(x + __float_as_int(e0.w)), x1 = __ldg(x + __float_as_int(e1.w));
                        s0 = fmaf(e0.x, x0.x, s0);
                        s1 = fmaf(e0.y, x0.y, s1);
                        s2 = fmaf(e0.z, x0.z, s2);
                        s0 = fmaf(e1.x, x1.x, s0);
                        s1 = fmaf(e1.y, x1.y, s1);
                        s2 = fmaf(e1.z, x1.z, s2);
                    }
                    if (k < end) {
                        const float4 e0 = terms(k);
                        const float4 x0 = __ldg(x + __float_as_int(e0.w));
                        s0 = fmaf(e0.x, x0.x, s0);
                        s1 = fmaf(e0.y, x0.y, s1);
                        s2 = fmaf(e0.z, x0.z, s2);
                    }
                }
                group_sum<W>(s0, s1, s2);
                if (i < n && lane == 0) {
                    const float sc = terms.scale();
                    float4 v = make_float4(s0 * sc, s1 * sc, s2 * sc, 0.f);
                    if constexpr (Mixed)
                        add_mixed_row(mixed, i, v);
                    if (b) {
                        const float4 bb = b[i];
                        v.x += bb.x;
                        v.y += bb.y;
                        v.z += bb.z;
                    }
                    if (y)
                        y[i] = v;
                    if (prev) {
                        const float4 p = prev[i];
                        change_of(v, p, d0, d1, d2, t0, t1, t2, bad);
                        if (d)
                            d[i] = make_float4(v.x - p.x, v.y - p.y, v.z - p.z, 0.f);
                    }
                }
            }
            if (acc)
                block_acc(acc, d0, d1, d2, t0, t1, t2, bad);
        }

        template <int W, class L>
        __global__ void __launch_bounds__(THREADS)
            k_fb(Gate g, int n, const int* rs, const int* b_end, L terms, const float4* x, const float4* b, float4* y,
                 const float4* prev, float4* d, Acc* acc) {
            fb_rows<W, L, false>(g, n, rs, b_end, terms, x, b, y, prev, d, acc, {});
        }

        template <class L>
        __global__ void __launch_bounds__(THREADS)
            k_fb_mixed(Gate g, int n, const int* rs, const int* b_end, L terms, const float4* x, const float4* b,
                       float4* y, const float4* prev, float4* d, Acc* acc, MixedRows mixed) {
            fb_rows<32, L, true>(g, n, rs, b_end, terms, x, b, y, prev, d, acc, mixed);
        }

        // F's rows by length (BOLT_GPU_BINS, default on): short rows (<= short_max terms, empty ones
        // too) 4 lanes each, mid rows a warp each, long rows (> seg_len) cut into segments of seg_len
        // terms, a warp a segment, whose partial sums k_fb_long adds in order (deterministic).
        // The longest work is taken first.
        struct BinView {
            const int* rs;
            int n_short, n_mid, n_seg, n_long, seg_len;
            const int* short_rows;
            const int* mid_rows;
            const int* seg_row;
            const int* seg_beg;
            const int* long_rows;
            const int* long_seg;  // n_long + 1 starts into the segments
            float4* partial;
            const int* device_counts;
        };
        // What follows a row's sum: y = s scale + b, and with prev d = y - prev and the change sums.
        struct Epi {
            const float4* b;
            float4* y;
            const float4* prev;
            float4* d;
        };
        struct Sums {
            double v[6] = {0, 0, 0, 0, 0, 0};
            unsigned int bad = 0;
        };
        __device__ __forceinline__ void finish(const Epi& e, int i, float s0, float s1, float s2, float sc, Sums& z) {
            float4 v = make_float4(s0 * sc, s1 * sc, s2 * sc, 0.f);
            if (e.b) {
                const float4 bb = e.b[i];
                v.x += bb.x;
                v.y += bb.y;
                v.z += bb.z;
            }
            if (e.y)
                e.y[i] = v;
            if (e.prev) {
                const float4 p = e.prev[i];
                change_of(v, p, z.v[0], z.v[1], z.v[2], z.v[3], z.v[4], z.v[5], z.bad);
                if (e.d)
                    e.d[i] = make_float4(v.x - p.x, v.y - p.y, v.z - p.z, 0.f);
            }
        }
        template <int W, class L>
        __device__ __forceinline__ void row_sum(const L& terms, const float4* __restrict__ x, unsigned beg,
                                                unsigned end, int lane, float& s0, float& s1, float& s2) {
            unsigned k = beg + lane;
            for (; k + W < end; k += 2 * W) {
                const float4 e0 = terms(k), e1 = terms(k + W);
                const float4 x0 = __ldg(x + __float_as_int(e0.w)), x1 = __ldg(x + __float_as_int(e1.w));
                s0 = fmaf(e0.x, x0.x, s0);
                s1 = fmaf(e0.y, x0.y, s1);
                s2 = fmaf(e0.z, x0.z, s2);
                s0 = fmaf(e1.x, x1.x, s0);
                s1 = fmaf(e1.y, x1.y, s1);
                s2 = fmaf(e1.z, x1.z, s2);
            }
            if (k < end) {
                const float4 e0 = terms(k);
                const float4 x0 = __ldg(x + __float_as_int(e0.w));
                s0 = fmaf(e0.x, x0.x, s0);
                s1 = fmaf(e0.y, x0.y, s1);
                s2 = fmaf(e0.z, x0.z, s2);
            }
        }
        template <class L>
        __global__ void __launch_bounds__(THREADS)
            k_fb_bins(Gate g, BinView v, L terms, const float4* __restrict__ x, Epi e, Acc* acc) {
            if (g.skip())
                return;
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            const int lane = threadIdx.x & 31;
            if (v.device_counts) {
                v.n_short = v.device_counts[0];
                v.n_mid = v.device_counts[1];
                v.n_seg = v.device_counts[2];
            }
            const float sc = terms.scale();
            Sums z;
            for (int q = warp; q < v.n_seg; q += warps) {
                const int r = v.seg_row[q], beg = v.seg_beg[q];
                // Clamp the length before adding. The padded end can exceed INT32_MAX.
                const int end = beg + min(v.seg_len, v.rs[r + 1] - beg);
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                row_sum<32>(terms, x, beg, end, lane, s0, s1, s2);
                group_sum<32>(s0, s1, s2);
                if (lane == 0)
                    v.partial[q] = make_float4(s0, s1, s2, 0.f);
            }
            for (int q = warp; q < v.n_mid; q += warps) {
                const int i = v.mid_rows[q];
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                row_sum<32>(terms, x, v.rs[i], v.rs[i + 1], lane, s0, s1, s2);
                group_sum<32>(s0, s1, s2);
                if (lane == 0)
                    finish(e, i, s0, s1, s2, sc, z);
            }
            for (int base = warp * 8; base < v.n_short; base += warps * 8) {
                const int q = base + (lane >> 2);
                const int i = q < v.n_short ? v.short_rows[q] : -1;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                if (i >= 0)
                    row_sum<4>(terms, x, v.rs[i], v.rs[i + 1], lane & 3, s0, s1, s2);
                group_sum<4>(s0, s1, s2);
                if (i >= 0 && (lane & 3) == 0)
                    finish(e, i, s0, s1, s2, sc, z);
            }
            if (acc)
                block_acc(acc, z.v[0], z.v[1], z.v[2], z.v[3], z.v[4], z.v[5], z.bad);
        }
        // The long rows: their segments' partial sums in order, then the row's epilogue.
        __global__ void __launch_bounds__(THREADS) k_fb_long(Gate g, BinView v, float sc, Epi e, Acc* acc) {
            if (g.skip())
                return;
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            const int lane = threadIdx.x & 31;
            Sums z;
            if (v.device_counts)
                v.n_long = v.device_counts[3];
            for (int q = warp; q < v.n_long; q += warps) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                const int off = v.device_counts ? 2 * q : q;
                for (int k = v.long_seg[off] + lane; k < v.long_seg[off + 1]; k += 32) {
                    const float4 p = v.partial[k];
                    s0 += p.x;
                    s1 += p.y;
                    s2 += p.z;
                }
                group_sum<32>(s0, s1, s2);
                if (lane == 0)
                    finish(e, v.long_rows[q], s0, s1, s2, sc, z);
            }
            if (acc)
                block_acc(acc, z.v[0], z.v[1], z.v[2], z.v[3], z.v[4], z.v[5], z.bad);
        }

        int vec_blocks(long long n);
#include "mixed_dense.cuh"

        void launch_group_partials(cudaStream_t stream, Gate gate, MixedGroupView groups, const float4* x,
                                   float3* partial) {
            mixed_dense::launch(stream, gate, groups.dense, groups.dense_count, groups.col_ids, groups.dense_rgb, x,
                                partial);
            low_rank::launch(stream, gate, groups, x, partial);
        }

#include "compact.cuh"
#include "colour_loop.cuh"

        // x = u + H u (H's rows are the first h_rows unknowns; beyond them x = u).
        template <int W, class T>
        __global__ void __launch_bounds__(THREADS)
            k_xu(Gate g, int n, int h_rows, const int* __restrict__ hs, const T* __restrict__ ht,
                 const float4* __restrict__ u, float4* __restrict__ x) {
            if (g.skip())
                return;
            const int lane = threadIdx.x & (W - 1);
            constexpr int PER_WARP = 32 / W;
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            for (int base = warp * PER_WARP; base < n; base += warps * PER_WARP) {
                const int i = base + ((threadIdx.x & 31) / W);
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                if (i < h_rows) {
                    const unsigned beg = hs[i], end = hs[i + 1];
                    for (unsigned k = beg + lane; k < end; k += W) {
                        const float2 e = compact::load(ht, k);
                        const float4 v = __ldg(u + __float_as_int(e.y));
                        s0 = fmaf(e.x, v.x, s0);
                        s1 = fmaf(e.x, v.y, s1);
                        s2 = fmaf(e.x, v.z, s2);
                    }
                }
                group_sum<W>(s0, s1, s2);
                if (i < n && lane == 0) {
                    const float4 v = u[i];
                    x[i] = make_float4(v.x + s0, v.y + s1, v.z + s2, 0.f);
                }
            }
        }

        // x[j] = sum of members u + (P H u)[j]; with `prev`, the change sums of (x, prev).
        template <int W>
        __global__ void __launch_bounds__(THREADS)
            k_project(Gate g, int m, const int* __restrict__ ms, const int* __restrict__ mm, const int* __restrict__ ps,
                      const float2* __restrict__ pt, const float4* __restrict__ u, float4* __restrict__ x,
                      const float4* __restrict__ prev, Acc* acc) {
            if (g.skip())
                return;
            const int lane = threadIdx.x & (W - 1);
            constexpr int PER_WARP = 32 / W;
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            double d0 = 0, d1 = 0, d2 = 0, t0 = 0, t1 = 0, t2 = 0;
            unsigned int bad = 0;
            for (int base = warp * PER_WARP; base < m; base += warps * PER_WARP) {
                const int j = base + ((threadIdx.x & 31) / W);
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                if (j < m) {
                    const unsigned mb = ms[j], me = ms[j + 1];
                    for (unsigned a = mb + lane; a < me; a += W) {
                        const float4 v = __ldg(u + mm[a]);
                        s0 += v.x;
                        s1 += v.y;
                        s2 += v.z;
                    }
                    const unsigned pb = ps[j], pe = ps[j + 1];
                    for (unsigned a = pb + lane; a < pe; a += W) {
                        const float2 e = __ldcs(pt + a);
                        const float4 v = __ldg(u + __float_as_int(e.y));
                        s0 = fmaf(e.x, v.x, s0);
                        s1 = fmaf(e.x, v.y, s1);
                        s2 = fmaf(e.x, v.z, s2);
                    }
                }
                group_sum<W>(s0, s1, s2);
                if (j < m && lane == 0) {
                    const float4 v = make_float4(s0, s1, s2, 0.f);
                    x[j] = v;
                    if (prev)
                        change_of(v, prev[j], d0, d1, d2, t0, t1, t2, bad);
                }
            }
            if (acc)
                block_acc(acc, d0, d1, d2, t0, t1, t2, bad);
        }

        // F R: the terms of F whose column is a representative, the column renumbered to its reduced
        // index (the lift is zero elsewhere, so F R x skips the other terms exactly).
        __global__ void k_inverse_rep(int m, const int* __restrict__ rep, int* __restrict__ inv) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j < m)
                inv[rep[j]] = j;
        }
        __global__ void k_fr_count(int n, const int* __restrict__ rs, const float4* __restrict__ t,
                                   const int* __restrict__ inv, int* __restrict__ count) {
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            for (int i = warp; i < n; i += warps) {
                int c = 0;
                const unsigned beg = rs[i], end = rs[i + 1];
                for (unsigned k = beg + lane; k < end; k += 32)
                    c += inv[__float_as_int(t[k].w)] >= 0;
                for (int off = 16; off > 0; off >>= 1)
                    c += __shfl_xor_sync(0xffffffffu, c, off);
                if (lane == 0)
                    count[i] = c;
            }
        }
        __global__ void k_fr_fill(int n, const int* __restrict__ rs, const float4* __restrict__ t,
                                  const int* __restrict__ inv, const int* __restrict__ out_start,
                                  float4* __restrict__ out) {
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
            const int warps = (gridDim.x * blockDim.x) >> 5;
            for (int i = warp; i < n; i += warps) {
                int o = out_start[i];
                const unsigned end = rs[i + 1];
                for (unsigned k0 = rs[i]; k0 < end; k0 += 32) {
                    const unsigned k = k0 + lane;
                    float4 e = make_float4(0.f, 0.f, 0.f, 0.f);
                    int j = -1;
                    if (k < end) {
                        e = t[k];
                        j = inv[__float_as_int(e.w)];
                    }
                    const unsigned keep = __ballot_sync(0xffffffffu, j >= 0);
                    if (j >= 0) {
                        e.w = __int_as_float(j);
                        out[o + __popc(keep & ((1u << lane) - 1u))] = e;
                    }
                    o += __popc(keep);
                }
            }
        }

        __global__ void k_lift(Gate g, int m, const int* __restrict__ rep, const float4* __restrict__ x,
                               float4* __restrict__ lift) {
            if (g.skip())
                return;
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < m; j += gridDim.x * blockDim.x)
                lift[rep[j]] = x[j];
        }

        // e[ch * nc + k] = sum_c X_ch[k][c] r[c][ch]: X_ch = A_c^-1 P row-major; a warp a (ch, k).
        __global__ void k_coarse_gemv(Gate g, int nc, const float* __restrict__ X, const float4* __restrict__ r,
                                      float* __restrict__ e) {
            if (g.skip())
                return;
            const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
            if (row >= 3 * nc)
                return;
            const int ch = row / nc, k = row - ch * nc;
            const float* xr = X + (static_cast<std::size_t>(ch) * nc + k) * nc;
            float s = 0.f;
            for (int c = lane; c < nc; c += 32)
                s = fmaf(xr[c], comp(r[c], ch), s);
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0)
                e[row] = s;
        }

        // Columns [c0, c0 + R) of X_ch = A_c^-1 P = U^-1 L^-1 P, a block (blockIdx.y the channel):
        // lt = (L U) transposed a channel (lt[k nc + i] = LU[i][k], so a column is contiguous), the
        // R right-hand sides in shared memory; X row-major.
        __global__ void k_lu_inverse(int nc, int R, const float* __restrict__ lt_all, const int* __restrict__ perm_all,
                                     float* __restrict__ X_all) {
            extern __shared__ float y[];
            const std::size_t nn = static_cast<std::size_t>(nc) * nc;
            const int ch = blockIdx.y;
            const float* lt = lt_all + ch * nn;
            const int* perm = perm_all + static_cast<std::size_t>(ch) * nc;
            float* X = X_all + ch * nn;
            const int c0 = blockIdx.x * R;
            const int nr = min(R, nc - c0);
            for (int idx = threadIdx.x; idx < R * nc; idx += blockDim.x) {
                const int r = idx / nc, k = idx - r * nc;
                y[idx] = (r < nr && perm[k] == c0 + r) ? 1.f : 0.f;  // (P e_c)[k] = [perm[k] == c]
            }
            __syncthreads();
            // L z = P e_c, L unit lower: column k below the diagonal is lt[k nc + i], i > k.
            for (int k = 0; k + 1 < nc; ++k) {
                const float* col = lt + static_cast<std::size_t>(k) * nc;
                for (int i = k + 1 + threadIdx.x; i < nc; i += blockDim.x) {
                    const float l = col[i];
                    for (int r = 0; r < nr; ++r)
                        y[r * nc + i] = fmaf(-l, y[r * nc + k], y[r * nc + i]);
                }
                __syncthreads();
            }
            // U x = z: U[k][k] = lt[k nc + k], column k above the diagonal lt[k nc + i], i < k.
            for (int k = nc - 1; k >= 0; --k) {
                const float* col = lt + static_cast<std::size_t>(k) * nc;
                const float dk = col[k];
                float xk[8];
                const int rr = min(nr, 8);
                for (int r = 0; r < rr; ++r)
                    xk[r] = y[r * nc + k] / dk;
                __syncthreads();
                for (int i = threadIdx.x; i < k; i += blockDim.x) {
                    const float u = col[i];
                    for (int r = 0; r < rr; ++r)
                        y[r * nc + i] = fmaf(-u, xk[r], y[r * nc + i]);
                }
                if (threadIdx.x < rr)
                    y[threadIdx.x * nc + k] = xk[threadIdx.x];
                __syncthreads();
            }
            for (int idx = threadIdx.x; idx < nr * nc; idx += blockDim.x) {
                const int r = idx / nc, k = idx - r * nc;
                X[static_cast<std::size_t>(k) * nc + c0 + r] = y[idx];
            }
        }

        // e[ch * nc + k] = r[perm_ch[k]][ch] (the BOLT_GPU_TRSV path).
        __global__ void k_permute(Gate g, int nc, const int* __restrict__ p0, const int* __restrict__ p1,
                                  const int* __restrict__ p2, const float4* __restrict__ r, float* __restrict__ e) {
            if (g.skip())
                return;
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= nc)
                return;
            e[k] = r[p0[k]].x;
            e[nc + k] = r[p1[k]].y;
            e[2 * nc + k] = r[p2[k]].z;
        }

        // u += P e, a block a group: a channel's decrement is rejected where a member would go negative.
        __global__ void k_prolong(Gate g, int nc, const int* __restrict__ gs, const int* __restrict__ gm,
                                  const float* __restrict__ share, const float* __restrict__ e,
                                  float4* __restrict__ u) {
            if (g.skip())
                return;
            const int c = blockIdx.x;
            const int beg = gs[c], end = gs[c + 1];
            for (int ch = 0; ch < 3; ++ch) {
                const float delta = e[ch * nc + c];
                if (delta < 0.f) {
                    int neg = 0;
                    for (int a = beg + threadIdx.x; a < end; a += blockDim.x) {
                        const int m = gm[a];
                        if (comp(u[m], ch) + __fmul_rn(delta, share[m]) < 0.f)
                            neg = 1;
                    }
                    if (__syncthreads_or(neg))
                        continue;
                }
                for (int a = beg + threadIdx.x; a < end; a += blockDim.x) {
                    const int m = gm[a];
                    comp(u[m], ch) = __fadd_rn(comp(u[m], ch), __fmul_rn(delta, share[m]));
                }
            }
        }

        __global__ void k_from3(int n, const float* __restrict__ a, float4* __restrict__ o) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
                o[i] = make_float4(a[3 * i], a[3 * i + 1], a[3 * i + 2], 0.f);
        }
        __global__ void k_to3(int n, const float4* __restrict__ a, float* __restrict__ o) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                const float4 v = a[i];
                o[3 * i] = v.x;
                o[3 * i + 1] = v.y;
                o[3 * i + 2] = v.z;
            }
        }

        // The sums are usable: finite and within float range (the CPU sums in float).
        __device__ bool sums_ok(const Acc& a) {
            if (a.nonfinite)
                return false;
            for (int q = 0; q < 6; ++q)
                if (!(a.s[q] <= static_cast<double>(FLT_MAX)))
                    return false;
            return true;
        }
        // The worst channel's ratio; zero_rule 0: a zero total gives 0 (standard), 1: (diff != 0).
        __device__ double worst_of(const Acc& a, int zero_rule) {
            double w = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                const double r =
                    a.s[3 + ch] > 0.0 ? a.s[ch] / a.s[3 + ch] : (zero_rule ? (a.s[ch] != 0.0 ? 1.0 : 0.0) : 0.0);
                w = w > r ? w : r;
            }
            return w;
        }
        __device__ Acc take(Ctl* c) {
            const Acc a = c->acc;
            for (int q = 0; q < 6; ++q)
                c->acc.s[q] = 0.0;
            c->acc.nonfinite = 0;
            return a;
        }

        // A fixed budget reports the final change without testing convergence.
        __global__ void k_finish_fine(Ctl* c, int rounds) {
            c->round = c->applications = rounds;
            if (!sums_ok(c->acc)) {
                c->status = 2;
                c->failed_round = rounds;
            } else {
                c->last_change = worst_of(c->acc, 0);
            }
        }

        // The standard round's stopping rule (solve.cpp): after u' = F x + b.
        __global__ void k_judge_standard(Ctl* c, float stop, int max_rounds, int with_coarse, bool exact) {
            if (c->done)
                return;
            const Acc a = take(c);
            const int it = ++c->round;
            ++c->applications;
            if (!sums_ok(a)) {
                c->status = 2;
                c->failed_round = it;
                c->done = 1;
                return;
            }
            c->last_change = exact ? static_cast<float>(worst_of(a, 0)) : worst_of(a, 0);
            if (c->last_change <= stop) {
                c->done = 1;
                return;
            }
            if (it >= max_rounds) {
                c->status = 1;
                c->done = 1;
                return;
            }
            if (with_coarse)
                ++c->corrections;
        }

        // response::relative sums nonnegative float terms in index order. Each term sees at
        // most n-1 rounded additions. For a ratio of sums the smaller/larger ratio per step
        // is at least (1-u)/(1+u) >= 1-epsilon, where u = epsilon/2. Bound the product by
        // 1 minus the sum of the errors, including division and both precisions. This only
        // selects a recomputation. Subnormal stops and possible float overflow need it too.
        __device__ bool needs_ordered_sums(const Acc& a, int n, double ratio, float stop) {
            const double factor = 1.0 - (n + 1.0) * (FLT_EPSILON + DBL_EPSILON);
            if (factor <= 0.0 || stop < FLT_MIN) {
                return true;
            }
            for (int q = 0; q < 6; ++q) {
                if (a.s[q] >= FLT_MAX * factor) {
                    return true;
                }
            }
            return ratio * factor <= stop && stop * factor <= ratio;
        }

        // One warp per channel. Load consecutive entries together, then add in exactly
        // the CPU order on these GPU iterates. Zero padding keeps the final warp active.
        __device__ void ordered_sums(Acc& a, int n, const float4* next, const float4* prev) {
            const int ch = threadIdx.x >> 5, lane = threadIdx.x & 31;
            float diff = 0.f, total = 0.f;
            for (long long base = 0; base < n; base += 32) {
                const long long i = base + lane;
                const float v = i < n ? comp(next[i], ch) : 0.f;
                const float p = i < n ? comp(prev[i], ch) : 0.f;
                const float d = fabsf(v - p), t = fabsf(v);
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    diff = __fadd_rn(diff, __shfl_sync(0xffffffffu, d, j));
                    total = __fadd_rn(total, __shfl_sync(0xffffffffu, t, j));
                }
            }
            if (!lane) {
                a.s[ch] = diff;
                a.s[3 + ch] = total;
            }
        }

        // The reference sums B in triplet order, then adds a separate G subtotal.
        // For a scaled private exit only, it scales each block's subtotal.
        __device__ void add_term(float4& sum, float4 w, float4 x) {
            sum.x = __fadd_rn(sum.x, __fmul_rn(w.x, x.x));
            sum.y = __fadd_rn(sum.y, __fmul_rn(w.y, x.y));
            sum.z = __fadd_rn(sum.z, __fmul_rn(w.z, x.z));
        }
        __device__ float4 scalar_weight(float a) {
            return make_float4(a, a, a, 0.f);
        }

        // All lanes load and multiply adjacent terms. Broadcast the rounded
        // products in index order so the row sum matches the host recurrence.
        __device__ float4 warp_product(const float4* terms, const float4* x, int first, int end) {
            float4 sum{};
            for (long long k = first; k < end; k += 32) {
                const auto j = k + (threadIdx.x & 31);
                float4 p{};
                if (j < end) {
                    const auto t = terms[j];
                    const auto v = x[__float_as_int(t.w)];
                    p = make_float4(__fmul_rn(t.x, v.x), __fmul_rn(t.y, v.y), __fmul_rn(t.z, v.z), 0.f);
                }
#pragma unroll
                for (int lane = 0; lane < 32; ++lane) {
                    sum.x = __fadd_rn(sum.x, __shfl_sync(0xffffffffu, p.x, lane));
                    sum.y = __fadd_rn(sum.y, __shfl_sync(0xffffffffu, p.y, lane));
                    sum.z = __fadd_rn(sum.z, __shfl_sync(0xffffffffu, p.z, lane));
                }
            }
            return sum;
        }

        template <bool Warp>
        __global__ void k_exact_rows(Gate gate, int n, const int* rs, const int* be, const float4* terms,
                                     const float4* x, const float4* rhs, float4* y, const float4* prev, float4* d,
                                     bool with_g, const int* offsets, const ExitTerm* exits, const int* indices,
                                     int limit) {
            if (gate.skip())
                return;
            constexpr int width = Warp ? 32 : 1;
            for (long long row = (blockIdx.x * blockDim.x + threadIdx.x) / width; row < n;
                 row += gridDim.x * blockDim.x / width) {
                const int i = indices ? indices[row] : int(row);
                if (!Warp && rs[i + 1] - rs[i] > limit)
                    continue;
                float4 sum{}, sub{};
                const int first = rs[i], end = be ? be[i] : rs[i + 1];
                int a = offsets ? offsets[i] : 0;
                const int last = offsets ? offsets[i + 1] : 0;
                if (Warp && a == last)
                    sum = warp_product(terms, x, first, end);
                else
                    for (int k = first; k < end; ++k) {
                        auto w = terms[k];
                        const auto v = x[__float_as_int(w.w)];
                        if (a < last && exits[a].ordinal == k - first) {
                            const auto e = exits[a++];
                            add_term(sub, make_float4(e.r, e.g, e.b, 0.f), v);
                            if (e.last) {
                                add_term(sum, scalar_weight(e.scale), sub);
                                sub = float4{};
                            }
                        } else
                            add_term(sum, w, v);
                    }
                if (with_g) {
                    if (Warp)
                        sub = warp_product(terms, x, end, rs[i + 1]);
                    else
                        for (int k = end; k < rs[i + 1]; ++k) {
                            const auto w = terms[k];
                            add_term(sub, w, x[__float_as_int(w.w)]);
                        }
                    add_term(sum, scalar_weight(1.f), sub);
                }
                if (Warp && (threadIdx.x & 31))
                    continue;
                if (rhs)
                    add_term(sum, scalar_weight(1.f), rhs[i]);
                if (d)
                    d[i] = make_float4(sum.x - prev[i].x, sum.y - prev[i].y, sum.z - prev[i].z, 0.f);
                y[i] = sum;
            }
        }

        // The reduced projection starts with the members in ascending fine index
        // order. Ordinary transport adds the identity after the H product.
        __global__ void k_exact_scalar(Gate gate, int n, int rows, const int* rs, const PackedScalar::Term* terms,
                                       const float4* x, float4* y, const int* ms, const int* members) {
            if (gate.skip())
                return;
            for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                float4 sum{};
                if (ms)
                    for (int j = ms[i]; j < ms[i + 1]; ++j)
                        add_term(sum, scalar_weight(1.f), x[members[j]]);
                if (i < rows)
                    for (int k = rs[i]; k < rs[i + 1]; ++k)
                        add_term(sum, scalar_weight(terms[k].w), x[terms[k].col]);
                if (!ms)
                    add_term(sum, scalar_weight(1.f), x[i]);
                y[i] = sum;
            }
        }

        // A parallel positive sum can prove that another iteration is required.
        // Only discard a norm that will never be returned. Recompute close calls,
        // final values and possible overflow in the CPU's exact index order.
        __global__ void k_screen_norm(Gate gate, Acc* a, int n, const float4* y, const float4* prev) {
            if (gate.skip())
                return;
            double d0 = 0, d1 = 0, d2 = 0, t0 = 0, t1 = 0, t2 = 0;
            unsigned int bad = 0;
            for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
                change_of(y[i], prev[i], d0, d1, d2, t0, t1, t2, bad);
            block_acc(a, d0, d1, d2, t0, t1, t2, bad);
        }

        __global__ void k_final_norm(Ctl* ctl, int n, const float4* y, const float4* prev, float stop, int max_rounds) {
            if (ctl->done)
                return;
            __shared__ bool recheck;
            if (threadIdx.x == 0) {
                const Acc a = ctl->acc;
                const double ratio = worst_of(a, 0);
                recheck = ctl->round + 1 >= max_rounds || !(ratio > stop) || needs_ordered_sums(a, n, ratio, stop);
            }
            __syncthreads();
            if (recheck)
                ordered_sums(ctl->acc, n, y, prev);
        }

        // Both compressed decisions use response::relative, first on (P D u, x), then
        // on (F (u + H u) + b, u) only when a fine certificate is due.
        template <bool Certificate>
        __global__ void k_judge_compressed(Ctl* c, int n, const float4* next, const float4* prev, float stop,
                                           int max_rounds, bool verbose, bool exact) {
            if (c->done || (Certificate && !c->cert)) {
                return;
            }
            __shared__ Acc a;
            __shared__ bool ordered;
            double parallel = 0.0;
            if (threadIdx.x == 0) {
                a = take(c);
                ordered = false;
                // A finite double sum above FLT_MAX can still round to FLT_MAX in CPU order.
                // Reject nonfinite terms and sums now. Check float range after the recheck.
                for (int q = 0; q < 6; ++q) {
                    if (!isfinite(a.s[q])) {
                        ++a.nonfinite;
                    }
                }
                if (!a.nonfinite) {
                    parallel = worst_of(a, 1);
                    ordered = (exact && (Certificate || verbose || parallel <= stop || c->round + 1 >= max_rounds)) ||
                              needs_ordered_sums(a, n, parallel, stop);
                }
            }
            __syncthreads();
            if (ordered) {
                ordered_sums(a, n, next, prev);
                __syncthreads();
            }
            if (threadIdx.x != 0) {
                return;
            }
            ++c->applications;
            if (Certificate) {
                ++c->certificates;
                c->cert = 0;
            } else {
                ++c->round;
            }
            if (!sums_ok(a)) {
                c->status = 2;
                c->failed_round = c->round;
                c->done = 1;
                return;
            }
            double value = parallel;
            if (ordered) {
                ++c->ordered_rechecks;
                float worst = 0.f;
                for (int ch = 0; ch < 3; ++ch) {
                    const float d = static_cast<float>(a.s[ch]), t = static_cast<float>(a.s[3 + ch]);
                    worst = fmaxf(worst, t > 0.f ? __fdiv_rn(d, t) : float(d != 0.f));
                }
                value = worst;
            }
            if (verbose) {
                printf("GPU_STOP round=%d kind=%s fp64=%.12g ordered=%d value=%.12g stop=%.12g\n", c->round,
                       Certificate ? "residual" : "delta", parallel, int(ordered), value, double(stop));
            }
            if (!Certificate) {
                c->cert = (value > stop && c->round < max_rounds) ? 0 : 1;
                return;
            }
            c->last_change = value;
            if (value <= stop) {
                c->done = 1;
                return;
            }
            if (c->round >= max_rounds) {
                c->status = 1;
                c->done = 1;
            }
        }

        double ms_since(std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }

        int vec_blocks(long long n) {
            return n <= 0 ? 0 : static_cast<int>(std::min<long long>((n + THREADS - 1) / THREADS, 4096));
        }

    }  // namespace

    namespace {
        // Group rows without touching CUDA, so this can run during the copies.
        struct HostBins {
            int seg_len;
            std::vector<int> sr, mr, segr, segb, lr, ls{0};

            HostBins(const std::vector<int>& rs, int short_max, int segment, bool exact = false)
                : seg_len(std::max(segment, 32)) {
                const int n = static_cast<int>(rs.size()) - 1;
                // Longest first within the warp lists: rows are taken in order of the lists.
                for (int i = 0; i < n; ++i) {
                    const int len = rs[i + 1] - rs[i];
                    if (exact) {
                        // One warp per whole long row. No segments or partial sums.
                        if (len > seg_len)
                            lr.push_back(i);
                    } else if (len <= short_max) {
                        sr.push_back(i);
                    } else if (len <= seg_len) {
                        mr.push_back(i);
                    } else {
                        lr.push_back(i);
                        // The increment past a partial final segment need not fit in int32.
                        for (std::int64_t b = rs[i]; b < rs[i + 1]; b += seg_len) {
                            segr.push_back(i);
                            segb.push_back(static_cast<int>(b));
                        }
                        ls.push_back(static_cast<int>(segr.size()));
                    }
                }
                std::stable_sort(mr.begin(), mr.end(),
                                 [&](int a, int b) { return rs[a + 1] - rs[a] > rs[b + 1] - rs[b]; });
            }
        };

        std::future<HostBins> make_bins(const std::vector<int>& rs, bool exact) {
            const auto n = rs.size() - 1;
            std::future<HostBins> bins;
            if (env_int("BOLT_GPU_BINS", 1)) {
                const int short_max = env_int("BOLT_GPU_SHORT", 12),
                          segment = env_int("BOLT_GPU_SEG", exact ? 64 : 1024);
                const auto policy = n > 65536 ? std::launch::async | std::launch::deferred : std::launch::deferred;
                bins = std::async(policy,
                                  [&rs, short_max, segment, exact] { return HostBins(rs, short_max, segment, exact); });
            }
            return bins;
        }

        // Device scatter is a permutation only. Preserve the column bits, even
        // for columns that would encode a subnormal or a NaN as a float.
        __global__ void place_blocks(const IndexedTerm* src, int count, float4* out) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
                const auto v = src[i];
                out[v.dest] = make_float4(v.r, v.g, v.b, __int_as_float(v.col));
            }
        }

        // One warp per intersected G row. A chunk may begin or end inside a
        // row. Only its own subrange goes into the suffix after the B terms.
        __global__ void place_relation(const float* rgb, const int* cols, int base, int end, int first, int last,
                                       const int* starts, const int* be, float4* out) {
            const int lane = threadIdx.x % 32;
            for (unsigned r = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32; r < static_cast<unsigned>(last);
                 r += blockDim.x * gridDim.x / 32) {
                const int row = starts[r];
                const int begin = max(base, row);
                const int stop = min(end, starts[r + 1]);
                const int offset = be[r] + (begin - row);
                for (int j = lane; j < stop - begin; j += 32) {
                    const int q = (begin - base) + j;
                    out[offset + j] = make_float4(rgb[3 * q], rgb[3 * q + 1], rgb[3 * q + 2], __int_as_float(cols[q]));
                }
            }
        }

        // The row bins of one matrix on the device (see BinView).
        struct Bins {
            bool on = false;
            int n_short = 0, n_mid = 0, n_seg = 0, n_long = 0, seg_len = 1024;
            Buf<int> short_rows, mid_rows, seg_row, seg_beg, long_rows, long_seg;
            Buf<float4> partial;
            Buf<int> device_counts;
            void put(const HostBins& b) {
                seg_len = b.seg_len;
                n_short = static_cast<int>(b.sr.size());
                n_mid = static_cast<int>(b.mr.size());
                n_seg = static_cast<int>(b.segr.size());
                n_long = static_cast<int>(b.lr.size());
                short_rows.put(b.sr);
                mid_rows.put(b.mr);
                seg_row.put(b.segr);
                seg_beg.put(b.segb);
                long_rows.put(b.lr);
                long_seg.put(b.ls);
                partial.reset(b.segr.size());
                on = true;
            }
            void build(const std::vector<int>& rs, int short_max, int segment) {
                put(HostBins(rs, short_max, segment));
            }
            void clear() {
                on = false;
                for (Buf<int>* b : {&short_rows, &mid_rows, &seg_row, &seg_beg, &long_rows, &long_seg})
                    b->release();
                partial.release();
                device_counts.release();
            }
            void reserve_device(int n, long long nnz) {
                seg_len = std::max(32, env_int("BOLT_GPU_SEG", 1024));
                // A long row uses fewer than 2 * nnz / seg_len segments in aggregate.
                const int segments = static_cast<int>(2 * nnz / seg_len);
                n_long = std::min<long long>(n, nnz / seg_len);
                n_short = n;
                device_counts.reset(4);
                short_rows.reset(n);
                mid_rows.reset(n);
                long_rows.reset(n_long);
                long_seg.reset(2 * n_long);
                seg_row.reset(segments);
                seg_beg.reset(segments);
                partial.reset(segments);
                on = true;
            }
            void classify_device(int n, const int* starts, cudaStream_t stream);
            BinView view(const int* rs) const {
                return BinView{rs,         n_short,   n_mid,     n_seg,       n_long,     seg_len,   short_rows.p,
                               mid_rows.p, seg_row.p, seg_beg.p, long_rows.p, long_seg.p, partial.p, device_counts.p};
            }
        };
    }  // namespace

    struct Solver::Impl {
        compact::Plan packed;
        cudaStream_t st = nullptr;
        // The stream and its kernel occupancy belong to this solver's device.
        int sms = 0;
        std::map<const void*, int> occupancy;
        int n = 0;
        // F = B + G merged (see the top); fine_w lanes a row.
        int fine_w = 32, h_w = 8, rt_w = 32, ph_w = 8;
        long long f_nnz = 0, b_nnz = 0;
        int f_max_row = 0;
        colour::Work coloured;
        Buf<int> f_start, b_end;
        Buf<float4> f_terms;
        Bins f_bins, fr_bins, rt_bins;
        // BOLT_GPU_HALF: columns and fp16 weights (times 2^half_shift) instead of f_terms.
        const bool exact = solve_fast("BOLT_GPU_SOLVE_EXACT");
        Buf<int> offsets;
        Buf<ExitTerm> exits;
        std::vector<float> factors[3];
        std::vector<int> permutation[3];
        bool half = false;
        float half_inv_scale = 1.f;
        Buf<int> f_cols;
        Buf<unsigned short> f_half;
        DevScalar H;
        Buf<int> exit_start, inc_start;
        Buf<float4> exit_terms, inc_terms, flight_next, flight_delta;
        Buf<char> flight_in, field_sides;
        Buf<MomentPlan::Element> elements;
        Buf<MomentPlan::Fit> fit;
        Buf<MomentPlan::Term> moments;
        Buf<MomentPlan::Response> responses;
        Buf<int> moment_start, response_start;
        Buf<float> moment_scale;
        Buf<Gradient> gradients;
        Buf<float4> products, corrected, trial_raw, trial_laid;
        bool field_trial = false, rejected = false;
        Buf<float4> initial_frontier, initial_send, initial_emit;
        Buf<float4> source, laid, previous, reference, base_rhs, accepted_laid;
        float plain_stop = 0.f;
        int plain_max = 0, plain_order = 1;
        Buf<float4> rhs_partial;
        Buf<int> early_rows, early_starts;
        Buf<float4> early_terms;
        struct MixedStorage {
            Buf<int> mixed_row_ids, mixed_col_ids, mixed_row_start;
            Buf<MixedRowRef> mixed_refs;
            Buf<DenseGroupDesc> mixed_dense;
            Buf<LowRankGroupDesc> mixed_factors;
            Buf<float3> mixed_dense_rgb, mixed_left, mixed_right, mixed_partial;
            Buf<float> mixed_exit_scale;
            int private_dense = 0, private_factors = 0;

            MixedRows mixed_rows() const {
                return {mixed_row_start.p, mixed_refs.p, mixed_exit_scale.p, mixed_partial.p};
            }

            MixedGroupView mixed_groups(int phase) const {
                const int dense_first = phase == 2 ? private_dense : 0;
                const int factor_first = phase == 2 ? private_factors : 0;
                const int dense_end = phase == 1 ? private_dense : int(mixed_dense.n);
                const int factor_end = phase == 1 ? private_factors : int(mixed_factors.n);
                return {mixed_row_ids.p,
                        mixed_col_ids.p,
                        dense_first ? mixed_dense.p + dense_first : mixed_dense.p,
                        factor_first ? mixed_factors.p + factor_first : mixed_factors.p,
                        mixed_dense_rgb.p,
                        mixed_left.p,
                        mixed_right.p,
                        dense_end - dense_first,
                        factor_end - factor_first};
            }
        };
        std::unique_ptr<MixedStorage> mixed_b;
        float* lamp_pin = nullptr;
        Buf<float> lamp_io;
        const float *pending_source = nullptr, *pending_laid = nullptr;
        cudaStream_t lamp_stream = nullptr;
        cudaEvent_t lamp_ready = nullptr;
        float4* warm_iterate = nullptr;
        bool has_previous = false;
        float4* field_result = nullptr;
        cudaEvent_t split = nullptr, finish = nullptr;
        cudaEvent_t target_last_read = nullptr;
        cudaStream_t correction_stream = nullptr;
        Buf<float4> alternate;
        Buf<unsigned> round_votes;
        // Coarse level.
        int nc = 0;
        long long rt_nnz = 0;
        Buf<int> rt_start;
        Buf<float4> rt_terms;
        Buf<int> group_start, group_members;
        Buf<float> share;
        Buf<float> cinv;  // 3 nc x nc: A_c^-1 P a channel, row-major
        Buf<float> lu[3];
        Buf<int> perm[3];
        bool coarse_on_device = false, use_trsv = false;
        cublasHandle_t blas = nullptr;
        // Basis.
        int m = 0;
        Buf<int> rep, member_start, members;
        bool fr_on = false;
        int fr_w = 32;
        long long fr_nnz = 0;
        Buf<int> fr_start;
        Buf<float4> fr_terms;
        DevScalar PH;
        // Vectors (float4 a colour): standard u0/u1 ping-pong, d; compressed u = u0, lift = u1.
        Buf<float4> b, u0, u1, x, d, xr0, xr1, r;
        Buf<float> e, io;
        std::vector<float> r_host, e_host;
        Ctl* ctl = nullptr;        // device
        Ctl* ctl_host = nullptr;   // pinned
        int* flag_host = nullptr;  // pinned, 2
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool verbose = false;

        int device = 0;
        Term3* reserve = nullptr;
        static constexpr std::size_t reserve_terms = std::size_t{2} << 20;
        Term3* take_slots(int& slots, std::size_t& cap, std::size_t min_cap) {
            if (reserve && slots * cap <= reserve_terms) {
                auto* ptr = reserve;
                reserve = nullptr;
                return ptr;
            }
            if (reserve) {
                check(cudaFreeHost(reserve), "free small staging");
                reserve = nullptr;
            }
            return pin_slots(slots, cap, min_cap);
        }

        Impl() {
            check(cudaGetDevice(&device), "device");
            check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "sm count");
            check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
            try {
                check_allocation(cudaMalloc(&ctl, sizeof(Ctl)), "loop state", sizeof(Ctl));
                check_allocation(cudaMallocHost(&ctl_host, sizeof(Ctl)), "loop state", sizeof(Ctl), true);
                check_allocation(cudaMallocHost(&flag_host, 2 * sizeof(int)), "loop flags", 2 * sizeof(int), true);
                for (auto& v : ev)
                    check(cudaEventCreateWithFlags(&v, cudaEventDisableTiming), "event");
            } catch (...) {
                cleanup();
                throw;
            }
            verbose = env_on("BOLT_GPU_VERBOSE");
        }
        ~Impl() { cleanup(); }
        void cleanup() {
            if (correction_stream)
                cudaStreamDestroy(correction_stream);
            if (split)
                cudaEventDestroy(split);
            if (finish)
                cudaEventDestroy(finish);
            if (target_last_read)
                cudaEventDestroy(target_last_read);
            if (reserve)
                cudaFreeHost(reserve);
            if (blas)
                cublasDestroy(blas);
            for (auto& v : ev)
                if (v)
                    cudaEventDestroy(v);
            if (ctl)
                cudaFree(ctl);
            if (ctl_host)
                cudaFreeHost(ctl_host);
            if (flag_host)
                cudaFreeHost(flag_host);
            cudaStreamDestroy(st);
        }

        void set_widths() {
            fine_w = env_int("BOLT_GPU_FBW", lanes_for(f_nnz, n));
            const double hm = H.rows > 0 ? static_cast<double>(H.nnz) / H.rows : 0.0;
            h_w = env_int("BOLT_GPU_HW", hm >= 48 ? 32 : hm >= 24 ? 16 : hm >= 6 ? 8 : 4);
        }

        void allocate_vectors() {
            const std::size_t vn = static_cast<std::size_t>(n);
            b.reset(vn);
            u0.reset(vn);
            u1.reset(vn);
            x.reset(vn);
            d.reset(vn);
            io.reset(3 * vn);
        }

        // Blocks for rows of w lanes, at most what is resident at once (grid-stride beyond).
        int grid_for(const void* kernel, long long rows, int w) {
            if (rows <= 0)
                return 0;
            auto it = occupancy.find(kernel);
            if (it == occupancy.end()) {
                int nb = 0;
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, THREADS, 0), "occupancy");
                it = occupancy.emplace(kernel, std::max(nb, 1)).first;
            }
            const long long rows_per_block = THREADS / w;
            const long long need = (rows + rows_per_block - 1) / rows_per_block;
            return static_cast<int>(std::min<long long>(need, static_cast<long long>(it->second) * sms));
        }

        void memory_note(const char* what) const {
            if (!verbose)
                return;
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "GPU_MEM %s held_MB=%.1f peak_held_MB=%.1f device_used_MB=%.1f\n", what,
                         g_live_bytes.load() / 1e6, g_peak_bytes.load() / 1e6, (total_b - free_b) / 1e6);
        }

        // --- launches (all on st; a zero-row launch is skipped) ---
        template <int W, class L>
        void fb_w(Gate g, int rows, const int* rs, const int* be, L t, const float4* xin, const float4* rhs,
                  float4* out, const float4* prev, float4* dd, Acc* a) {
            const int blocks = grid_for(reinterpret_cast<const void*>(&k_fb<W, L>), rows, W);
            if (!blocks)
                return;
            k_fb<W, L><<<blocks, THREADS, 0, st>>>(g, rows, rs, be, t, xin, rhs, out, prev, dd, a);
        }
        template <class L>
        void fb_any(int w, Gate g, int rows, const int* rs, const int* be, L t, const float4* xin, const float4* rhs,
                    float4* out, const float4* prev, float4* dd, Acc* a) {
            switch (w) {
                case 4:
                    fb_w<4>(g, rows, rs, be, t, xin, rhs, out, prev, dd, a);
                    break;
                case 8:
                    fb_w<8>(g, rows, rs, be, t, xin, rhs, out, prev, dd, a);
                    break;
                case 16:
                    fb_w<16>(g, rows, rs, be, t, xin, rhs, out, prev, dd, a);
                    break;
                default:
                    fb_w<32>(g, rows, rs, be, t, xin, rhs, out, prev, dd, a);
                    break;
            }
            check_launch("fb");
        }
        template <class L>
        void fb_bins(const Bins& bn, Gate g, const int* rs, L t, const float4* xin, const float4* rhs, float4* out,
                     const float4* prev, float4* dd, Acc* a) {
            const BinView v = bn.view(rs);
            const Epi e{rhs, out, prev, dd};
            const long long units = static_cast<long long>(v.n_seg) + v.n_mid + (v.n_short + 7) / 8;
            const int blocks = grid_for(reinterpret_cast<const void*>(&k_fb_bins<L>), units, 32);
            if (blocks)
                k_fb_bins<L><<<blocks, THREADS, 0, st>>>(g, v, t, xin, e, a);
            check_launch("fb bins");
            const int lb = grid_for(reinterpret_cast<const void*>(&k_fb_long), v.n_long, 32);
            if (lb)
                k_fb_long<<<lb, THREADS, 0, st>>>(g, v, t.scale_host(), e, a);
            check_launch("fb long");
        }
        // y = F x + b (B only without with_g); prev/d/acc as k_fb.
        template <class Terms>
        void fb_mixed(Gate g, const int* end, Terms terms, const float4* xin, const float4* rhs, float4* out,
                      const float4* prev, float4* dd, Acc* acc, MixedRows rows) {
            k_fb_mixed<Terms><<<vec_blocks(32LL * n), THREADS, 0, st>>>(g, n, f_start.p, end, terms, xin, rhs, out,
                                                                        prev, dd, acc, rows);
        }

        void fb(Gate g, const float4* xin, const float4* rhs, float4* out, const float4* prev, float4* dd,
                bool with_acc, bool with_g = true) {
            if (exact) {
                if (!n)
                    return;
                const int longs = f_bins.on && with_g ? f_bins.n_long : 0;
                if (longs) {
                    k_exact_rows<true><<<vec_blocks(32LL * longs), THREADS, 0, st>>>(
                        g, longs, f_start.p, b_end.p, f_terms.p, xin, rhs, out, prev, dd, with_g, offsets.p, exits.p,
                        f_bins.long_rows.p, INT32_MAX);
                    check_launch("exact long rows");
                }
                k_exact_rows<false><<<vec_blocks(n), THREADS, 0, st>>>(g, n, f_start.p, b_end.p, f_terms.p, xin, rhs,
                                                                       out, prev, dd, with_g, offsets.p, exits.p,
                                                                       nullptr, longs ? f_bins.seg_len : INT32_MAX);
                check_launch("exact F");
                if (with_acc)
                    k_screen_norm<<<vec_blocks(n), THREADS, 0, st>>>(g, &ctl->acc, n, out, prev);
                return;
            }
            Acc* a = with_acc ? &ctl->acc : nullptr;
            const int* be = with_g ? nullptr : b_end.p;
            if (mixed_b) {
                const auto rows = mixed_b->mixed_rows();
                launch_group_partials(st, g, mixed_b->mixed_groups(0), xin, rows.partial_rgb);
                if (with_g && (packed.mode & 2))
                    fb_mixed(g, be, compact::Terms{packed.f.p}, xin, rhs, out, prev, dd, a, rows);
                else if (with_g && (packed.mode & 1))
                    fb_mixed(g, be, HalfTerms{packed.cols.p, packed.rgb.p, 1.f}, xin, rhs, out, prev, dd, a, rows);
                else
                    fb_mixed(g, be, FullTerms{f_terms.p}, xin, rhs, out, prev, dd, a, rows);
                check_launch("mixed F");
                return;
            }
            if (with_g && f_bins.on) {
                if (packed.mode & 2) {
                    fb_bins(f_bins, g, f_start.p, compact::Terms{packed.f.p}, xin, rhs, out, prev, dd, a);
                } else if (packed.mode & 1) {
                    fb_bins(f_bins, g, f_start.p, HalfTerms{packed.cols.p, packed.rgb.p, 1.f}, xin, rhs, out, prev, dd,
                            a);
                } else if (half) {
                    fb_bins(f_bins, g, f_start.p, HalfTerms{f_cols.p, f_half.p, half_inv_scale}, xin, rhs, out, prev,
                            dd, a);
                } else {
                    fb_bins(f_bins, g, f_start.p, FullTerms{f_terms.p}, xin, rhs, out, prev, dd, a);
                }
            } else if (half) {
                fb_any(fine_w, g, n, f_start.p, be, HalfTerms{f_cols.p, f_half.p, half_inv_scale}, xin, rhs, out, prev,
                       dd, a);
            } else {
                fb_any(fine_w, g, n, f_start.p, be, FullTerms{f_terms.p}, xin, rhs, out, prev, dd, a);
            }
        }
        template <int W, class T> void xu_terms(Gate g, const float4* in, float4* out, const T* terms) {
            const int blocks = grid_for(reinterpret_cast<const void*>(&k_xu<W, T>), n, W);
            if (blocks)
                k_xu<W, T><<<blocks, THREADS, 0, st>>>(g, n, H.rows, H.start.p, terms, in, out);
        }
        template <int W> void xu_w(Gate g, const float4* in, float4* out) {
            if (packed.mode & 4)
                xu_terms<W>(g, in, out, packed.h.p);
            else
                xu_terms<W>(g, in, out, reinterpret_cast<const float2*>(H.terms.p));
        }
        void xu(Gate g, const float4* in, float4* out) {
            if (packed.mode & 8) {
                int blocks = grid_for(reinterpret_cast<const void*>(&compact::k_xu_bucket), n, 1);
                compact::k_xu_bucket<<<blocks, THREADS, 0, st>>>(g, n, H.rows, H.start.p, packed.h.p, packed.order.p,
                                                                 packed.ends.p, in, out);
                check_launch("bucketed H");
                return;
            }
            if (exact) {
                if (n)
                    k_exact_scalar<<<vec_blocks(n), THREADS, 0, st>>>(g, n, H.rows, H.start.p, H.terms.p, in, out,
                                                                      nullptr, nullptr);
                check_launch("exact H");
                return;
            }
            switch (h_w) {
                case 4:
                    xu_w<4>(g, in, out);
                    break;
                case 8:
                    xu_w<8>(g, in, out);
                    break;
                case 16:
                    xu_w<16>(g, in, out);
                    break;
                default:
                    xu_w<32>(g, in, out);
                    break;
            }
            check_launch("xu");
        }
        template <int W> void project_w(Gate g, const float4* in, float4* out, const float4* prev) {
            const int blocks = grid_for(reinterpret_cast<const void*>(&k_project<W>), m, W);
            if (!blocks)
                return;
            k_project<W><<<blocks, THREADS, 0, st>>>(g, m, member_start.p, members.p, PH.start.p,
                                                     reinterpret_cast<const float2*>(PH.terms.p), in, out, prev,
                                                     prev ? &ctl->acc : nullptr);
        }
        void project(Gate g, const float4* in, float4* out, const float4* prev) {
            if (exact) {
                if (m)
                    k_exact_scalar<<<vec_blocks(m), THREADS, 0, st>>>(g, m, m, PH.start.p, PH.terms.p, in, out,
                                                                      member_start.p, members.p);
                check_launch("exact PH");
                if (m && prev)
                    k_screen_norm<<<vec_blocks(m), THREADS, 0, st>>>(g, &ctl->acc, m, out, prev);
                return;
            }
            switch (ph_w) {
                case 4:
                    project_w<4>(g, in, out, prev);
                    break;
                case 8:
                    project_w<8>(g, in, out, prev);
                    break;
                case 16:
                    project_w<16>(g, in, out, prev);
                    break;
                default:
                    project_w<32>(g, in, out, prev);
                    break;
            }
            check_launch("project");
        }
        // The coarse correction of u (after the judge: gated by done).
        void correction(Gate g, float4* u) {
            if (rt_bins.on) {
                fb_bins(rt_bins, g, rt_start.p, FullTerms{rt_terms.p}, d.p, nullptr, r.p, nullptr, nullptr, nullptr);
            } else {
                fb_any(rt_w, g, nc, rt_start.p, nullptr, FullTerms{rt_terms.p}, d.p, nullptr, r.p, nullptr, nullptr,
                       nullptr);
            }
            if (use_trsv) {
                k_permute<<<(nc + THREADS - 1) / THREADS, THREADS, 0, st>>>(g, nc, perm[0].p, perm[1].p, perm[2].p, r.p,
                                                                            e.p);
                check_launch("permute");
                for (int ch = 0; ch < 3; ++ch) {
                    float* ech = e.p + static_cast<std::size_t>(ch) * nc;
                    // P A = L U row-major is (L U)^T column-major: L y = P r is the upper triangle
                    // transposed with a unit diagonal, U e = y the lower one transposed.
                    check_blas(cublasStrsv(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_UNIT, nc, lu[ch].p,
                                           nc, ech, 1),
                               "trsv L");
                    check_blas(cublasStrsv(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, nc,
                                           lu[ch].p, nc, ech, 1),
                               "trsv U");
                }
            } else {
                const int warps_per_block = THREADS / 32;
                k_coarse_gemv<<<(3 * nc + warps_per_block - 1) / warps_per_block, THREADS, 0, st>>>(g, nc, cinv.p, r.p,
                                                                                                    e.p);
                check_launch("coarse gemv");
            }
            k_prolong<<<nc, THREADS, 0, st>>>(g, nc, group_start.p, group_members.p, share.p, e.p, u);
            check_launch("prolong");
        }

        Gate gate_done() const { return Gate{&ctl->done, nullptr}; }
        Gate gate_cert() const { return Gate{&ctl->done, &ctl->cert}; }

        void standard_round(float4* uin, float4* uout, float stop, int max_rounds, bool with_coarse) {
            xu(gate_done(), uin, x.p);
            fb(gate_done(), x.p, b.p, uout, uin, with_coarse ? d.p : nullptr, true);
            if (exact)
                k_final_norm<<<1, 96, 0, st>>>(ctl, n, uout, uin, stop, max_rounds);
            k_judge_standard<<<1, 1, 0, st>>>(ctl, stop, max_rounds, with_coarse ? 1 : 0, exact);
            check_launch("judge");
            if (with_coarse)
                correction(gate_done(), uout);
        }
        void compressed_round(const float4* xin, float4* xout, float stop, int max_rounds) {
            float4* u = u0.p;
            float4* lift = u1.p;
            if (fr_on) {
                // u = F R x + b with the representatives' terms only.
                if (fr_bins.on) {
                    fb_bins(fr_bins, gate_done(), fr_start.p, FullTerms{fr_terms.p}, xin, b.p, u, nullptr, nullptr,
                            nullptr);
                } else {
                    fb_any(fr_w, gate_done(), n, fr_start.p, nullptr, FullTerms{fr_terms.p}, xin, b.p, u, nullptr,
                           nullptr, nullptr);
                }
            } else if (m > 0) {
                k_lift<<<vec_blocks(m), THREADS, 0, st>>>(gate_done(), m, rep.p, xin, lift);
                check_launch("lift");
            }
            if (!fr_on)
                fb(gate_done(), lift, b.p, u, nullptr, nullptr, false);  // u = F R x + b
            project(gate_done(), u, xout, xin);                          // next = P D u, relative(next, x)
            k_judge_compressed<false><<<1, 3 * 32, 0, st>>>(ctl, m, xout, xin, stop, max_rounds, verbose, exact);
            check_launch("judge");
            // The certificate: relative(F (u + H u) + b, u) on the fine operator.
            xu(gate_cert(), u, x.p);
            // d is free after the initial projection. Keep the target for an ordered recheck.
            fb(gate_cert(), x.p, b.p, d.p, u, nullptr, true);
            k_judge_compressed<true><<<1, 3 * 32, 0, st>>>(ctl, n, d.p, u, stop, max_rounds, verbose, exact);
            check_launch("judge");
        }

        // Capturing only records work, so the same rounds can still be issued directly.
        // Never retry a graph launch: the stream may already have changed the iterates.
        template <class F> cudaGraphExec_t capture(F& two_rounds) {
            auto fallback = [](cudaError_t status, const char* what) -> cudaGraphExec_t {
                if (status != cudaErrorNotSupported && status != cudaErrorStreamCaptureUnsupported &&
                    status != cudaErrorStreamCaptureInvalidated && status != cudaErrorMemoryAllocation)
                    check(status, what);
                cudaGetLastError();  // The launch checks must not see the handled capture error.
                std::fprintf(stderr, "GPU_GRAPH fallback=direct phase=%s reason=%s\n", what, cudaGetErrorName(status));
                return nullptr;
            };
            cudaGraph_t gr = nullptr;
            const auto begin = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            if (begin != cudaSuccess)
                return fallback(begin, "begin capture");
            try {
                two_rounds();
            } catch (...) {
                const auto end = cudaStreamEndCapture(st, &gr);
                if (gr)
                    cudaGraphDestroy(gr);
                if (end == cudaErrorStreamCaptureInvalidated)
                    return fallback(end, "capture");
                throw;
            }
            const auto end = cudaStreamEndCapture(st, &gr);
            if (end != cudaSuccess) {
                if (gr)
                    cudaGraphDestroy(gr);
                return fallback(end, "end capture");
            }
            cudaGraphExec_t exec = nullptr;
            const auto status = cudaGraphInstantiate(&exec, gr, 0);
            cudaGraphDestroy(gr);
            if (status != cudaSuccess)
                return fallback(status, "graph instantiate");
            return exec;
        }

        // Runs two rounds at a time until ctl->done, reading the flag one launch late.
        template <class F> void run(F&& two_rounds, int max_rounds) {
            cudaGraphExec_t exec = env_on("BOLT_GPU_NOGRAPH") ? nullptr : capture(two_rounds);
            const int launches = max_rounds / 2 + 2;
            try {
                for (int j = 0; j < launches; ++j) {
                    if (exec) {
                        check(cudaGraphLaunch(exec, st), "graph launch");
                    } else {
                        two_rounds();
                    }
                    check(cudaMemcpyAsync(flag_host + (j & 1), &ctl->done, sizeof(int), cudaMemcpyDeviceToHost, st),
                          "read done");
                    check(cudaEventRecord(ev[j & 1], st), "event");
                    if (j > 0) {
                        check(cudaEventSynchronize(ev[(j - 1) & 1]), "wait round");
                        if (flag_host[(j - 1) & 1])
                            break;
                    }
                }
                check(cudaStreamSynchronize(st), "loop");
            } catch (...) {
                if (exec)
                    cudaGraphExecDestroy(exec);
                throw;
            }
            if (exec)
                cudaGraphExecDestroy(exec);
        }

        void put_vector(const float* host, float4* dev) {
            const std::size_t v = 3 * static_cast<std::size_t>(n);
            if (!v)
                return;
            check(cudaMemcpyAsync(io.p, host, v * sizeof(float), cudaMemcpyHostToDevice, st), "vector in");
            k_from3<<<vec_blocks(n), THREADS, 0, st>>>(n, io.p, dev);
            check_launch("from3");
        }
        void get_vector(const float4* dev, float* host) {
            const std::size_t v = 3 * static_cast<std::size_t>(n);
            if (!v)
                return;
            k_to3<<<vec_blocks(n), THREADS, 0, st>>>(n, dev, io.p);
            check_launch("to3");
            check(cudaMemcpyAsync(host, io.p, v * sizeof(float), cudaMemcpyDeviceToHost, st), "vector out");
            check(cudaStreamSynchronize(st), "vector out");
        }
        void begin_loop() { check(cudaMemsetAsync(ctl, 0, sizeof(Ctl), st), "clear ctl"); }
        void end_loop(LoopStats& s) {
            check(cudaMemcpyAsync(ctl_host, ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, st), "read ctl");
            check(cudaStreamSynchronize(st), "read ctl");
            const Ctl& c = *ctl_host;
            s.rounds = c.round;
            s.corrections = c.corrections;
            s.certificates = c.certificates;
            s.applications = c.applications;
            s.last_change = c.last_change;
            s.status = c.status;
            s.failed_round = c.failed_round;
            s.ordered_rechecks = c.ordered_rechecks;
        }
    };

    void reset_for_solve_repeat() {
        // The solver owns occupancy, SM count, control buffers and events.
        // Pinned staging and its retry capacity live only inside the upload.
        // The process-wide counters cover Buf allocations. Never mask a leak.
        if (g_live_bytes.load() != 0) {
            throw std::logic_error("cuda solve: cannot reset with live solve buffers");
        }
        // No CUDA work on a CPU fallback. Keep context creation inside the next
        // Solver constructor, where it normally overlaps B and H preparation.
        const auto peak = g_peak_bytes.load();
        if (peak != 0) {
            check(cudaDeviceReset(), "reset between solve samples");
            g_peak_bytes.store(0);
            std::printf("SOLVE_REPEAT_RESET gpu_peak_bytes=%zu\n", peak);
        }
    }

    Solver::Solver() : impl_(new Impl) {
    }
    void Solver::preallocate_staging() {
        if (impl_->reserve)
            return;
        const auto status = cudaMallocHost(&impl_->reserve, Impl::reserve_terms * sizeof(Term3));
        if (status == cudaErrorMemoryAllocation) {
            // The real upload retries with its actual row lengths and smaller slots.
            impl_->reserve = nullptr;
            const auto last = cudaGetLastError();
            if (last != cudaErrorMemoryAllocation)
                check(last, "reserve staging");
        } else {
            check(status, "reserve staging");
        }
    }
    bool Solver::current_device() const {
        int device;
        check(cudaGetDevice(&device), "warm device");
        return device == impl_->device;
    }
    Solver::~Solver() {
        delete impl_;
    }
    int Solver::unknowns() const {
        return impl_->n;
    }

    namespace {
        // Match -ffp-contract=off and each CPU row's original accumulation order.
        // The loop kernels use warp reductions and FMA and cannot serve this purpose.
        __global__ void ordered_rows(int n, int entries, const int* h, const PackedScalar::Term* ht, const int* start,
                                     const int* end_b, const float4* terms, const float4* x, float4* y, bool transport,
                                     bool private_g) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                float4 sum = make_float4(0, 0, 0, 0);
                if (transport && i < entries) {
                    for (int k = h[i]; k < h[i + 1]; ++k) {
                        const auto t = ht[k];
                        const auto v = x[t.col];
                        sum.x = __fadd_rn(sum.x, __fmul_rn(t.w, v.x));
                        sum.y = __fadd_rn(sum.y, __fmul_rn(t.w, v.y));
                        sum.z = __fadd_rn(sum.z, __fmul_rn(t.w, v.z));
                    }
                } else if (!transport && private_g == (i >= entries)) {
                    const int first = private_g ? end_b[i] : start[i];
                    const int last = private_g ? start[i + 1] : end_b[i];
                    for (int k = first; k < last; ++k) {
                        const auto t = terms[k];
                        const auto v = x[__float_as_int(t.w)];
                        sum.x = __fadd_rn(sum.x, __fmul_rn(t.x, v.x));
                        sum.y = __fadd_rn(sum.y, __fmul_rn(t.y, v.y));
                        sum.z = __fadd_rn(sum.z, __fmul_rn(t.z, v.z));
                    }
                }
                y[i] = sum;
            }
        }
    }  // namespace

    namespace {
        __global__ void landing_input(int n, const float4* u, const float4* xu, float4* out) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const auto a = u[i], b = xu[i];
                out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, 0);
            }
        }

        // A few private receivers have very long rows. Issue loads in batches
        // without changing the order of the dependent, separately rounded adds.
        __global__ void landing_rows(int n, int entries, const int* start, const int* end_b, const float4* terms,
                                     const float4* x, float4* out) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                float4 sum = make_float4(0, 0, 0, 0);
                if (i >= entries) {
                    const int last = start[i + 1];
                    int k = end_b[i];
                    for (; k <= last - 8; k += 8) {
                        float4 t[8], v[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            t[j] = terms[k + j];
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            v[j] = x[__float_as_int(t[j].w)];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sum.x = __fadd_rn(sum.x, __fmul_rn(t[j].x, v[j].x));
                            sum.y = __fadd_rn(sum.y, __fmul_rn(t[j].y, v[j].y));
                            sum.z = __fadd_rn(sum.z, __fmul_rn(t[j].z, v[j].z));
                        }
                    }
                    for (; k < last; ++k) {
                        const auto t = terms[k];
                        const auto v = x[__float_as_int(t.w)];
                        sum.x = __fadd_rn(sum.x, __fmul_rn(t.x, v.x));
                        sum.y = __fadd_rn(sum.y, __fmul_rn(t.y, v.y));
                        sum.z = __fadd_rn(sum.z, __fmul_rn(t.z, v.z));
                    }
                }
                out[i] = sum;
            }
        }
    }  // namespace

    void Solver::begin_landing() {
        Impl& s = *impl_;
        if (!s.n)
            return;
        landing_input<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.x.p, s.u1.p, s.d.p);
        check_launch("private G input");
        landing_rows<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.f_start.p, s.b_end.p, s.f_terms.p, s.d.p,
                                                            s.u0.p);
        check_launch("private G product");
    }

    void Solver::read_landing(float* y) {
        impl_->get_vector(impl_->u0.p, y);
    }

    void Solver::ordered(const float* x, float* y, bool transport, bool private_g) {
        Impl& s = *impl_;
        if (!s.n)
            return;
        s.put_vector(x, s.x.p);
        ordered_rows<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.H.start.p, s.H.terms.p, s.f_start.p,
                                                            s.b_end.p, s.f_terms.p, s.x.p, s.u1.p, transport,
                                                            private_g);
        check_launch("ordered product");
        s.get_vector(s.u1.p, y);
    }

    namespace {
        // Input is the frame's RelationValue array. Stable grouping preserves
        // each destination's original order, including repeated source columns.
        struct Line {
            int in, out;
            float r, g, b;
        };
        static_assert(sizeof(Line) == 20);
        __global__ void line_keys(int count, const Line* lines, int* key, int* id, int* lengths) {
            for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
                key[k] = lines[k].out;
                id[k] = k;
                atomicAdd(lengths + lines[k].out, 1);
            }
        }
        __global__ void pack_lines(int count, const Line* lines, const int* id, float4* terms) {
            for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
                const auto t = lines[id[k]];
                terms[k] = make_float4(t.r, t.g, t.b, __int_as_float(t.in));
            }
        }

        void group_lines(int n, const void* host, std::size_t count, Buf<int>& start, Buf<float4>& terms,
                         cudaStream_t st) {
            if (count > INT32_MAX)
                throw std::length_error("cuda solve: too many straight terms");
            start.reset(std::size_t(n) + 1);
            terms.reset(count);
            if (!count) {
                check(cudaMemsetAsync(start.p, 0, start.n * sizeof(int), st), "empty straight rows");
                return;
            }
            const int m = static_cast<int>(count);
            Buf<Line> lines;
            Buf<int> key, sorted, id, order, lengths;
            lines.reset(count);
            key.reset(count);
            sorted.reset(count);
            id.reset(count);
            order.reset(count);
            lengths.reset(start.n);
            check(cudaMemcpyAsync(lines.p, host, count * sizeof(Line), cudaMemcpyHostToDevice, st), "straight lines");
            check(cudaMemsetAsync(lengths.p, 0, start.n * sizeof(int), st), "straight counts");
            line_keys<<<vec_blocks(m), THREADS, 0, st>>>(m, lines.p, key.p, id.p, lengths.p);
            check_launch("straight keys");
            std::size_t scan = 0, sort = 0;
            check(cub::DeviceScan::ExclusiveSum(nullptr, scan, lengths.p, start.p, n + 1, st), "straight scan size");
            check(cub::DeviceRadixSort::SortPairs(nullptr, sort, key.p, sorted.p, id.p, order.p, m, 0, 32, st),
                  "straight sort size");
            Buf<unsigned char> work;
            work.reset(std::max(scan, sort));
            check(cub::DeviceScan::ExclusiveSum(work.p, scan, lengths.p, start.p, n + 1, st), "straight scan");
            check(cub::DeviceRadixSort::SortPairs(work.p, sort, key.p, sorted.p, id.p, order.p, m, 0, 32, st),
                  "straight sort");
            pack_lines<<<vec_blocks(m), THREADS, 0, st>>>(m, lines.p, order.p, terms.p);
            check_launch("pack straight lines");
            check(cudaStreamSynchronize(st), "straight upload");
        }

        __device__ float4 add_rgb(float4 a, float4 b) {
            return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), 0);
        }

        __global__ void start_flight(int n, int entries, const char* in, bool boundary, const float4* seed,
                                     const float4* send, const float4* emit, const float4* out_delta, float4* frontier,
                                     float4* outgoing, float4* input, float4* flight, float4* exits) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                const auto zero = make_float4(0, 0, 0, 0);
                frontier[i] = seed[i];
                outgoing[i] = out_delta && i < entries && !in[i] ? add_rgb(send[i], out_delta[i]) : send[i];
                input[i] = emit[i];
                flight[i] = boundary && in[i] ? seed[i] : zero;
                exits[i] = zero;
            }
        }

        // For exits, straight rows add onto the block result after lamp and
        // delta. For incident light the source is flight on IN and emission
        // elsewhere (relation_input only ever changes on IN).
        __global__ void straight_rows(int n, int entries, const char* in, const int* start, const float4* terms,
                                      const float4* frontier, const float4* relation_input, float4* y, float4* exits) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                float4 sum = exits ? y[i] : make_float4(0, 0, 0, 0);
                for (int k = start[i]; k < start[i + 1]; ++k) {
                    const auto t = terms[k];
                    const int j = __float_as_int(t.w);
                    const auto v = relation_input && !in[j] ? relation_input[j] : frontier[j];
                    sum.x = __fadd_rn(sum.x, __fmul_rn(t.x, v.x));
                    sum.y = __fadd_rn(sum.y, __fmul_rn(t.y, v.y));
                    sum.z = __fadd_rn(sum.z, __fmul_rn(t.z, v.z));
                }
                y[i] = sum;
                if (exits && i < entries && !in[i])
                    exits[i] = add_rgb(exits[i], sum);
            }
        }

        struct FlightRows {
            int n, entries, limit;
            const char* in;
            const int *bs, *be, *es, *hs;
            const float4 *b, *e;
            const PackedScalar::Term* h;
            const float4* delta;
            float4 *frontier, *send, *input, *flight, *exits;
            Ctl* ctl;
        };

        __device__ float4 flight_sum(float4 sum, const float4* terms, int begin, int end, const float4* x) {
            for (int k = begin; k < end; ++k) {
                const auto t = terms[k];
                const auto v = x[__float_as_int(t.w)];
                sum.x = fmaf(t.x, v.x, sum.x);
                sum.y = fmaf(t.y, v.y, sum.y);
                sum.z = fmaf(t.z, v.z, sum.z);
            }
            return sum;
        }

        // Only OUT rows emit and only IN rows accept transport. A grid
        // barrier protects each handoff, including the convergence decision.
        __global__ void k_flight_chain(FlightRows v) {
            auto grid = cooperative_groups::this_grid();
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int stride = gridDim.x * blockDim.x;
            const auto zero = make_float4(0, 0, 0, 0);
            for (int it = 0; it < v.limit; ++it) {
                if (!tid)
                    v.ctl->done = 0;
                for (int i = tid; i < v.entries; i += stride) {
                    if (v.in[i])
                        continue;
                    float4 sum = flight_sum(zero, v.b, v.bs[i], v.be[i], v.frontier);
                    if (!it)
                        sum = add_rgb(sum, v.send[i]);
                    sum = flight_sum(sum, v.e, v.es[i], v.es[i + 1], v.frontier);
                    v.send[i] = sum;
                    v.exits[i] = add_rgb(v.exits[i], sum);
                }
                grid.sync();
                bool active = false;
                for (int i = tid; i < v.n; i += stride) {
                    float4 next = zero;
                    if (v.in[i]) {
                        for (int k = v.hs[i]; k < v.hs[i + 1]; ++k) {
                            const auto term = v.h[k];
                            const auto x = v.send[term.col];
                            next.x = fmaf(term.w, x.x, next.x);
                            next.y = fmaf(term.w, x.y, next.y);
                            next.z = fmaf(term.w, x.z, next.z);
                        }
                        v.input[i] = add_rgb(v.input[i], next);
                        if (!it && v.delta)
                            next = add_rgb(next, v.delta[i]);
                        v.flight[i] = add_rgb(v.flight[i], next);
                        active |= next.x != 0 || next.y != 0 || next.z != 0;
                    }
                    v.frontier[i] = next;
                }
                if (active)
                    atomicExch(&v.ctl->done, 1);
                grid.sync();
                const bool more = v.ctl->done;
                grid.sync();
                if (!more) {
                    if (!tid)
                        v.ctl->round = it + 1;
                    return;
                }
            }
            if (!tid)
                v.ctl->round = 0;
        }

        __global__ void flight_step(int n, const char* in, const float4* next, const float4* delta, float4* frontier,
                                    float4* flight, float4* input, int* active) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                auto a = make_float4(0, 0, 0, 0);
                if (in[i]) {
                    a = next[i];
                    input[i] = add_rgb(input[i], a);
                    if (delta)
                        a = add_rgb(a, delta[i]);
                    flight[i] = add_rgb(flight[i], a);
                }
                frontier[i] = a;
                if (a.x != 0 || a.y != 0 || a.z != 0)
                    atomicExch(active, 1);
            }
        }
    }  // namespace

    void Solver::prepare_flight(const std::vector<char>& in, const void* exits, std::size_t ne, const void* incidents,
                                std::size_t ni) {
        Impl& s = *impl_;
        if (in.size() != static_cast<std::size_t>(s.n))
            throw std::invalid_argument("cuda solve: flight shape");
        s.flight_in.put(in);
        s.initial_frontier.reset(s.n);
        s.initial_send.reset(s.n);
        s.initial_emit.reset(s.n);
        s.flight_next.reset(s.n);
        s.flight_delta.reset(s.n);
        group_lines(s.n, exits, ne, s.exit_start, s.exit_terms, s.st);
        group_lines(s.n, incidents, ni, s.inc_start, s.inc_terms, s.st);
    }

    bool Solver::flight(const float* initial, const float* send, const float* emit, const float* delta,
                        const float* out_delta, bool boundary, int limit, int& rounds, float* flight, float* input,
                        float* exits, float* incident, bool chain) {
        Impl& s = *impl_;
        if (!s.n)
            return false;
        const int blocks = vec_blocks(s.n);
        // The iteration is finished. Reuse x as frontier, u1 as send, u0 as
        // accumulated flight, d as exits, b as relation_input, and done as a flag.
        if (initial) {
            s.put_vector(initial, s.initial_frontier.p);
            s.put_vector(send, s.initial_send.p);
            s.put_vector(emit, s.initial_emit.p);
        }
        if (delta)
            s.put_vector(delta, s.flight_delta.p);
        if (out_delta)
            s.put_vector(out_delta, s.flight_next.p);
        start_flight<<<blocks, THREADS, 0, s.st>>>(
            s.n, s.H.rows, s.flight_in.p, boundary, s.initial_frontier.p, s.initial_send.p, s.initial_emit.p,
            out_delta ? s.flight_next.p : nullptr, s.x.p, s.u1.p, s.b.p, s.u0.p, s.d.p);
        check_launch("start flight");
        if (chain) {
            FlightRows v{s.n,         s.H.rows,       limit,          s.flight_in.p,
                         s.f_start.p, s.b_end.p,      s.exit_start.p, s.H.start.p,
                         s.f_terms.p, s.exit_terms.p, s.H.terms.p,    delta ? s.flight_delta.p : nullptr,
                         s.x.p,       s.u1.p,         s.b.p,          s.u0.p,
                         s.d.p,       s.ctl};
            int resident = 0;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, k_flight_chain, THREADS, 0),
                  "flight occupancy");
            void* args[] = {&v};
            check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(k_flight_chain), resident * s.sms, THREADS, args,
                                              0, s.st),
                  "flight chain");
            straight_rows<<<blocks, THREADS, 0, s.st>>>(s.n, s.H.rows, s.flight_in.p, s.inc_start.p, s.inc_terms.p,
                                                        s.u0.p, s.b.p, s.x.p, nullptr);
            check_launch("flight incident");
            check(cudaMemcpyAsync(s.flag_host, &s.ctl->round, sizeof(int), cudaMemcpyDeviceToHost, s.st),
                  "flight rounds");
            s.get_vector(s.u0.p, flight);
            s.get_vector(s.b.p, input);
            s.get_vector(s.d.p, exits);
            s.get_vector(s.x.p, incident);
            rounds = *s.flag_host;
            return rounds != 0;
        }
        for (int it = 0; it < limit; ++it) {
            if (it) {
                ordered_rows<<<blocks, THREADS, 0, s.st>>>(s.n, s.H.rows, nullptr, nullptr, s.f_start.p, s.b_end.p,
                                                           s.f_terms.p, s.x.p, s.u1.p, false, false);
                check_launch("flight B");
            }
            straight_rows<<<blocks, THREADS, 0, s.st>>>(s.n, s.H.rows, s.flight_in.p, s.exit_start.p, s.exit_terms.p,
                                                        s.x.p, nullptr, s.u1.p, s.d.p);
            check_launch("flight exits");
            ordered_rows<<<blocks, THREADS, 0, s.st>>>(s.n, s.H.rows, s.H.start.p, s.H.terms.p, nullptr, nullptr,
                                                       nullptr, s.u1.p, s.flight_next.p, true, false);
            check_launch("flight H");
            check(cudaMemsetAsync(&s.ctl->done, 0, sizeof(int), s.st), "clear flight flag");
            flight_step<<<blocks, THREADS, 0, s.st>>>(s.n, s.flight_in.p, s.flight_next.p,
                                                      !it && delta ? s.flight_delta.p : nullptr, s.x.p, s.u0.p, s.b.p,
                                                      &s.ctl->done);
            check_launch("advance flight");
            check(cudaMemcpyAsync(s.flag_host, &s.ctl->done, sizeof(int), cudaMemcpyDeviceToHost, s.st), "flight flag");
            check(cudaStreamSynchronize(s.st), "flight convergence");
            rounds = it + 1;
            if (*s.flag_host)
                continue;
            straight_rows<<<blocks, THREADS, 0, s.st>>>(s.n, s.H.rows, s.flight_in.p, s.inc_start.p, s.inc_terms.p,
                                                        s.u0.p, s.b.p, s.x.p, nullptr);
            check_launch("flight incident");
            s.get_vector(s.u0.p, flight);
            s.get_vector(s.b.p, input);
            s.get_vector(s.d.p, exits);
            s.get_vector(s.x.p, incident);
            return true;
        }
        return false;
    }

    void Solver::set_exits(const std::vector<int>& offsets, const std::vector<ExitTerm>& terms) {
        impl_->offsets.put(offsets);
        impl_->exits.put(terms);
    }

    void Solver::trace_xu(const float* x, float* y) {
        Impl& s = *impl_;
        s.put_vector(x, s.u0.p);
        s.xu(Gate{}, s.u0.p, s.x.p);
        s.get_vector(s.x.p, y);
    }

    namespace {
        struct Reach {
            int n, entries, h_rows;
            const int *fs, *hs;
            const float4* f;
            const PackedScalar::Term* h;
            const float4 *rhs, *laid;
            char *a, *b;
            int* changed;
            unsigned long long* counts;
        };

        __device__ bool has_light(float4 v) {
            return v.x != 0 || v.y != 0 || v.z != 0;
        }

        // Pull through the existing destination CSR. At convergence both
        // buffers agree. No frontier, transpose or host level test is needed.
        __global__ void k_reach(Reach r) {
            auto grid = cooperative_groups::this_grid();
            const int thread = blockIdx.x * blockDim.x + threadIdx.x;
            const int stride = gridDim.x * blockDim.x;
            const int lane = threadIdx.x % 32;
            for (int i = thread; i < r.n; i += stride)
                r.a[i] = !(has_light(r.rhs[i]) || has_light(r.laid[i]));
            grid.sync();
            char *src = r.a, *dst = r.b;
            unsigned long long edges = 0;
            for (int level = 0;; ++level) {
                const int parity = level & 1;
                if (!thread)
                    r.changed[1 - parity] = 0;
                bool changed = false;
                for (int i = thread / 32; i < r.n; i += stride / 32) {
                    const bool dark = src[i];
                    bool lit = !dark;
                    if (dark || !level) {
                        const unsigned end = r.fs[i + 1];
                        for (unsigned j = r.fs[i] + lane; j < end; j += 32) {
                            const float4 v = r.f[j];
                            const bool nz = has_light(v);
                            if (!level)
                                edges += nz;
                            lit |= nz && !src[__float_as_int(v.w)];
                        }
                        if (i < r.h_rows) {
                            const unsigned stop = r.hs[i + 1];
                            for (unsigned j = r.hs[i] + lane; j < stop; j += 32) {
                                const auto v = r.h[j];
                                if (!level)
                                    edges += v.w != 0;
                                lit |= v.w != 0 && !src[v.col];
                            }
                        }
                    }
                    lit = __any_sync(0xffffffffu, lit);
                    if (!lane) {
                        dst[i] = !lit;
                        changed |= dark && lit;
                    }
                }
                if (changed)
                    atomicExch(r.changed + parity, 1);
                grid.sync();
                const bool more = r.changed[parity];
                // All blocks must observe this level before the flag is reused.
                grid.sync();
                if (!more)
                    break;
                char* swap = src;
                src = dst;
                dst = swap;
            }
            unsigned int entries = 0, priv = 0;
            for (int i = thread; i < r.n; i += stride)
                if (r.a[i])
                    (i < r.entries ? entries : priv)++;
            if (edges)
                atomicAdd(r.counts, edges);
            if (entries)
                atomicAdd(r.counts + 1, static_cast<unsigned long long>(entries));
            if (priv)
                atomicAdd(r.counts + 2, static_cast<unsigned long long>(priv));
        }
    }  // namespace

    void Solver::dark_mask(const float* rhs, const float* laid, int entries, char* mask, long long counts[3]) {
        Impl& s = *impl_;
        if (s.half || s.exact || !s.n)
            throw std::invalid_argument("device mask needs full packed sparse rows");
        int blocks = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_reach, THREADS, 0), "reach occupancy");
        Buf<unsigned long long> scratch;
        scratch.reset(4);
        check(cudaMemsetAsync(scratch.p, 0, 4 * sizeof(*scratch.p), s.st), "clear reach");
        s.put_vector(rhs, s.b.p);
        s.put_vector(laid, s.x.p);
        Reach r{s.n,
                entries,
                s.H.rows,
                s.f_start.p,
                s.H.start.p,
                s.f_terms.p,
                s.H.terms.p,
                s.b.p,
                s.x.p,
                reinterpret_cast<char*>(s.u0.p),
                reinterpret_cast<char*>(s.u1.p),
                reinterpret_cast<int*>(scratch.p + 3),
                scratch.p};
        void* args[] = {&r};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(k_reach), blocks * s.sms, THREADS, args, 0, s.st),
              "device reachability");
        check(cudaMemcpyAsync(mask, r.a, s.n, cudaMemcpyDeviceToHost, s.st), "dark mask");
        check(cudaMemcpyAsync(counts, scratch.p, 3 * sizeof(*counts), cudaMemcpyDeviceToHost, s.st), "dark counts");
        check(cudaStreamSynchronize(s.st), "dark result");
    }

    void Solver::apply(const float* x, float* y, bool with_g, double* ms) {
        const auto t = std::chrono::steady_clock::now();
        Impl& s = *impl_;
        s.put_vector(x, s.x.p);
        s.fb(Gate{}, s.x.p, nullptr, s.u1.p, nullptr, nullptr, false, with_g);
        s.get_vector(s.u1.p, y);
        if (ms)
            *ms = ms_since(t);
    }

    void Solver::upload(int n, const HostCsr& f, const HostCsr& g, const HostCsr& h, double* ms) {
        upload_merged(n, f, RelationView{g.rows, g.start, g.cols.data(), g.vals.data()}, h, ms);
    }

    void Solver::upload_merged(int n, const HostCsr& f, const RelationView& g, const HostCsr& h, double* ms) {
        const auto t = std::chrono::steady_clock::now();
        const auto starts = starts32(h, "H");
        const PackedScalar packed(starts, h.cols, h.vals);
        const double ms_pack = ms_since(t);
        upload_merged(n, f, g, packed, ms);
        if (ms)
            *ms += ms_pack;
    }

    void Solver::upload_merged(int n, const HostCsr& f, const RelationView& g, const PackedScalar& h, double* ms) {
        upload_merged(n, RelationView{f.rows, f.start, f.cols.data(), f.vals.data()}, g, h, ms);
    }

    void Solver::upload_merged(int n, const RelationView& f, const RelationView& g, const PackedScalar& h, double* ms,
                               PackTeam team) {
        const auto t = std::chrono::steady_clock::now();
        Impl& s = *impl_;
        if (n < 0 || f.rows != n || f.start.size() != static_cast<std::size_t>(n) + 1 || g.rows > n || h.rows() > n ||
            (g.rows > 0 && g.start.size() < static_cast<std::size_t>(g.rows) + 1)) {
            throw std::invalid_argument("cuda solve: operator shapes do not match the unknowns");
        }
        s.n = n;
        s.fr_on = false;
        s.fr_start.release();
        s.fr_terms.release();
        const std::int64_t bn = f.start[static_cast<std::size_t>(n)];
        const std::int64_t gn = g.rows > 0 ? g.start[static_cast<std::size_t>(g.rows)] : 0;
        if (bn + gn > INT32_MAX)
            throw std::runtime_error("cuda solve: F has over 2^31 terms");
        s.b_nnz = bn;
        s.f_nnz = bn + gn;
        // Merged starts: row i holds B's terms of i and then G's.
        std::vector<int> rs(static_cast<std::size_t>(n) + 1), be(static_cast<std::size_t>(n));
        int max_row = 0;
        for (int i = 0; i <= n; ++i) {
            const std::int64_t gi = g.rows > 0 ? g.start[static_cast<std::size_t>(std::min(i, g.rows))] : 0;
            rs[i] = static_cast<int>(f.start[i] + gi);
            if (i > 0)
                max_row = std::max(max_row, rs[i] - rs[i - 1]);
        }
        for (int i = 0; i < n; ++i)
            be[i] = rs[i] + static_cast<int>(f.start[i + 1] - f.start[i]);
        s.f_max_row = max_row;
        const double ms_starts = ms_since(t);
        // rs is final. The CPU stable sort reads it while this thread uploads H and
        // prepares F. The future is joined before rs can go out of scope, even on error.
        auto bins = make_bins(rs, s.exact);
        s.H.put(h);
        const double ms_h = ms_since(t) - ms_starts;
        s.f_start.put(rs);
        s.b_end.put(be);
        s.f_bins.clear();
        s.fr_bins.clear();
        s.half = !s.exact && env_on("BOLT_GPU_HALF");
        float half_scale = 1.f;
        if (s.half) {
            // The weights times 2^k, k such that the largest is below 2^15 (fp16's range used fully).
            float wmax = 0.f;
            for (std::int64_t k = 0; k < 3 * bn; ++k)
                wmax = std::max(wmax, std::fabs(f.vals[k]));
            for (std::int64_t k = 0; k < 3 * gn; ++k)
                wmax = std::max(wmax, std::fabs(g.vals[k]));
            const int shift = wmax > 0.f ? static_cast<int>(std::floor(std::log2(32768.f / wmax))) - 1 : 0;
            half_scale = std::ldexp(1.f, shift);
            s.half_inv_scale = std::ldexp(1.f, -shift);
            s.f_terms.release();
            s.f_cols.reset(static_cast<std::size_t>(s.f_nnz), "F columns");
            s.f_half.reset(3 * static_cast<std::size_t>(s.f_nnz), "F half weights");
        } else {
            s.f_cols.release();
            s.f_half.release();
            s.f_terms.reset(static_cast<std::size_t>(s.f_nnz), "F terms");
        }
        // Double-buffer the terms, keeping whole rows together. Pin only the useful
        // storage for a single chunk, otherwise budget 32 MiB unless a row needs more.
        if (s.f_nnz > 0) {
            const std::size_t total = static_cast<std::size_t>(s.f_nnz);
            const auto min_cap = static_cast<std::size_t>(max_row);
            std::size_t cap = std::min(total, std::max(std::size_t(1) << 20, min_cap));
            int slots = total == cap ? 1 : 2;
            const int threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
            std::vector<int> split(threads + 1);
            Term3* staging = s.take_slots(slots, cap, min_cap);
            // The loop uses these events only after upload has drained the stream.
            auto& done_ev = s.ev;
            auto pack_half = [&](Term3* dst, int base, int r0, int r1) {
                int* cols = reinterpret_cast<int*>(dst);
                unsigned short* w = reinterpret_cast<unsigned short*>(cols + cap);
                auto h = [&](float v) {
                    // __half_as_ushort is device-only in early CUDA 12 toolkits.
                    const __half value = __float2half_rn(v * half_scale);
                    unsigned short bits;
                    static_assert(sizeof(bits) == sizeof(value));
                    std::memcpy(&bits, &value, sizeof(bits));
                    return bits;
                };
                for (int i = r0; i < r1; ++i) {
                    std::size_t o = static_cast<std::size_t>(rs[i] - base);
                    for (std::int64_t k = f.start[i]; k < f.start[i + 1]; ++k, ++o) {
                        cols[o] = f.cols[k];
                        for (int q = 0; q < 3; ++q)
                            w[3 * o + q] = h(f.vals[3 * k + q]);
                    }
                    if (i < g.rows) {
                        for (std::int64_t k = g.start[i]; k < g.start[i + 1]; ++k, ++o) {
                            cols[o] = g.cols[k];
                            for (int q = 0; q < 3; ++q)
                                w[3 * o + q] = h(g.vals[3 * k + q]);
                        }
                    }
                }
            };
            auto pack_rows = [&](Term3* dst, int base, int r0, int r1) {
                if (s.half)
                    return pack_half(dst, base, r0, r1);
                for (int i = r0; i < r1; ++i) {
                    Term3* o = dst + (rs[i] - base);
                    for (std::int64_t k = f.start[i]; k < f.start[i + 1]; ++k, ++o)
                        *o = Term3{f.vals[3 * k], f.vals[3 * k + 1], f.vals[3 * k + 2], f.cols[k]};
                    if (i < g.rows) {
                        for (std::int64_t k = g.start[i]; k < g.start[i + 1]; ++k, ++o)
                            *o = Term3{g.vals[3 * k], g.vals[3 * k + 1], g.vals[3 * k + 2], g.cols[k]};
                    }
                }
            };
            int r0 = 0, chunk = 0;
            try {
                while (r0 < n) {
                    // The rows [r0, r1) whose terms fit the chunk.
                    const int limit = rs[r0] + static_cast<int>(std::min<std::size_t>(cap, INT32_MAX - rs[r0]));
                    int r1 = static_cast<int>(std::upper_bound(rs.begin() + r0 + 1, rs.end(), limit) - rs.begin()) - 1;
                    r1 = std::max(r1, r0 + 1);
                    const int k = chunk % slots;
                    if (chunk >= slots)
                        check(cudaEventSynchronize(done_ev[k]), "staging");
                    Term3* const pin = staging + k * cap;
                    const int base = rs[r0];
                    const long long terms = rs[r1] - base;
                    if (terms > 0) {
                        const int parts = terms > 65536 ? threads : 1;
                        // Split by term count at row boundaries. Each part has a disjoint
                        // output range and the transfer waits for all parts.
                        split[0] = r0;
                        split[parts] = r1;
                        for (int p = 1; p < parts; ++p) {
                            const int want = base + static_cast<int>(terms * p / parts);
                            const auto first = rs.begin() + split[p - 1];
                            split[p] = static_cast<int>(std::lower_bound(first, rs.begin() + r1, want) - rs.begin());
                        }
                        auto pack = [&](int p) { pack_rows(pin, base, split[p], split[p + 1]); };
                        if (parts == 1) {
                            pack(0);
                        } else if (team) {
                            team(parts, pack);
                        } else {
                            std::vector<std::future<void>> pool;
                            pool.reserve(parts - 1);
                            for (int p = 1; p < parts; ++p)
                                pool.push_back(std::async(std::launch::async | std::launch::deferred, pack, p));
                            pack(0);
                            for (auto& part : pool)
                                part.get();
                        }
                        if (s.half) {
                            const int* cols = reinterpret_cast<const int*>(pin);
                            check(cudaMemcpyAsync(s.f_cols.p + base, cols,
                                                  static_cast<std::size_t>(terms) * sizeof(int), cudaMemcpyHostToDevice,
                                                  s.st),
                                  "copy F");
                            check(cudaMemcpyAsync(s.f_half.p + 3 * static_cast<std::size_t>(base), cols + cap,
                                                  3 * static_cast<std::size_t>(terms) * sizeof(unsigned short),
                                                  cudaMemcpyHostToDevice, s.st),
                                  "copy F");
                        } else {
                            check(cudaMemcpyAsync(s.f_terms.p + base, pin,
                                                  static_cast<std::size_t>(terms) * sizeof(Term3),
                                                  cudaMemcpyHostToDevice, s.st),
                                  "copy F");
                        }
                        check(cudaEventRecord(done_ev[k], s.st), "event");
                    }
                    r0 = r1;
                    ++chunk;
                }
                check(cudaStreamSynchronize(s.st), "copy F");
            } catch (...) {
                cudaStreamSynchronize(s.st);
                cudaFreeHost(staging);
                throw;
            }
            cudaFreeHost(staging);
        }
        if (bins.valid())
            s.f_bins.put(bins.get());
        const double ms_f = ms_since(t) - ms_starts - ms_h;
        s.set_widths();
        s.allocate_vectors();
        check(cudaDeviceSynchronize(), "upload");
        if (ms)
            *ms = ms_since(t);
        if (s.verbose) {
            std::fprintf(stderr,
                         "GPU_FINE n=%d F_nnz=%lld (B %lld) mean_row=%.1f max_row=%d lanes=%d H_rows=%d H_nnz=%lld "
                         "H_max_row=%d H_lanes=%d half=%d\n",
                         n, s.f_nnz, s.b_nnz, n ? double(s.f_nnz) / n : 0.0, s.f_max_row, s.fine_w, s.H.rows, s.H.nnz,
                         s.H.max_row, s.h_w, s.half ? 1 : 0);
            // Row-length percentiles of F.
            std::vector<int> len(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i)
                len[i] = rs[i + 1] - rs[i];
            std::sort(len.begin(), len.end());
            if (n) {
                long long tail = 0;
                for (int i = 0; i < n; ++i)
                    if (len[i] > 4096)
                        tail += len[i];
                std::fprintf(stderr,
                             "GPU_FINE rows p50=%d p90=%d p99=%d p99.9=%d max=%d empty=%lld terms_in_rows>4096=%lld\n",
                             len[n / 2], len[n * 9 / 10], len[static_cast<std::size_t>(n * 0.99)],
                             len[static_cast<std::size_t>(n * 0.999)], len[n - 1],
                             static_cast<long long>(std::count(len.begin(), len.end(), 0)), tail);
            }
            std::fprintf(stderr,
                         "GPU_UPLOAD starts_ms=%.1f H_ms=%.1f F_ms=%.1f (bins, pack, copy) total_ms=%.1f F_GBps=%.2f\n",
                         ms_starts, ms_h, ms_f, ms ? *ms : 0.0, s.f_nnz * 16.0 / 1e6 / std::max(ms_f, 1e-3));
            {
                // How a 16-bit column delta layout would fare: gaps over 32767 in the row order.
                long long big = 0, unsorted = 0;
                for (int i = 0; i < n; ++i) {
                    auto scan = [&](const auto& m, int row) {
                        for (std::int64_t k = m.start[row] + 1; k < m.start[row + 1]; ++k) {
                            const int gap = m.cols[k] - m.cols[k - 1];
                            big += (gap > 32767 || gap < -32767);
                            unsorted += gap < 0;
                        }
                    };
                    scan(f, i);
                    if (i < g.rows)
                        scan(g, i);
                }
                std::fprintf(stderr, "GPU_DELTA16 gaps>32767=%lld descending=%lld of %lld\n", big, unsorted, s.f_nnz);
            }
            std::fprintf(stderr, "GPU_BINS short=%d mid=%d long=%d segments=%d seg_len=%d\n", s.f_bins.n_short,
                         s.f_bins.n_mid, s.f_bins.n_long, s.f_bins.n_seg, s.f_bins.seg_len);
            s.memory_note("after upload");
        }
    }

    namespace {
        __global__ void map_triplets(int n, int* row, const int* col, const float3* weight, const int* out,
                                     const int* in, int rb, int cb, bool needs_scale, float4* terms, int* counts) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const int r = out ? out[row[i]] : rb + row[i];
                const int c = in ? in[col[i]] : cb + col[i];
                // Keep the scale flag in the sign bit until kept publishes its exit scales.
                const float3 w = weight[i];
                row[i] = r;
                terms[i] = make_float4(w.x, w.y, w.z, __int_as_float(needs_scale ? ~c : c));
                atomicAdd(counts + r + 1, 1);
            }
        }

        __global__ void merge_offsets(int n, const int* bs, const int* gs, int* rs, int* be) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                rs[i] = bs[i] + gs[i];
                be[i] = bs[i + 1] + gs[i];
            }
            if (!threadIdx.x && !blockIdx.x)
                rs[n] = bs[n] + gs[n];
        }

        __global__ void merge_cells(int n, const int* rows, const float4* terms, const int* gs, const float* scale,
                                    float4* dest) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const int row = rows[i];
                float4 t = terms[i];
                if (__float_as_int(t.w) < 0) {
                    const float f = scale ? scale[row] : 1.f;
                    t = make_float4(f * t.x, f * t.y, f * t.z, __int_as_float(~__float_as_int(t.w)));
                }
                dest[i + gs[row]] = t;
            }
        }

        __global__ void interleave_h(int n, const int* col, const float* w, PackedScalar::Term* terms) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
                terms[i] = {w[i], col[i]};
        }

        // Every long row gets one contiguous segment range. Independent
        // allocations need not arrive in row order, so store both endpoints.
        __global__ void bin_rows(int n, const int* rs, int limit, int seg, int* count, int* sr, int* mr, int* lr,
                                 int* ls, int* rows, int* beg) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const int len = rs[i + 1] - rs[i];
                if (len <= limit)
                    sr[atomicAdd(count, 1)] = i;
                else if (len <= seg)
                    mr[atomicAdd(count + 1, 1)] = i;
                else {
                    const int q = atomicAdd(count + 3, 1);
                    const int size = 1 + (len - 1) / seg;
                    const int at = atomicAdd(count + 2, size);
                    lr[q] = i;
                    ls[2 * q] = at;
                    ls[2 * q + 1] = at + size;
                    for (int j = 0; j < size; ++j) {
                        rows[at + j] = i;
                        beg[at + j] = rs[i] + j * seg;
                    }
                }
            }
        }

        void Bins::classify_device(int n, const int* starts, cudaStream_t stream) {
            check(cudaMemsetAsync(device_counts.p, 0, 4 * sizeof(int), stream), "clear bins");
            bin_rows<<<vec_blocks(n), THREADS, 0, stream>>>(
                n, starts, env_int("BOLT_GPU_SHORT", 12), seg_len, device_counts.p, short_rows.p,
                mid_rows.p, long_rows.p, long_seg.p, seg_row.p, seg_beg.p);
            check_launch("classify rows");
        }
    }  // namespace

#include "stage_h.cuh"

    __global__ void expand_b(int n, const int* starts, const WireRgb* terms, int* rows, float4* ordered) {
        const int lane = threadIdx.x % 32;
        for (int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32; r < n; r += gridDim.x * blockDim.x / 32) {
            for (int i = starts[r] + lane; i < starts[r + 1]; i += 32) {
                const auto v = terms[i];
                rows[i] = r;
                ordered[i] = make_float4(__half2float(__ushort_as_half(v.r)), __half2float(__ushort_as_half(v.g)),
                                         __half2float(__ushort_as_half(v.b)),
                                         __uint_as_float(unsigned(v.lo) | (unsigned(v.hi) << 16)));
            }
        }
    }
    int Solver::staged_b_terms() const {
        return int(impl_->early_terms.n);
    }
    bool Solver::has_mixed_groups() const {
        return bool(impl_->mixed_b);
    }

    void Solver::stage_b(int n, int bn, const std::vector<RawBlock>& blocks, WireCsr wire,
                         const MixedGroupInput* mixed) {
        const auto start = std::chrono::steady_clock::now();
        auto& s = *impl_;
        StageStorage on_stream(s.st);
        if (n < 2 || s.n || s.exact || s.early_starts.p)
            throw std::logic_error("invalid B staging");
        s.u0.reset(n);
        s.u1.reset(n);
        auto& sorted = s.early_rows;
        auto& bs = s.early_starts;
        auto& ordered = s.early_terms;
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            if (bytes)
                check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s.st), "raw CSR input");
        };
        if (mixed) {
            s.mixed_b = std::make_unique<Impl::MixedStorage>();
            auto& groups = *s.mixed_b;
            static_assert(sizeof(MixedGroupInput::Rgb) == sizeof(float3));
            const auto upload = [&](auto& dst, const auto& src) {
                dst.reset(src.size());
                copy(dst.p, src.data(), src.size() * sizeof(*dst.p));
            };
            upload(groups.mixed_row_ids, mixed->row_ids);
            upload(groups.mixed_col_ids, mixed->col_ids);
            upload(groups.mixed_row_start, mixed->row_start);
            upload(groups.mixed_refs, mixed->refs);
            upload(groups.mixed_dense, mixed->dense);
            upload(groups.mixed_factors, mixed->factors);
            upload(groups.mixed_dense_rgb, mixed->dense_rgb);
            upload(groups.mixed_left, mixed->left_rgb);
            upload(groups.mixed_right, mixed->right_rgb);
            groups.mixed_partial.reset(mixed->refs.size());
            groups.private_dense = mixed->private_dense;
            groups.private_factors = mixed->private_factors;
        }
        Buf<int> row, cols, counts;
        Buf<float3> weights;
        Buf<float4> mapped;
        Buf<unsigned char> work;
        if (wire.data) {
            const size_t index_bytes = (n + 1) * sizeof(int);
            if (wire.bytes != index_bytes + bn * sizeof(WireRgb))
                throw std::invalid_argument("B wire sizes");
            sorted.reset(bn);
            bs.reset(n + 1);
            ordered.reset(bn);
            work.reset(wire.bytes);
            copy(work.p, wire.data, wire.bytes);
            check(cudaMemcpyAsync(bs.p, work.p, index_bytes, cudaMemcpyDeviceToDevice, s.st), "B offsets");
            expand_b<<<vec_blocks(n * 32), THREADS, 0, s.st>>>(
                n, bs.p, reinterpret_cast<const WireRgb*>(work.p + index_bytes), sorted.p, ordered.p);
            check_launch("expand B");
            check(cudaStreamSynchronize(s.st), "B ready");
            std::printf("STAGED_WIRE B bytes=%zu ready_ms=%.3f\n", wire.bytes, ms_since(start));
            return;
        }
        row.reset(bn);
        sorted.reset(bn);
        cols.reset(bn);
        weights.reset(bn);
        counts.reset(n + 1);
        bs.reset(n + 1);
        mapped.reset(bn);
        ordered.reset(bn);
        size_t scan = 0, sort = 0;
        int bits = 1;
        while ((1u << bits) < static_cast<unsigned>(n))
            ++bits;
        check(cub::DeviceScan::InclusiveSum(nullptr, scan, counts.p, bs.p, n + 1, s.st), "raw scan sizing");
        if (bn)
            check(
                cub::DeviceRadixSort::SortPairs(nullptr, sort, row.p, sorted.p, mapped.p, ordered.p, bn, 0, bits, s.st),
                "raw sort sizing");
        work.reset(std::max(scan, sort));
        const double alloc = ms_since(start);
        check(cudaMemsetAsync(counts.p, 0, (n + 1) * sizeof(int), s.st), "clear raw counts");
        auto* out = reinterpret_cast<int*>(s.u0.p);
        auto* in = reinterpret_cast<int*>(s.u1.p);
        int offset = 0;
        for (const auto& b : blocks) {
            if (b.out)
                copy(out, b.out->data(), b.out->size() * sizeof(int));
            if (b.in)
                copy(in, b.in->data(), b.in->size() * sizeof(int));
            copy(row.p + offset, b.rows, b.size * sizeof(int));
            copy(cols.p, b.cols, b.size * sizeof(int));
            copy(weights.p, b.rgb, b.size * sizeof(float3));
            map_triplets<<<vec_blocks(b.size), THREADS, 0, s.st>>>(
                b.size, row.p + offset, cols.p, weights.p, b.out ? out : nullptr, b.in ? in : nullptr, b.row_base,
                b.col_base, b.scale, mapped.p + offset, counts.p);
            check_launch("map cell");
            offset += b.size;
        }
        check(cub::DeviceScan::InclusiveSum(work.p, scan, counts.p, bs.p, n + 1, s.st), "raw row starts");
        if (bn) {
            check(
                cub::DeviceRadixSort::SortPairs(work.p, sort, row.p, sorted.p, mapped.p, ordered.p, bn, 0, bits, s.st),
                "order B");
        }
        const double queued = ms_since(start);
        check(cudaStreamSynchronize(s.st), "ordered B");
        std::printf("RAW_B alloc_ms=%.3f uploads_map_sort_submit_ms=%.3f drain_ms=%.3f\n", alloc, queued - alloc,
                    ms_since(start) - queued);
    }

    void Solver::upload_target(const DeviceRelation& g, StagedH& h) {
        check(cudaSetDevice(g.device), "target CUDA device");
        StageStorage storage(impl_->st);
        upload_raw(g.unknowns, int(impl_->early_terms.n), {}, nullptr, nullptr, nullptr, nullptr, &g, {}, &h,
                   g.target_capacity >= 0);
    }

    void Solver::commit_target(const DeviceRelation& g) {
        auto& s = *impl_;
        StageStorage storage(s.st);
        const int n = s.n;
        if (g.nnz > INT32_MAX - s.b_nnz)
            throw std::length_error("final target CSR exceeds int range");
        s.f_nnz = s.b_nnz + g.nnz;
        Buf<int> start, b_end, cols;
        Buf<float4> terms;
        Buf<unsigned short> rgb;
        Buf<uint2> packed;
        start.reset(n + 1);
        b_end.reset(n);
        terms.reset(s.f_nnz);
        cols.reset(s.packed.available & 1 ? s.f_nnz : 0);
        rgb.reset(cols.n * 3);
        packed.reset(s.packed.available & 2 ? s.f_nnz : 0);
        s.f_bins.reserve_device(n, s.f_nnz);

        check(cudaStreamWaitEvent(s.st, g.target_ready, 0), "wait for replacement target");
        merge_offsets<<<vec_blocks(n), THREADS, 0, s.st>>>(n, s.early_starts.p, g.by_target.start, start.p, b_end.p);
        check_launch("commit F offsets");
        const compact::FPayload base{s.f_terms.p, s.packed.cols.p, s.packed.rgb.p, s.packed.f.p};
        const compact::FPayload result{terms.p, cols.p, rgb.p, packed.p};
        compact::stitch_f<<<vec_blocks(32LL * n), THREADS, 0, s.st>>>(
            n, s.f_start.p, s.b_end.p, base, start.p, b_end.p, g.by_target, result);
        check_launch("commit replacement rows");
        check(cudaEventRecord(s.target_last_read, s.st), "record final target last read");
        s.f_bins.classify_device(n, start.p, s.st);
        if (g.delta_commit_clock)
            check(cudaEventRecord(g.delta_commit_clock, s.st), "time replacement commit");
        s.f_start.swap(start);
        s.b_end.swap(b_end);
        s.f_terms.swap(terms);
        s.packed.cols.swap(cols);
        s.packed.rgb.swap(rgb);
        s.packed.f.swap(packed);
        s.set_widths();
    }

    void Solver::upload_raw(int n, int bn, const std::vector<RawBlock>& blocks, const std::vector<float>* scale,
                            const int* gs, const int* gc, const float* gv, const DeviceRelation* resident_g,
                            const std::function<ScalarView()>& get_h, StagedH* staged, bool bounded) {
        Impl& s = *impl_;
        const int gn = bounded ? resident_g->target_capacity : resident_g ? resident_g->nnz : gs ? gs[n] : 0;
        if (s.n || n < 2 || s.exact || gn > INT32_MAX - bn)
            throw std::invalid_argument("invalid raw CSR");
        if (!s.early_starts.p)
            stage_b(n, bn, blocks);
        if (s.early_starts.n != size_t(n + 1) || s.early_terms.n != size_t(bn))
            throw std::logic_error("B staging shape mismatch");
        const auto start = std::chrono::steady_clock::now();
        s.n = n;
        s.f_nnz = bn + gn;
        s.b_nnz = bn;
        s.allocate_vectors();
        s.f_start.reset(n + 1);
        s.f_terms.reset(s.f_nnz);
        s.b_end.reset(n);
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            if (bytes)
                check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s.st), "raw CSR input");
        };
        Buf<int> cols, gstarts;
        Buf<float3> weights;
        Buf<float> local_factors;
        auto& factors = env_on("BOLT_DEVICE_MOMENTS") ? s.moment_scale : local_factors;
        if (!resident_g) {
            cols.reset(gn);
            weights.reset(gn);
        }
        if (resident_g &&
            (resident_g->device != s.device || resident_g->unknowns != n || !resident_g->by_target.start ||
             (gn && (!resident_g->by_target.index || !resident_g->by_target.rgb))))
            throw std::invalid_argument("device G shape or ordinal mismatch");
        if (!resident_g)
            gstarts.reset(n + 1);
        const int* starts = resident_g ? resident_g->by_target.start : gstarts.p;
        const bool early = resident_g && resident_g->target_ready;
        const bool owned_scale = &factors == &s.moment_scale;
        factors.reset(early ? (owned_scale ? resident_g->exit_scale_count : 0) : (scale ? scale->size() : 0));
        auto& bins = s.f_bins;
        const bool provisional = resident_g && resident_g->target_provisional;
        if (!provisional)
            bins.reserve_device(n, s.f_nnz);
        const double alloc = ms_since(start);
        if (!resident_g) {
            if (gs)
                copy(gstarts.p, gs, (n + 1) * sizeof(int));
            else
                check(cudaMemsetAsync(gstarts.p, 0, (n + 1) * sizeof(int), s.st), "empty G");
        }
        if (early) {
            check(cudaStreamWaitEvent(s.st, resident_g->target_ready, 0), "wait for G target rows");
            if (factors.p)
                check(cudaMemcpyAsync(factors.p, resident_g->exit_scale, factors.n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s.st),
                      "retain entry scale");
        } else if (factors.p) {
            copy(factors.p, scale->data(), factors.n * sizeof(float));
        }
        const float* exit_scale = early ? resident_g->exit_scale : factors.p;
        if (has_mixed_groups()) {
            s.mixed_b->mixed_exit_scale.reset(early ? resident_g->exit_scale_count : factors.n);
            if (s.mixed_b->mixed_exit_scale.p)
                check(cudaMemcpyAsync(s.mixed_b->mixed_exit_scale.p, exit_scale,
                                      s.mixed_b->mixed_exit_scale.n * sizeof(float), cudaMemcpyDeviceToDevice, s.st),
                      "retain mixed B exit scale");
        }
        const double scale_end = ms_since(start);
        merge_offsets<<<vec_blocks(n), THREADS, 0, s.st>>>(n, s.early_starts.p, starts, s.f_start.p, s.b_end.p);
        check_launch("merge offsets");
        if (bn) {
            merge_cells<<<vec_blocks(bn), THREADS, 0, s.st>>>(bn, s.early_rows.p, s.early_terms.p, starts, exit_scale,
                                                              s.f_terms.p);
            check_launch("merge B");
        }
        const double merge_end = ms_since(start);
        if (gn) {
            if (!resident_g) {
                copy(cols.p, gc, gn * sizeof(int));
                copy(weights.p, gv, gn * sizeof(float3));
            }
            const auto* rgb = resident_g ? resident_g->by_target.rgb : reinterpret_cast<const float*>(weights.p);
            const auto* index = resident_g ? resident_g->by_target.index : cols.p;
            place_relation<<<vec_blocks(32LL * n), THREADS, 0, s.st>>>(rgb, index, 0, gn, 0, n, starts, s.b_end.p,
                                                                       s.f_terms.p);
            check_launch("merge G");
        }
        if (early) {
            check(cudaEventCreateWithFlags(&s.target_last_read, cudaEventDisableTiming), "create target last read");
            check(cudaEventRecord(s.target_last_read, s.st), "record target last read");
        }
        const double g_end = ms_since(start);
        if (!provisional)
            bins.classify_device(n, s.f_start.p, s.st);
        const double bins_end = ms_since(start);
        if (staged) {
            staged->consume(s.H, s.device, s.st);
            if (s.H.rows > n)
                throw std::invalid_argument("staged H shape");
        } else {
            const auto h = get_h();
            if (h.start.empty() || h.start.size() > size_t(n) + 1 || h.cols.size() != h.vals.size() ||
                size_t(h.start.back()) != h.cols.size())
                throw std::invalid_argument("raw H shape");
            s.H.rows = int(h.start.size()) - 1;
            s.H.nnz = h.start.back();
            s.H.start.reset(h.start.size());
            s.H.terms.reset(h.cols.size());
            copy(s.H.start.p, h.start.data(), h.start.size() * sizeof(int));
            if (s.H.nnz) {
                if (cols.n < h.cols.size())
                    cols.reset(h.cols.size());
                if (weights.n < h.cols.size())
                    weights.reset(h.cols.size());
                copy(cols.p, h.cols.data(), h.cols.size() * sizeof(int));
                copy(weights.p, h.vals.data(), h.vals.size() * sizeof(float));
                interleave_h<<<vec_blocks(s.H.nnz), THREADS, 0, s.st>>>(
                    int(s.H.nnz), cols.p, reinterpret_cast<const float*>(weights.p), s.H.terms.p);
                check_launch("pack H");
            }
        }
        const double h_end = ms_since(start);
        if (!bounded)
            s.set_widths();
        s.packed.build(s.st, n, int(s.f_nnz), s.f_terms.p, s.H, bounded ? s.f_start.p + n : nullptr);
        const double pack_end = ms_since(start);
        check(cudaStreamSynchronize(s.st), "raw CSR");
        std::printf("RAW_FINAL alloc_ms=%.3f offsets_scale_ms=%.3f merge_ms=%.3f g_ms=%.3f bins_ms=%.3f "
                    "h_ms=%.3f pack_ms=%.3f drain_ms=%.3f\n",
                    alloc, scale_end - alloc, merge_end - scale_end, g_end - merge_end, bins_end - g_end,
                    h_end - bins_end, pack_end - h_end, ms_since(start) - pack_end);
    }

    StreamStats Solver::upload_streamed(const StreamInput& input, PackTeam team) {
        using Clock = std::chrono::steady_clock;
        Impl& s = *impl_;
        StreamStats stats;
        const auto& bs = input.b_start;
        const auto* gs = input.g_start;
        if (s.n || bs.size() < 3 || bs.size() - 1 > INT32_MAX || !team)
            throw std::invalid_argument("cuda solve: invalid streamed upload");
        const int n = s.n = static_cast<int>(bs.size() - 1);
        const int bn = bs[n], gn = gs ? gs[n] : 0;
        if (gn > INT32_MAX - bn)
            throw std::runtime_error("cuda solve: F has over 2^31 terms");
        s.b_nnz = bn;
        s.f_nnz = bn + gn;
        std::vector<int> rs(bs.size()), be(n);
        for (int i = 0; i < n; ++i) {
            be[i] = bs[i + 1] + (gs ? gs[i] : 0);
            rs[i + 1] = bs[i + 1] + (gs ? gs[i + 1] : 0);
            s.f_max_row = std::max(s.f_max_row, rs[i + 1] - rs[i]);
        }
        auto bins = make_bins(rs, s.exact);
        const auto alloc = Clock::now();
        s.f_start.put(rs);
        s.b_end.reset(n);
        s.f_terms.reset(s.f_nnz, "F terms");
        s.allocate_vectors();
        stats.alloc = ms_since(alloc);

        // Reuse the iteration vectors x (chunk data) and d (G starts). Only
        // the upload stream touches them until this function has drained.
        // At most the old 32 MiB, even for a single exceptionally long row.
        static_assert(sizeof(IndexedTerm) == 20);
        const std::size_t units = static_cast<std::size_t>(s.f_nnz) + input.h_terms / 2;
        std::size_t cap =
            std::min({static_cast<std::size_t>(n), std::size_t{1} << 20, std::max(std::size_t{2}, units)});
        int slots = units / cap >= 2 ? 2 : 1;
        const auto pin = Clock::now();
        const auto min_cap = std::min(cap, static_cast<std::size_t>(std::max(2, s.f_max_row)));
        auto* staging = s.f_nnz || input.h_terms ? s.take_slots(slots, cap, min_cap) : nullptr;
        stats.pin = ms_since(pin);
        stats.slots = slots;
        stats.pin_bytes = staging ? slots * cap * sizeof(Term3) : 0;
        // Each slot event follows its copy and scatter. The CPU fills the
        // other slot while they run. Stream order protects reuse of x.
        auto copy = [&](void* to, const void* from, std::size_t bytes) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, s.st), "stream operators");
        };
        auto stream = [&](int total, std::size_t width, double& packing, auto pack, auto submit) {
            const int limit = static_cast<int>(cap * sizeof(Term3) / width);
            for (int base = 0; base < total;) {
                const int count = std::min(total - base, limit);
                const int slot = static_cast<int>(stats.chunks % slots);
                if (stats.chunks >= static_cast<std::size_t>(slots)) {
                    const auto t = Clock::now();
                    check(cudaEventSynchronize(s.ev[slot]), "stream staging");
                    stats.wait_slot += ms_since(t);
                }
                auto* dst = staging + slot * cap;
                const auto t = Clock::now();
                // Coarse rows and the dark graph are still using the CPU. Keep
                // each copy large and avoid waiting for an entire extra team.
                const int parts = std::min(4, (count + 65535) / 65536);
                auto fill = [&](int p) { pack(dst, base, count, count * p / parts, count * (p + 1) / parts); };
                if (parts == 1)
                    fill(0);
                else
                    team(parts, fill);
                packing += ms_since(t);
                const auto launch = Clock::now();
                submit(dst, base, count);
                check(cudaEventRecord(s.ev[slot], s.st), "stream event");
                stats.submit += ms_since(launch);
                ++stats.chunks;
                base += count;
            }
        };
        try {
            copy(s.b_end.p, be.data(), be.size() * sizeof(int));
            auto* g_start = reinterpret_cast<int*>(s.d.p);
            if (gn)
                copy(g_start, gs, bs.size() * sizeof(int));
            stream(
                bn, sizeof(IndexedTerm), stats.pack_b,
                [&](Term3* dst, int base, int, int lo, int hi) {
                    input.pack_b(base + lo, base + hi, rs.data(), reinterpret_cast<IndexedTerm*>(dst) + lo);
                },
                [&](Term3* src, int, int count) {
                    copy(s.x.p, src, count * sizeof(IndexedTerm));
                    place_blocks<<<vec_blocks(count), THREADS, 0, s.st>>>(reinterpret_cast<const IndexedTerm*>(s.x.p),
                                                                          count, s.f_terms.p);
                    check_launch("place B");
                });
            stream(
                gn, sizeof(Term3), stats.pack_g,
                [&](Term3* dst, int base, int count, int lo, int hi) {
                    // Two flat copies. No row traversal or RGB interleave on the CPU.
                    auto* rgb = reinterpret_cast<float*>(dst);
                    auto* cols = reinterpret_cast<int*>(rgb + 3 * count);
                    const auto k = static_cast<std::size_t>(base + lo);
                    std::memcpy(rgb + 3 * lo, input.g_vals + 3 * k, 3 * (hi - lo) * sizeof(float));
                    std::memcpy(cols + lo, input.g_cols + k, (hi - lo) * sizeof(int));
                },
                [&](Term3* src, int base, int count) {
                    const int end = base + count;
                    const int first = static_cast<int>(std::upper_bound(gs, gs + n, base) - gs) - 1;
                    const int last = static_cast<int>(std::lower_bound(gs + first + 1, gs + n, end) - gs);
                    copy(s.x.p, src, count * sizeof(Term3));
                    auto* rgb = reinterpret_cast<const float*>(s.x.p);
                    auto* cols = reinterpret_cast<const int*>(rgb + 3 * count);
                    place_relation<<<vec_blocks(32LL * (last - first)), THREADS, 0, s.st>>>(
                        rgb, cols, base, end, first, last, g_start, s.b_end.p, s.f_terms.p);
                    check_launch("place G");
                });
            const auto wait = Clock::now();
            const auto h = input.get_h();
            stats.wait_h = ms_since(wait);
            if (h.start.empty() || h.start.size() > bs.size() || h.start.front() != 0 ||
                h.cols.size() != input.h_terms || h.cols.size() != h.vals.size() ||
                static_cast<std::size_t>(h.start.back()) != h.cols.size())
                throw std::invalid_argument("cuda solve: scalar CSR shape");
            s.H.rows = static_cast<int>(h.start.size() - 1);
            s.H.nnz = h.start.back();
            for (int i = 0; i < s.H.rows; ++i) {
                if (h.start[i + 1] < h.start[i])
                    throw std::invalid_argument("cuda solve: decreasing scalar row starts");
                s.H.max_row = std::max(s.H.max_row, h.start[i + 1] - h.start[i]);
            }
            const auto h_alloc = Clock::now();
            s.H.start.put(h.start);
            s.H.terms.reset(h.cols.size(), "H terms");
            stats.alloc += ms_since(h_alloc);
            using Scalar = PackedScalar::Term;
            stream(
                h.start.back(), sizeof(Scalar), stats.pack_h,
                [&](Term3* dst, int base, int, int lo, int hi) {
                    auto* terms = reinterpret_cast<Scalar*>(dst);
                    for (int i = lo; i < hi; ++i)
                        terms[i] = {h.vals[base + i], h.cols[base + i]};
                },
                [&](Term3* src, int base, int count) { copy(s.H.terms.p + base, src, count * sizeof(Scalar)); });
            const auto drain = Clock::now();
            check(cudaStreamSynchronize(s.st), "stream operators");
            stats.drain = ms_since(drain);
        } catch (...) {
            cudaStreamSynchronize(s.st);
            if (staging)
                cudaFreeHost(staging);
            throw;
        }
        const auto release = Clock::now();
        if (staging)
            check(cudaFreeHost(staging), "free stream staging");
        stats.pin += ms_since(release);
        const auto finish = Clock::now();
        if (bins.valid())
            s.f_bins.put(bins.get());
        s.set_widths();
        check(cudaDeviceSynchronize(), "upload");
        stats.bins = ms_since(finish);
        s.memory_note("after upload");
        return stats;
    }

    void Solver::check_streamed(const RelationView& b, const RelationView& g, const ScalarView& h) const {
        const Impl& s = *impl_;
        const auto gs = [&](int i) { return g.rows ? g.start[i] : 0; };
        const auto size = b.start.back() + gs(s.n);
        if (size != s.f_nnz || b.start.back() != s.b_nnz || h.start.back() != s.H.nnz)
            throw std::runtime_error("cuda solve: streamed operator sizes differ");
        // Bounded readback, including the int32 offsets actually consumed by the loop.
        auto verify = [](const char* name, const void* src, std::size_t count, auto reference) {
            using T = decltype(reference(std::size_t{}));
            std::vector<T> buf(std::min(count, std::size_t{65536}));
            for (std::size_t base = 0; base < count; base += buf.size()) {
                const auto take = std::min(buf.size(), count - base);
                check(
                    cudaMemcpy(buf.data(), static_cast<const T*>(src) + base, take * sizeof(T), cudaMemcpyDeviceToHost),
                    "stream readback");
                for (std::size_t j = 0; j < take; ++j) {
                    const T expected = reference(base + j);
                    if (std::memcmp(&buf[j], &expected, sizeof(T)) != 0)
                        throw std::runtime_error(std::string("cuda solve: streamed ") + name + " differs at " +
                                                 std::to_string(base + j));
                }
            }
        };
        verify("F starts", s.f_start.p, b.start.size(), [&](int i) { return static_cast<int>(b.start[i] + gs(i)); });
        verify("B ends", s.b_end.p, s.n, [&](int i) { return static_cast<int>(b.start[i + 1] + gs(i)); });
        int row = 0;
        verify("F", s.f_terms.p, size, [&](std::int64_t j) {
            while (j >= b.start[row + 1] + gs(row + 1))
                ++row;
            const bool block = j < b.start[row + 1] + gs(row);
            const auto& view = block ? b : g;
            const auto k = j - (block ? gs(row) : b.start[row + 1]);
            return Term3{view.vals[3 * k], view.vals[3 * k + 1], view.vals[3 * k + 2], view.cols[k]};
        });
        verify("H starts", s.H.start.p, h.start.size(), [&](int i) { return h.start[i]; });
        verify("H", s.H.terms.p, h.cols.size(), [&](int i) { return PackedScalar::Term{h.vals[i], h.cols[i]}; });
        std::printf("GPU_UPLOAD_CHECK F=%lld H=%lld same bits\n", s.f_nnz, s.H.nnz);
    }

    void Solver::upload_coarse(const HostCoarse& c, double* ms) {
        const auto t = std::chrono::steady_clock::now();
        Impl& s = *impl_;
        const bool reuse_rows = c.rt.start.empty();
        const int nc = reuse_rows ? s.nc : c.rt.rows;
        if (!reuse_rows) {
            if (nc < 0 || (nc > 0 && (c.rt.start.size() < static_cast<std::size_t>(nc) + 1 ||
                                      c.group_start.size() < static_cast<std::size_t>(nc) + 1))) {
                throw std::invalid_argument("cuda solve: coarse level shapes");
            }
            s.nc = nc;
            s.rt_nnz = nc > 0 ? c.rt.start[static_cast<std::size_t>(nc)] : 0;
            {
                const auto rs = starts32(c.rt, "RT");
                std::vector<Term3> terms(static_cast<std::size_t>(s.rt_nnz));
                for (std::size_t a = 0; a < terms.size(); ++a)
                    terms[a] = Term3{c.rt.vals[3 * a], c.rt.vals[3 * a + 1], c.rt.vals[3 * a + 2], c.rt.cols[a]};
                s.rt_start.put(rs);
                s.rt_bins.clear();
                if (!s.exact && env_int("BOLT_GPU_BINS", 1))
                    s.rt_bins.build(rs, 12, env_int("BOLT_GPU_RTSEG", 256));
                s.rt_terms.reset(terms.size());
                if (!terms.empty())
                    check(cudaMemcpy(s.rt_terms.p, terms.data(), terms.size() * sizeof(Term3), cudaMemcpyHostToDevice),
                          "RT");
            }
            s.rt_w = lanes_for(s.rt_nnz, std::max(nc, 1));
            s.group_start.put(c.group_start);
            s.group_members.put(c.group_members);
        }
        s.share.put(c.share);
        s.use_trsv = env_on("BOLT_GPU_TRSV");
        s.coarse_on_device = nc > 0 && !c.lu[0].empty();
        if (s.exact) {
            s.coarse_on_device = false;
            for (int ch = 0; ch < 3; ++ch) {
                s.factors[ch] = c.lu[ch];
                s.permutation[ch] = c.perm[ch];
                if (!s.factors[ch].empty() &&
                    (s.factors[ch].size() != size_t(nc) * nc || s.permutation[ch].size() != size_t(nc)))
                    throw std::invalid_argument("cuda solve: exact coarse shapes");
            }
        }
        if (s.coarse_on_device) {
            const std::size_t nn = static_cast<std::size_t>(nc) * nc;
            for (int ch = 0; ch < 3; ++ch) {
                if (c.lu[ch].size() != nn || c.perm[ch].size() != static_cast<std::size_t>(nc))
                    throw std::invalid_argument("cuda solve: coarse factors shapes");
            }
            // The inverse by k_lu_inverse (8 right-hand sides a block in shared memory); cuBLAS only for
            // BOLT_GPU_TRSV or an nc too large for shared memory.
            const int R = std::min(8, 12288 / std::max(nc, 1));
            const bool own = !s.use_trsv && R >= 1;
            if (!own) {
                if (!s.blas)
                    check_blas(cublasCreate(&s.blas), "cublasCreate");
                check_blas(cublasSetStream(s.blas, s.st), "cublasSetStream");
                for (int ch = 0; ch < 3; ++ch) {
                    s.lu[ch].put(c.lu[ch]);
                    s.perm[ch].put(c.perm[ch]);
                }
            }
            if (own) {
                s.cinv.reset(3 * nn, "coarse inverse");
                std::vector<float> lt(3 * nn);
                std::vector<int> pm(3 * static_cast<std::size_t>(nc));
                for (int ch = 0; ch < 3; ++ch) {
                    const float* lu = c.lu[ch].data();
                    float* o = lt.data() + ch * nn;
                    for (int i = 0; i < nc; ++i)
                        for (int k = 0; k < nc; ++k)
                            o[static_cast<std::size_t>(k) * nc + i] = lu[static_cast<std::size_t>(i) * nc + k];
                    std::copy(c.perm[ch].begin(), c.perm[ch].end(), pm.begin() + static_cast<std::size_t>(ch) * nc);
                }
                Buf<float> lt_dev;
                Buf<int> perm_dev;
                lt_dev.put(lt);
                perm_dev.put(pm);
                const dim3 grid((nc + R - 1) / R, 3);
                const std::size_t shared = static_cast<std::size_t>(R) * nc * sizeof(float);
                k_lu_inverse<<<grid, THREADS, shared, s.st>>>(nc, R, lt_dev.p, perm_dev.p, s.cinv.p);
                check_launch("lu inverse");
                check(cudaStreamSynchronize(s.st), "lu inverse");
            } else if (!s.use_trsv) {
                // X = U^-1 L^-1 P (column-major), from the permutation's columns, then transposed to
                // row-major for the gemv.
                s.cinv.reset(3 * nn, "coarse inverse");
                Buf<float> work;
                work.reset(nn);
                std::vector<float> pm(nn);
                const float one = 1.f, zero = 0.f;
                for (int ch = 0; ch < 3; ++ch) {
                    std::fill(pm.begin(), pm.end(), 0.f);
                    // (P r)[k] = r[perm[k]]: column-major P[k + perm[k] nc] = 1.
                    for (int k = 0; k < nc; ++k)
                        pm[static_cast<std::size_t>(k) + static_cast<std::size_t>(c.perm[ch][k]) * nc] = 1.f;
                    check(cudaMemcpyAsync(work.p, pm.data(), nn * sizeof(float), cudaMemcpyHostToDevice, s.st), "P");
                    check_blas(cublasStrsm(s.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                           CUBLAS_DIAG_UNIT, nc, nc, &one, s.lu[ch].p, nc, work.p, nc),
                               "trsm L");
                    check_blas(cublasStrsm(s.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                                           CUBLAS_DIAG_NON_UNIT, nc, nc, &one, s.lu[ch].p, nc, work.p, nc),
                               "trsm U");
                    check_blas(cublasSgeam(s.blas, CUBLAS_OP_T, CUBLAS_OP_N, nc, nc, &one, work.p, nc, &zero, work.p,
                                           nc, s.cinv.p + ch * nn, nc),
                               "transpose");
                    check(cudaStreamSynchronize(s.st), "coarse inverse");  // pm is reused
                }
                for (int ch = 0; ch < 3; ++ch) {
                    s.lu[ch].release();
                    s.perm[ch].release();
                }
            }
        }
        s.r.reset(static_cast<std::size_t>(nc));
        s.e.reset(3 * static_cast<std::size_t>(nc));
        s.r_host.assign(4 * static_cast<std::size_t>(nc), 0.f);
        s.e_host.assign(3 * static_cast<std::size_t>(nc), 0.f);
        check(cudaDeviceSynchronize(), "upload coarse");
        if (ms)
            *ms = ms_since(t);
        if (s.verbose) {
            std::fprintf(stderr, "GPU_COARSE nc=%d RT_nnz=%lld lanes=%d device_solve=%s\n", nc, s.rt_nnz, s.rt_w,
                         !s.coarse_on_device ? "host"
                         : s.use_trsv        ? "trsv"
                                             : "inverse");
            s.memory_note("after coarse");
        }
    }

    void Solver::upload_basis(const HostBasis& p, double* ms) {
        const auto t = std::chrono::steady_clock::now();
        Impl& s = *impl_;
        s.m = static_cast<int>(p.representative.size());
        if (p.member_start.size() != static_cast<std::size_t>(s.m) + 1 || p.ph.rows != s.m)
            throw std::invalid_argument("cuda solve: basis shapes");
        s.rep.put(p.representative);
        s.member_start.put(p.member_start);
        s.members.put(p.members);
        {
            const auto starts = starts32(p.ph, "PH");
            s.PH.put(PackedScalar(starts, p.ph.cols, p.ph.vals));
        }
        const long long per_row = s.m ? (static_cast<long long>(p.members.size()) + s.PH.nnz) : 0;
        s.ph_w = lanes_for(per_row, std::max(s.m, 1));
        s.xr0.reset(static_cast<std::size_t>(s.m));
        s.xr1.reset(static_cast<std::size_t>(s.m));
        // F R when it saves enough (BOLT_GPU_NOFR=1: always the lift and F).
        s.fr_on = false;
        s.fr_start.release();
        s.fr_terms.release();
        s.fr_bins.clear();
        if (!s.exact && !env_on("BOLT_GPU_NOFR") && !s.half && s.m > 0 && s.n > 0 && s.f_nnz > 0) {
            Buf<int> inv, count;
            inv.reset(static_cast<std::size_t>(s.n));
            count.reset(static_cast<std::size_t>(s.n) + 1);
            check(cudaMemsetAsync(inv.p, 0xff, inv.n * sizeof(int), s.st), "inv");
            check(cudaMemsetAsync(count.p, 0, count.n * sizeof(int), s.st), "count");
            k_inverse_rep<<<(s.m + THREADS - 1) / THREADS, THREADS, 0, s.st>>>(s.m, s.rep.p, inv.p);
            const int blocks =
                static_cast<int>(std::min<long long>((static_cast<long long>(s.n) * 32 + THREADS - 1) / THREADS, 8192));
            k_fr_count<<<blocks, THREADS, 0, s.st>>>(s.n, s.f_start.p, s.f_terms.p, inv.p, count.p);
            check_launch("fr count");
            s.fr_start.reset(static_cast<std::size_t>(s.n) + 1);
            std::size_t temp = 0;
            check(cub::DeviceScan::ExclusiveSum(nullptr, temp, count.p, s.fr_start.p, s.n + 1, s.st), "scan size");
            Buf<unsigned char> work;
            work.reset(std::max<std::size_t>(temp, 1));
            check(cub::DeviceScan::ExclusiveSum(work.p, temp, count.p, s.fr_start.p, s.n + 1, s.st), "scan");
            int total = 0;
            check(cudaMemcpyAsync(&total, s.fr_start.p + s.n, sizeof(int), cudaMemcpyDeviceToHost, s.st), "fr nnz");
            check(cudaStreamSynchronize(s.st), "fr nnz");
            s.fr_nnz = total;
            if (static_cast<double>(total) < 0.75 * static_cast<double>(s.f_nnz)) {
                s.fr_terms.reset(static_cast<std::size_t>(total), "FR terms");
                k_fr_fill<<<blocks, THREADS, 0, s.st>>>(s.n, s.f_start.p, s.f_terms.p, inv.p, s.fr_start.p,
                                                        s.fr_terms.p);
                check_launch("fr fill");
                s.fr_w = lanes_for(total, s.n);
                s.fr_on = true;
                if (env_int("BOLT_GPU_BINS", 1)) {
                    std::vector<int> frs(static_cast<std::size_t>(s.n) + 1);
                    check(cudaMemcpy(frs.data(), s.fr_start.p, frs.size() * sizeof(int), cudaMemcpyDeviceToHost),
                          "FR starts");
                    s.fr_bins.build(frs, env_int("BOLT_GPU_SHORT", 12), env_int("BOLT_GPU_SEG", 1024));
                }
            } else {
                s.fr_start.release();
            }
        }
        check(cudaDeviceSynchronize(), "upload basis");
        if (ms)
            *ms = ms_since(t);
        if (s.verbose) {
            std::fprintf(stderr,
                         "GPU_BASIS m=%d members=%zu PH_nnz=%lld PH_max_row=%d lanes=%d FR_nnz=%lld (of %lld) FR=%d\n",
                         s.m, p.members.size(), s.PH.nnz, s.PH.max_row, s.ph_w, s.fr_nnz, s.f_nnz, s.fr_on ? 1 : 0);
            s.memory_note("after basis");
        }
    }

    namespace {
        __device__ unsigned invalid_rgb(float x, float y, float z) {
            return (!isfinite(x) || !isfinite(y) || !isfinite(z)) ? 2u : unsigned(x < 0 || y < 0 || z < 0);
        }

        // Match correction.cpp: public u excludes IN values. Those internal
        // transfers enter in_field after H*u + laid, in that order.
        template <bool Fuse>
        __global__ void test_field(int n, int entries, const char* sides, const float4* raw, float4* xu,
                                   const float4* laid, unsigned* decision, const int* start,
                                   const PackedScalar::Term* terms, bool save, const unsigned* previous = nullptr) {
            // Each launch sees only a completed prior vote. Never read a flag
            // concurrently with the ballots that are accumulating into it.
            if (previous && *previous) {
                if (!blockIdx.x && !threadIdx.x)
                    *decision = *previous;
                return;
            }
            unsigned status = 0;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const bool internal = i < entries && sides[i] == 0;
                const auto u = raw[i], l = laid[i];
                float4 h{};
                if constexpr (Fuse) {
                    if (i < entries) {
                        for (int k = start[i]; k < start[i + 1]; ++k) {
                            auto t = terms[k];
                            auto v = raw[t.col];
                            h.x = __fadd_rn(h.x, __fmul_rn(t.w, v.x));
                            h.y = __fadd_rn(h.y, __fmul_rn(t.w, v.y));
                            h.z = __fadd_rn(h.z, __fmul_rn(t.w, v.z));
                        }
                    }
                    if (save)
                        xu[i] = h;
                } else
                    h = xu[i];
                if (!internal)
                    status |= invalid_rgb(u.x, u.y, u.z);
                status |= invalid_rgb(h.x, h.y, h.z);
                status |= invalid_rgb((h.x + l.x) + (internal ? u.x : 0.f), (h.y + l.y) + (internal ? u.y : 0.f),
                                      (h.z + l.z) + (internal ? u.z : 0.f));
            }
            const unsigned negative = __ballot_sync(0xffffffffu, status & 1u);
            const unsigned nonfinite = __ballot_sync(0xffffffffu, status & 2u);
            if ((threadIdx.x & 31) == 0 && (negative || nonfinite))
                atomicOr(decision, unsigned(negative != 0) | (unsigned(nonfinite != 0) << 1));
        }

        __global__ void publish_trial(int n, const unsigned* decision, const float4* trial, float4* published) {
            if (*decision)
                return;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
                published[i] = trial[i];
        }

        __global__ void reject_field(int n, const unsigned* decision, const float4* prior, float4* trial,
                                     const float4* original, float4* adjusted) {
            if (!*decision)
                return;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                trial[i] = prior[i];
                adjusted[i] = original[i];
            }
        }

        __global__ void add_deposit(int n, int entries, const float4* laid, const float3* change, float4* corrected) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                const auto a = laid[i];
                const float3 d = i < entries ? change[i] : make_float3(0, 0, 0);
                corrected[i] = make_float4(a.x + d.x, a.y + d.y, a.z + d.z, 0);
            }
        }
    }  // namespace

#include "stage_moments.cuh"

    // Null inputs explicitly select the retained lamp on a fixed binding.
    // Changes to either input require resubmitting both arrays.
    void Solver::bind_moments(const MomentPlan& p) {
        auto& s = *impl_;
        if (p.scale.size() != size_t(s.n))
            throw std::logic_error("wrong moment binding");
        s.elements.put(p.elements);
        s.fit.put(p.fit);
        s.moments.put(p.terms);
        s.responses.put(p.responses);
        s.moment_start.put(p.start);
        s.response_start.put(p.response_start);
        s.moment_scale.put(p.scale);
        s.gradients.reset(p.elements.size());
        s.products.reset(p.start.size() - 1);
        s.corrected.reset(s.n);
    }

    float Solver::field(const float* source, const float* laid, int rounds, int correction_rounds, bool warm,
                        const Deposit& deposit, const std::vector<char>& sides, const resident::LoopLayout* layout,
                        CUevent_st* first_application, CUevent_st* first_rhs) {
        auto& s = *impl_;
        if (!s.n || s.exact || rounds < 1 || correction_rounds < 0 || (correction_rounds && !deposit))
            throw std::invalid_argument("invalid resident field solve");
        const int requested = env_int("BOLT_GPU_ROUND_PACK", 0);
        const int mode = s.packed.fit(requested);
        if ((mode & ~s.packed.available) || (mode & 3) == 3 || ((mode & 8) && !(mode & 4)) ||
            (mode && (s.half || !s.f_bins.on)))
            throw std::invalid_argument("resident pack mode not available");
        s.packed.mode = mode;
        if (s.packed.available) {
            const auto bytes = s.f_nnz * (mode & 2 ? 8 : mode & 1 ? 10 : 16) + s.H.nnz * (mode & 4 ? 4 : 8);
            std::printf("ROUND_PACK mode=%d term_bytes=%lld\n", mode, static_cast<long long>(bytes));
        }
        s.source.reset(s.n);
        s.laid.reset(s.n);
        s.base_rhs.reset(s.n);
        const bool parallel = correction_rounds && env_on("BOLT_CORRECTION_STREAM");
        const bool trace = correction_rounds && env_on("BOLT_CORRECTION_TRACE");
        const bool plain = s.plain_stop > 0.f;
        const bool early = correction_rounds && !env_on("BOLT_CORRECTION_FULL") && !plain;
        if (early && env_on("BOLT_FIELD_PROBE"))
            throw std::invalid_argument("first-trial snapshot requires BOLT_CORRECTION_FULL=1");
        if (parallel) {
            if (!s.correction_stream)
                check(cudaStreamCreateWithFlags(&s.correction_stream, cudaStreamNonBlocking), "correction stream");
            s.alternate.reset(s.n);
        }
        if (trace || early) {
            s.round_votes.reset(correction_rounds);
            check(cudaMemsetAsync(s.round_votes.p, 0, correction_rounds * sizeof(unsigned), s.st), "clear round votes");
        }
        s.field_trial = correction_rounds != 0;
        s.rejected = false;
        if (correction_rounds) {
            s.previous.reset(s.n);
            if (sides.size() < size_t(s.H.rows))
                throw std::invalid_argument("missing IN/OUT tags");
            if (s.field_sides.n != size_t(s.H.rows)) {
                s.field_sides.reset(s.H.rows);
                check(cudaMemcpyAsync(s.field_sides.p, sides.data(), s.H.rows, cudaMemcpyHostToDevice, s.st),
                      "entry tags");
            }
        }
        if (!s.split) {
            check(cudaEventCreate(&s.split), "field split");
            check(cudaEventCreate(&s.finish), "field finish");
        }
        if (source && laid) {
            s.put_vector(source, s.source.p);
            s.put_vector(laid, s.laid.p);
            if (first_rhs)
                check(cudaEventRecord(first_rhs, s.st), "time first RHS application");
            s.fb(Gate{}, s.laid.p, s.source.p, s.base_rhs.p, nullptr, nullptr, false);
        } else if (source || laid || !s.has_previous) {
            throw std::invalid_argument("resident lamp inputs unavailable");
        }
        int plain_rounds_made = 0;
        float4* current = warm && s.has_previous ? s.warm_iterate : s.base_rhs.p;
        const bool fuse = env_on("BOLT_CORRECTION_FUSE");
        const bool save_xu = env_on("BOLT_FIELD_PROBE");
        auto assess = [&](unsigned* decision, const unsigned* previous = nullptr) {
            if (early || fuse) {
                test_field<true><<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.field_sides.p, current, s.x.p,
                                                                        s.d.p, decision, s.H.start.p, s.H.terms.p,
                                                                        save_xu, previous);
                return;
            }
            ordered_rows<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.H.start.p, s.H.terms.p, nullptr,
                                                                nullptr, nullptr, current, s.x.p, true, false);
            test_field<false><<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.field_sides.p, current, s.x.p,
                                                                     s.d.p, decision, nullptr, nullptr, false);
        };
        auto advance = [&](int steps, const float4* rhs, bool trial = false) {
            for (int i = 0; i < steps; ++i) {
                auto* next = current == s.u0.p ? s.u1.p : s.u0.p;
                // Do not overwrite the uncorrected vector during speculative publication.
                if (trial && parallel) {
                    auto* scratch = s.warm_iterate == s.u0.p ? s.u1.p : s.u0.p;
                    next = current == scratch ? s.alternate.p : scratch;
                }
                const unsigned* previous = trial && early && i ? s.round_votes.p + i - 1 : nullptr;
                Gate gate{reinterpret_cast<const int*>(previous), nullptr};
                s.xu(gate, current, s.x.p);
                s.fb(gate, s.x.p, rhs, next, nullptr, nullptr, false);
                current = next;
                if (trial && (early || trace))
                    assess(s.round_votes.p + i, previous);
            }
        };
        // Plain rounds as the CPU makes them (solve.cpp): u' = F (u + H u) + rhs from `start`, until the change of the worst
        // channel is at most the stop or the rounds run out; no packed operands, no sweeps, no fixed count. The result
        // is in u0 or u1, by the parity of the rounds made.
        auto plain_rounds = [&](const float4* start, const float4* rhs) -> float4* {
            if (start != s.u0.p)
                check(cudaMemcpyAsync(s.u0.p, start, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st), "plain start");
            s.begin_loop();
            const auto one_round = [&](float4* uin, float4* uout) {
                s.xu(s.gate_done(), uin, s.x.p);
                s.fb(s.gate_done(), s.x.p, rhs, uout, uin, nullptr, true);
                k_judge_standard<<<1, 1, 0, s.st>>>(s.ctl, s.plain_stop, s.plain_max, 0, false);
                check_launch("judge");
            };
            s.run(
                [&] {
                    one_round(s.u0.p, s.u1.p);
                    one_round(s.u1.p, s.u0.p);
                },
                s.plain_max);
            LoopStats stats;
            s.end_loop(stats);
            if (stats.status)
                throw std::runtime_error("faithful field: not converged in " + std::to_string(stats.rounds) +
                                         " rounds (the last round changed it by " + std::to_string(stats.last_change) + ")");
            plain_rounds_made += stats.rounds;
            return (stats.rounds & 1) ? s.u1.p : s.u0.p;
        };
        if (layout) {
            if (requested != 6)
                throw std::invalid_argument("colour sweeps require pack6");
            if (s.mixed_b) {
                const MixedGroupView groups[] = {s.mixed_b->mixed_groups(1), s.mixed_b->mixed_groups(2)};
                s.coloured.run<true>(s.st, *layout, s.n, s.f_start.p, s.H.start.p, s.packed,
                                     reinterpret_cast<const float2*>(s.H.terms.p), s.base_rhs.p, s.x.p, s.u0.p,
                                     first_application, s.mixed_b->mixed_rows(), groups);
            } else {
                s.coloured.run<false>(s.st, *layout, s.n, s.f_start.p, s.H.start.p, s.packed,
                                      reinterpret_cast<const float2*>(s.H.terms.p), s.base_rhs.p, s.x.p, s.u0.p,
                                      first_application);
            }
            current = s.u0.p;
        } else {
            if (first_application)
                check(cudaEventRecord(first_application, s.st), "time first field application");
            if (plain) {
                if (layout)
                    throw std::invalid_argument("faithful field: no colour loop");
                current = plain_rounds(current, s.base_rhs.p);
                std::printf("FIELD_PLAIN rounds=%d stop=%g\n", plain_rounds_made, s.plain_stop);
            } else
                advance(rounds, s.base_rhs.p);
        }
        s.has_previous = true;
        s.warm_iterate = current;
        // BOLT_CORRECTION_TIMES: GPU time of each correction phase (serial stream only).
        const bool timed = correction_rounds && !parallel && env_on("BOLT_CORRECTION_TIMES");
        std::vector<std::pair<const char*, cudaEvent_t>> marks;
        auto mark = [&](const char* name) {
            if (!timed)
                return;
            cudaEvent_t e;
            check(cudaEventCreate(&e), "phase event");
            check(cudaEventRecord(e, s.st), "phase mark");
            marks.emplace_back(name, e);
        };
        mark("start");
        // Up to plain_order corrections, one after the other as the CPU makes them: each from the field the last one
        // left, kept or refused by itself, the first refusal ending them. With the fixed counts there is one.
        const int trials = correction_rounds && plain ? s.plain_order : 1;
        if (trials > 1 && parallel)
            throw std::invalid_argument("faithful field: one correction at a time");
        if (trials > 1 && s.laid.n)
            s.accepted_laid.reset(s.n);
        bool first_refused = false;
        for (int trial_k = 0; correction_rounds && trial_k < trials; ++trial_k) {
            if (trials > 1 && trial_k == 0)
                check(cudaMemcpyAsync(s.accepted_laid.p, s.laid.p, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                      "keep laid");
            // Both streams read the immutable final iterate. The existing
            // solver helpers dispatch to st, so restore it even on failure.
            struct Restore {
                cudaStream_t& slot;
                cudaStream_t original;
                ~Restore() { slot = original; }
            } restore{s.st, s.st};
            if (parallel)
                check(cudaEventRecord(s.split, s.st), "uncorrected ready");
            check(cudaMemcpyAsync(s.previous.p, current, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                  "keep previous iterate");
            if (parallel) {
                check(cudaEventRecord(s.ev[0], s.st), "published prior");
                s.st = s.correction_stream;
                check(cudaStreamWaitEvent(s.st, s.split), "wait for iterate");
            } else {
                s.warm_iterate = s.previous.p;
                check(cudaEventRecord(s.split, s.st), "field boundary");
            }
            mark("keep_previous");
            const int pack = s.packed.fit(env_int("BOLT_CORRECTION_PACK", requested));
            if ((pack & ~s.packed.available) || (pack & 3) == 3 || ((pack & 8) && !(pack & 4)) ||
                (pack && (s.half || !s.f_bins.on)))
                throw std::invalid_argument("unavailable correction pack");
            s.packed.mode = pack;
            const auto landing = parallel && fuse ? restore.original : s.st;
            const auto* change = static_cast<const float3*>(deposit(current, landing, s.H.rows));
            add_deposit<<<vec_blocks(s.n), THREADS, 0, landing>>>(s.n, s.H.rows, s.laid.p, change, s.d.p);
            check_launch("apply resident deposit");
            mark("deposit");
            if (parallel && fuse)
                check(cudaEventRecord(s.ev[0], landing), "deposit ready");
            auto* trial_source = s.source.p;
            if (s.elements.n) {
                ordered_rows<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.H.rows, s.H.start.p, s.H.terms.p, nullptr,
                                                                    nullptr, nullptr, current, s.x.p, true, false);
                limited_gradients<<<vec_blocks(s.elements.n), THREADS, 0, s.st>>>(
                    s.elements.n, s.H.rows, s.elements.p, s.fit.p, current, s.x.p, s.laid.p, s.gradients.p);
                moment_products<<<vec_blocks(s.products.n), THREADS, 0, s.st>>>(
                    s.products.n, s.moment_start.p, s.moments.p, s.elements.p, s.gradients.p, s.products.p);
                corrected_source<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.response_start.p, s.responses.p,
                                                                        s.moment_scale.p, s.moment_scale.n,
                                                                        s.products.p, s.source.p, s.corrected.p);
                check_launch("cell correction products");
                trial_source = s.corrected.p;
            }
            mark("moments");
            if (parallel && fuse)
                check(cudaStreamWaitEvent(s.st, s.ev[0]), "wait for deposit");
            s.fb(Gate{}, s.d.p, trial_source, s.b.p, nullptr, nullptr, false);
            mark("rhs_fb");
            if (plain)
                current = plain_rounds(current, s.b.p);
            else
                advance(correction_rounds, s.b.p, true);
            mark("rounds");
            auto* decision = &s.ctl->acc.pad;
            check(cudaMemsetAsync(decision, 0, sizeof(unsigned), s.st), "clear correction vote");
            if (trace || early)
                check(cudaMemcpyAsync(decision, s.round_votes.p + correction_rounds - 1, sizeof(unsigned),
                                      cudaMemcpyDeviceToDevice, s.st),
                      "last vote");
            else
                assess(decision);
            const auto* probe = std::getenv("BOLT_FIELD_PROBE");
            if (probe && std::strcmp(probe, "1") == 0 && !s.trial_raw.n) {
                s.trial_raw.reset(s.n);
                s.trial_laid.reset(s.n);
                check(cudaMemcpyAsync(s.trial_raw.p, current, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                      "trial field");
                check(cudaMemcpyAsync(s.trial_laid.p, s.d.p, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                      "trial laid");
            }
            if (parallel) {
                check(cudaStreamWaitEvent(s.st, s.ev[0]), "prior published");
                publish_trial<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, decision, current, s.previous.p);
                current = s.previous.p;
                check(cudaEventRecord(s.ev[1], s.st), "decision ready");
                check(cudaStreamWaitEvent(restore.original, s.ev[1]), "join correction");
            } else {
                reject_field<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, decision, s.previous.p, current,
                                                                    trials > 1 ? s.accepted_laid.p : s.laid.p, s.d.p);
            }
            check_launch("validate corrected field");
            mark("decide");
            if (trials > 1) {
                unsigned vote = 0;
                check(cudaMemcpyAsync(&vote, decision, sizeof(unsigned), cudaMemcpyDeviceToHost, s.st), "read vote");
                check(cudaStreamSynchronize(s.st), "read vote");
                if (vote & 2u)
                    throw std::runtime_error("nonfinite resident field");
                if (vote & 1u) {
                    first_refused = trial_k == 0;
                    break;
                }
                check(cudaMemcpyAsync(s.accepted_laid.p, s.d.p, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                      "keep adjusted laid");
            }
        }
        if (trials > 1) {
            // The decision the host reads is that of the first correction: refused, the laid light stands.
            const unsigned word = first_refused ? 1u : 0u;
            check(cudaMemcpyAsync(&s.ctl->acc.pad, &word, sizeof(unsigned), cudaMemcpyHostToDevice, s.st), "decision");
            check(cudaStreamSynchronize(s.st), "decision");
        }
        s.packed.mode = 0;
        s.field_result = current;
        check(cudaEventRecord(s.finish, s.st), "field end");
        check(cudaEventSynchronize(s.finish), "field ready");
        if (marks.size() > 1) {
            std::printf("CORRECTION_PHASES");
            for (size_t i = 1; i < marks.size(); ++i) {
                float ms = 0;
                check(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second), "phase time");
                std::printf(" %s=%.4f", marks[i].first, ms);
            }
            std::puts("");
            for (auto& m : marks)
                cudaEventDestroy(m.second);
        }
        if (!correction_rounds)
            return 0.f;
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, s.split, s.finish), "correction interval");
        return elapsed;
    }

    double Solver::field_drift(bool save_reference) {
        auto& s = *impl_;
        if (!s.field_result)
            throw std::logic_error("no resident field");
        if (s.field_trial && s.round_votes.n && env_on("BOLT_CORRECTION_TRACE")) {
            std::vector<unsigned> votes(s.round_votes.n);
            check(cudaMemcpy(votes.data(), s.round_votes.p, votes.size() * sizeof(unsigned), cudaMemcpyDeviceToHost),
                  "round decisions");
            std::printf("FIELD_VOTES");
            for (unsigned v : votes)
                std::printf(" %u", v);
            std::puts("");
        }
        if (save_reference) {
            s.reference.reset(s.n);
            check(cudaMemcpyAsync(s.reference.p, s.field_result, s.n * sizeof(float4), cudaMemcpyDeviceToDevice, s.st),
                  "save cold reference");
        }
        if (s.reference.n != size_t(s.n))
            throw std::logic_error("missing cold reference");
        // Preserve the correction vote in the spare word until the diagnostic read.
        check(cudaMemsetAsync(&s.ctl->acc, 0, sizeof(Acc) - sizeof(unsigned), s.st), "clear drift");
        k_field_drift<<<vec_blocks(s.n), THREADS, 0, s.st>>>(s.n, s.field_result, s.reference.p, &s.ctl->acc);
        check_launch("field drift");
        auto& acc = s.ctl_host->acc;
        check(cudaMemcpyAsync(&acc, &s.ctl->acc, sizeof(Acc), cudaMemcpyDeviceToHost, s.st), "read drift");
        check(cudaStreamSynchronize(s.st), "field diagnostics");
        if (acc.nonfinite || (s.field_trial && (acc.pad & 2u)))
            throw std::runtime_error("nonfinite resident field");
        s.rejected = s.field_trial && (acc.pad & 1u);
        return std::sqrt(acc.s[0] / (acc.s[1] ? acc.s[1] : 1));
    }

    bool Solver::rejected_correction() const {
        return impl_->rejected;
    }

    std::size_t Solver::peak_buffer_bytes() {
        return g_peak_bytes.load();
    }

    void Solver::set_faithful(float stop, int max_rounds, int order) {
        auto& s = *impl_;
        if (stop < 0 || (stop > 0 && max_rounds < 1) || order < 1 || order > 8)
            throw std::invalid_argument("invalid faithful field solve");
        s.plain_stop = stop;
        s.plain_max = max_rounds;
        s.plain_order = order;
    }

    void Solver::read_trial(float* initial, float* source, float* raw, float* xu, float* adjusted) {
        auto& s = *impl_;
        if (!s.trial_raw.n)
            throw std::logic_error("missing first trial");
        s.get_vector(s.warm_iterate, initial);
        s.get_vector(s.elements.n ? s.corrected.p : s.source.p, source);
        s.get_vector(s.trial_raw.p, raw);
        s.get_vector(s.x.p, xu);
        s.get_vector(s.trial_laid.p, adjusted);
    }

    void Solver::read_field(float* result, float* corrected_laid) {
        auto& s = *impl_;
        if (!s.field_result)
            throw std::logic_error("no resident field");
        s.get_vector(s.field_result, result);
        if (corrected_laid)
            s.get_vector(s.rejected ? s.laid.p : s.d.p, corrected_laid);
    }

    void Solver::standard(const float* b, const float* initial, float stop, int max_rounds, bool coarse,
                          CoarseSolve coarse_solve, void* context, float* u_out, LoopStats* stats, int fine_rounds) {
        Impl& s = *impl_;
        LoopStats st;
        auto t = std::chrono::steady_clock::now();
        s.put_vector(b, s.b.p);
        if (initial) {
            s.put_vector(initial, s.u0.p);
        } else if (s.n) {
            check(cudaMemcpyAsync(s.u0.p, s.b.p, static_cast<std::size_t>(s.n) * sizeof(float4),
                                  cudaMemcpyDeviceToDevice, s.st),
                  "initial");
        }
        if (fine_rounds) {
            // The stream orders the entire chain. Only the final residual is
            // observed, and ping-pong parity is known without reading ctl.
            if (fine_rounds < 1 || fine_rounds > max_rounds || coarse || s.exact)
                throw std::invalid_argument("incompatible fixed fine iteration");
            s.begin_loop();
            float4* in = s.u0.p;
            float4* out = s.u1.p;
            for (int i = 0; i < fine_rounds; ++i) {
                const bool last = i + 1 == fine_rounds;
                s.xu(Gate{}, in, s.x.p);
                s.fb(Gate{}, s.x.p, s.b.p, out, last ? in : nullptr, nullptr, last);
                std::swap(in, out);
            }
            k_finish_fine<<<1, 1, 0, s.st>>>(s.ctl, fine_rounds);
            check_launch("finish fine");
            check(cudaMemcpyAsync(s.ctl_host, s.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, s.st), "final residual");
            s.get_vector(in, u_out);
            if (!s.n)
                check(cudaStreamSynchronize(s.st), "empty fixed solve");
            st.applications = st.rounds = fine_rounds;
            st.status = s.ctl_host->status;
            st.failed_round = s.ctl_host->failed_round;
            st.last_change = s.ctl_host->last_change;
            st.ms_loop = ms_since(t);
            if (stats)
                *stats = st;
            return;
        }
        check(cudaStreamSynchronize(s.st), "inputs");
        st.ms_upload = ms_since(t);
        t = std::chrono::steady_clock::now();
        const bool with_coarse = coarse && s.nc > 0 && (s.coarse_on_device || coarse_solve || !s.factors[0].empty());
        s.begin_loop();
        if (!with_coarse || s.coarse_on_device) {
            s.run(
                [&] {
                    s.standard_round(s.u0.p, s.u1.p, stop, max_rounds, with_coarse);
                    s.standard_round(s.u1.p, s.u0.p, stop, max_rounds, with_coarse);
                },
                max_rounds);
        } else {
            // A_c solved on the host: a round at a time.
            for (int it = 1;; ++it) {
                float4* uin = (it & 1) ? s.u0.p : s.u1.p;
                float4* uout = (it & 1) ? s.u1.p : s.u0.p;
                s.xu(s.gate_done(), uin, s.x.p);
                s.fb(s.gate_done(), s.x.p, s.b.p, uout, uin, s.d.p, true);
                if (s.exact)
                    k_final_norm<<<1, 96, 0, s.st>>>(s.ctl, s.n, uout, uin, stop, max_rounds);
                k_judge_standard<<<1, 1, 0, s.st>>>(s.ctl, stop, max_rounds, 1, s.exact);
                check_launch("judge");
                check(cudaMemcpyAsync(s.ctl_host, s.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost, s.st), "read ctl");
                check(cudaStreamSynchronize(s.st), "round");
                if (s.ctl_host->done)
                    break;
                if (s.exact) {
                    k_exact_rows<true><<<vec_blocks(32LL * s.nc), THREADS, 0, s.st>>>(
                        Gate{}, s.nc, s.rt_start.p, nullptr, s.rt_terms.p, s.d.p, nullptr, s.r.p, nullptr, nullptr,
                        false, nullptr, nullptr, nullptr, INT32_MAX);
                    check_launch("exact RT");
                } else
                    s.fb_any(s.rt_w, Gate{}, s.nc, s.rt_start.p, nullptr, FullTerms{s.rt_terms.p}, s.d.p, nullptr,
                             s.r.p, nullptr, nullptr, nullptr);
                check(cudaMemcpyAsync(s.r_host.data(), s.r.p, s.r_host.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                      s.st),
                      "coarse r");
                check(cudaStreamSynchronize(s.st), "coarse r");
                for (int ch = 0; ch < 3; ++ch) {
                    float* dst = s.e_host.data() + static_cast<std::size_t>(ch) * s.nc;
                    for (int c = 0; c < s.nc; ++c)
                        dst[c] = s.r_host[4 * static_cast<std::size_t>(c) + ch];
                    if (coarse_solve) {
                        coarse_solve(context, ch, dst, s.nc);
                    } else {
                        // Standalone replay has no host callback. Use its saved row permutation.
                        const int n = s.nc;
                        const auto& lu = s.factors[ch];
                        for (int i = 0; i < n; ++i) {
                            float v = s.r_host[4 * size_t(s.permutation[ch][i]) + ch];
                            for (int j = 0; j < i; ++j) {
                                volatile float term = lu[size_t(i) * n + j] * dst[j];
                                v -= term;
                            }
                            dst[i] = v;
                        }
                        for (int i = n - 1; i >= 0; --i) {
                            float v = dst[i];
                            for (int j = i + 1; j < n; ++j) {
                                volatile float term = lu[size_t(i) * n + j] * dst[j];
                                v -= term;
                            }
                            dst[i] = v / lu[size_t(i) * n + i];
                        }
                    }
                }
                check(cudaMemcpyAsync(s.e.p, s.e_host.data(), s.e_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                                      s.st),
                      "coarse e");
                k_prolong<<<s.nc, THREADS, 0, s.st>>>(Gate{}, s.nc, s.group_start.p, s.group_members.p, s.share.p,
                                                      s.e.p, uout);
                check_launch("prolong");
            }
        }
        s.end_loop(st);
        // Round k wrote u1 when k is odd, u0 when even (round 0: the initial u0).
        s.get_vector((st.rounds & 1) ? s.u1.p : s.u0.p, u_out);
        st.ms_loop = ms_since(t);
        if (stats)
            *stats = st;
    }

    void Solver::compressed(const float* b, const float* initial, float stop, int max_rounds, float* u_out,
                            LoopStats* stats) {
        Impl& s = *impl_;
        LoopStats st;
        auto t = std::chrono::steady_clock::now();
        s.put_vector(b, s.b.p);
        const float4* start = s.b.p;
        if (initial) {
            s.put_vector(initial, s.d.p);
            start = s.d.p;
        }
        if (s.n)
            check(cudaMemsetAsync(s.u1.p, 0, static_cast<std::size_t>(s.n) * sizeof(float4), s.st), "lift");
        check(cudaStreamSynchronize(s.st), "inputs");
        st.ms_upload = ms_since(t);
        t = std::chrono::steady_clock::now();
        s.begin_loop();
        s.project(Gate{}, start, s.xr0.p, nullptr);
        s.run(
            [&] {
                s.compressed_round(s.xr0.p, s.xr1.p, stop, max_rounds);
                s.compressed_round(s.xr1.p, s.xr0.p, stop, max_rounds);
            },
            max_rounds);
        s.end_loop(st);
        if (st.status == 0 && !s.ctl_host->done)
            st.status = 1;
        s.get_vector(s.u0.p, u_out);
        st.ms_loop = ms_since(t);
        if (stats)
            *stats = st;
    }

}  // namespace bolt::cuda
