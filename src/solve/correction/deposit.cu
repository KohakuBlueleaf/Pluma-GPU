#include "deposit.hpp"
#include "bolt/unified/kept_arena.hpp"
#include <cstring>
#include <cstdio>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace bolt {
    namespace deposit {
        void check(cudaError_t e) {
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("GPU deposit: ") + cudaGetErrorString(e));
        }
        // Only the producer thread uses this binding. The plan is
        // handed over after its independent upload and sort have finished.
        thread_local cudaStream_t staging = nullptr;
        struct Upload {
            Upload() {
                const auto* scene = std::getenv("BOLT_KEPT_SCENE");
                const auto* t1 = std::getenv("BOLT_KEPT_T1");
                if (scene && *scene == '1' && t1 && *t1 == '1')
                    check(cudaStreamCreateWithFlags(&staging, cudaStreamNonBlocking));
            }
            ~Upload() {
                if (staging) {
                    cudaStreamDestroy(staging);
                    staging = nullptr;
                }
            }
        };
        template <class T> struct Buffer {
            T* ptr = nullptr;
            Buffer() = default;
            Buffer(const Buffer&) = delete;
            ~Buffer() {
                if (ptr) {
                    if (staging)
                        cudaFreeAsync(ptr, staging);
                    else
                        cudaFree(ptr);
                }
            }
            T* alloc(size_t n, const void* src = nullptr) {
                if (n)
                    check(staging ? cudaMallocAsync(&ptr, n * sizeof(T), staging) : cudaMalloc(&ptr, n * sizeof(T)));
                if (src && n)
                    check(cudaMemcpyAsync(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice, staging));
                return ptr;
            }
        };
        struct Grid {
            int n;
            const Piece* piece;
            const Offset* offset;
            const int* owner;
            const float* mass;
            const float* retained;
            const float4* shift;
            const char* dark;
            __device__ bool active(int o) const { return !retained || retained[o] > 0; }
            __device__ bool use(int o, int q) const { return active(q) && bool(dark[o]) == bool(dark[q]); }
        };
        __global__ void sequence(int n, int* index) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                index[i] = i;
        }
        // Each receiver keeps the exact relative order of its original triplets.
        __global__ void ranges(int n, int count, const int* rows, int* start) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i > n)
                return;
            int a = 0, b = count;
            while (a < b) {
                int m = a + (b - a) / 2;
                if (rows[m] < i)
                    a = m + 1;
                else
                    b = m;
            }
            start[i] = a;
        }
        __global__ void pack(int count, const int* order, const int* col, const float* val, const float4* moment,
                             const float4* shift, int* donor, float4* adjusted) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            int j = order[i], o = col[j];
            float4 m = moment[j];
            if (shift) {
                float4 s = shift[o];
                float v = val[j];
                m.x += v * s.x;
                m.y += v * s.y;
                m.z += v * s.z;
                m.w += v * s.w;
            }
            donor[i] = o;
            adjusted[i] = m;
        }
        __global__ void radiance(Grid g, const float3* flux, float* light) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= g.n)
                return;
            float m = g.mass[i];
            float3 v = flux[i + blockIdx.y * g.n];
            float* p = light + 3 * blockIdx.y * g.n + i;
            p[0] = m > 0 ? v.x / m : 0;
            p[g.n] = m > 0 ? v.y / m : 0;
            p[2 * g.n] = m > 0 ? v.z / m : 0;
        }
        struct Range {
            float here, lo, hi;
            __device__ void widen(float v, bool mirror) {
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
                if (mirror) {
                    float w = here + (here - v);
                    lo = fminf(lo, w);
                    hi = fmaxf(hi, w);
                }
            }
            __device__ float direction(Grid g, int o, const float* L, int k, int K, int step, float h) {
                bool a = k > 0 && g.use(o, o - step), b = k < K - 1 && g.use(o, o + step);
                if (a)
                    widen(L[o - step], !b);
                if (b)
                    widen(L[o + step], !a);
                if (a && b)
                    return (L[o + step] - L[o - step]) / (2 * h);
                if (b)
                    return (L[o + step] - here) / h;
                if (a)
                    return (here - L[o - step]) / h;
                return 0;
            }
            __device__ float limit(float spread) {
                if (!(spread > 0))
                    return 1;
                if (here >= 0)
                    lo = fmaxf(lo, 0);
                float up = hi - here, down = here - lo, s = 1;
                if (up < spread)
                    s = fminf(s, fmaxf(up, 0) / spread);
                if (down < spread)
                    s = fminf(s, fmaxf(down, 0) / spread);
                return s;
            }
        };
        // Same support, direction differences and common RGB limiter as second_order.cpp.
        // Neighbour spans have no degree cap. Each thread owns one donor of one fit.
        __global__ void fit(Grid g, const float* light, float4* slopes) {
            int o = blockIdx.x * blockDim.x + threadIdx.x;
            if (o >= g.n)
                return;
            Piece p = g.piece[g.owner[o]];
            int k = o - p.out, K = p.K;
            float4* dst = slopes + 3 * (o + blockIdx.y * g.n);
            if (!K || k < 0 || !g.active(o)) {
                dst[0] = dst[1] = dst[2] = make_float4(0, 0, 0, 0);
                return;
            }
            float h = 1.f / K, scale = 1;
            float4 rgb[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                auto L = light + (3 * blockIdx.y + c) * g.n;
                float here = L[o];
                Range r{here, here, here};
                float xx = 0, xy = 0, yy = 0, bx = 0, by = 0;
                for (int i = p.begin; i < p.end; ++i) {
                    Offset d = g.offset[i];
                    if (!g.use(o, d.out + k))
                        continue;
                    bool x = fabsf(d.x) >= fabsf(d.y), mirror = true;
                    for (int j = p.begin; j < p.end; ++j) {
                        Offset b = g.offset[j];
                        if (g.use(o, b.out + k) && (x ? b.x * d.x : b.y * d.y) < 0) {
                            mirror = false;
                            break;
                        }
                    }
                    float dl = L[d.out + k] - here;
                    r.widen(here + dl, mirror);
                    xx += d.x * d.x;
                    xy += d.x * d.y;
                    yy += d.y * d.y;
                    bx += d.x * dl;
                    by += d.y * dl;
                }
                float det = xx * yy - xy * xy, t = xx + yy;
                float4 v = {};
                if (t > 0) {
                    if (det > 1e-9f * t * t) {
                        v.x = (yy * bx - xy * by) / det;
                        v.y = (xx * by - xy * bx) / det;
                    } else {
                        float a = .5f * t, lambda = a + sqrtf(fmaxf(0, a * a - det));
                        float x = xy != 0 ? lambda - yy : float(xx >= yy), y = xy != 0 ? xy : float(xx < yy);
                        float norm = sqrtf(x * x + y * y);
                        if (norm > 0 && lambda > 0) {
                            x *= 1.f / norm;
                            y *= 1.f / norm;
                            float along = (x * bx + y * by) / lambda;
                            v.x = along * x;
                            v.y = along * y;
                        }
                    }
                }
                v.z = r.direction(g, o, L, k % K, K, 1, h);
                v.w = r.direction(g, o, L, k / K, K, K, h);
                float spread = fabsf(v.x) * p.rx + fabsf(v.y) * p.ry + .5f * (fabsf(v.z) + fabsf(v.w)) * h;
                if (g.shift) {
                    float4 s = g.shift[o];
                    spread += fabsf(v.x * s.x);
                    spread += fabsf(v.y * s.y);
                    spread += fabsf(v.z * s.z);
                    spread += fabsf(v.w * s.w);
                }
                scale = fminf(scale, r.limit(spread));
                rgb[c] = v;
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                float4 v = rgb[c];
                dst[c] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            }
        }
        __device__ float dot4(float4 m, float4 v) {
            return m.x * v.x + m.y * v.y + m.z * v.z + m.w * v.w;
        }
        __global__ void gather(int n, const int* start, const int* donor, const float4* moment, const float* mass,
                               const float4* slope, float3* result) {
            int r = blockIdx.x * blockDim.x + threadIdx.x;
            if (r >= n)
                return;
            float3 sum = {};
            for (int i = start[r]; i < start[r + 1]; ++i) {
                int o = donor[i];
                const float4* v = slope + 3 * (o + blockIdx.y * n);
                float4 m = moment[i];
                float a = mass[o];
                sum.x += a * dot4(m, v[0]);
                sum.y += a * dot4(m, v[1]);
                sum.z += a * dot4(m, v[2]);
            }
            result[r + blockIdx.y * n] = sum;
        }
    }  // namespace deposit
    struct DepositWire {
        deposit::Buffer<char> input, temp;
        deposit::Buffer<int> sorted, index, order;
        const char* host = nullptr;
        const int *rows, *cols;
        const float *areas, *weights;
        const float4* moments;
        size_t bytes = 0, scratch = 0;
        int edges;
        cudaStream_t stream{};
        cudaEvent_t roots{}, ready{};
        ~DepositWire() {
            if (roots)
                cudaEventDestroy(roots);
            if (ready)
                cudaEventDestroy(ready);
            if (stream)
                cudaStreamDestroy(stream);
        }
    };
    struct DepositPlan {
        std::unique_ptr<DepositWire> wire;
        deposit::Grid grid;
        deposit::Buffer<deposit::Piece> pieces;
        deposit::Buffer<deposit::Offset> offsets;
        deposit::Buffer<int> owner, start, donor;
        deposit::Buffer<float> mass, retained, light;
        deposit::Buffer<float4> shift, moment, slopes;
        deposit::Buffer<float3> flux, result;
        deposit::Buffer<char> dark;
    };
    namespace deposit {
        __global__ void build_mass(Grid g, const float* areas, float* mass) {
            int o = blockIdx.x * blockDim.x + threadIdx.x;
            if (o >= g.n)
                return;
            int p = g.owner[o];
            auto piece = g.piece[p];
            int count = piece.K * piece.K;
            mass[o] = (o >= piece.out && o < piece.out + count)
                          ? (areas[p] * 3.14159265358979323846f / count) * (g.retained ? g.retained[o] : 1.f)
                          : 0.f;
        }

        static void sort_edges(DepositWire& w) {
            check(cub::DeviceRadixSort::SortPairs(w.temp.ptr, w.scratch, w.rows, w.sorted.ptr, w.index.ptr, w.order.ptr,
                                                  w.edges, 0, 32, w.stream));
        }

        std::shared_ptr<DepositPlan> reserve(SceneImage& image, Description desc, int n, int edges, const int* owner,
                                             const float* retained, const void* shift, const int* rows, const int* cols,
                                             const float* weights, const void* moments) {
            auto plan = std::make_shared<DepositPlan>();
            auto& d = *plan;
            d.wire = std::make_unique<DepositWire>();
            auto& w = *d.wire;
            w.edges = edges;
            check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&w.roots, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&w.ready, cudaEventDisableTiming));
            // Each immutable span has the same offset in pinned and device storage.
            struct Span {
                const void* source;
                size_t offset, bytes;
            };
            std::vector<Span> spans;
            auto add = [&](auto* src, size_t count) {
                size_t offset = w.bytes;
                size_t bytes = count * sizeof(*src);
                spans.push_back({src, offset, bytes});
                w.bytes += (bytes + 15) & ~size_t(15);
                return offset;
            };
            auto pieces = add(desc.pieces.data(), desc.pieces.size());
            auto offsets = add(desc.offsets.data(), desc.offsets.size());
            auto area = add(desc.areas.data(), desc.areas.size());
            auto owners = add(owner, n);
            auto keep = add(retained, retained ? n : 0);
            auto shifts = add(static_cast<const float4*>(shift), shift ? n : 0);
            auto row = add(rows, edges), col = add(cols, edges), weight = add(weights, edges);
            auto moment = add(static_cast<const float4*>(moments), edges);
            char* base = w.input.alloc(w.bytes);
            d.grid = {n,
                      reinterpret_cast<Piece*>(base + pieces),
                      reinterpret_cast<Offset*>(base + offsets),
                      reinterpret_cast<int*>(base + owners),
                      d.mass.alloc(n),
                      retained ? reinterpret_cast<float*>(base + keep) : nullptr,
                      shift ? reinterpret_cast<float4*>(base + shifts) : nullptr,
                      d.dark.alloc(n)};
            w.areas = reinterpret_cast<float*>(base + area);
            w.rows = reinterpret_cast<int*>(base + row);
            w.cols = reinterpret_cast<int*>(base + col);
            w.weights = reinterpret_cast<float*>(base + weight);
            w.moments = reinterpret_cast<float4*>(base + moment);
            // Keep descriptor vectors alive until the arena is filled.
            auto storage = std::make_shared<Description>(std::move(desc));
            image.reserve_host(w.bytes, [&w, storage, spans = std::move(spans)](char* host) {
                w.host = host;
                for (auto s : spans)
                    if (s.bytes)
                        std::memcpy(host + s.offset, s.source, s.bytes);
            }, 3);
            d.light.alloc(3ull * n);
            d.slopes.alloc(3ull * n);
            d.flux.alloc(n);
            d.result.alloc(n);
            d.donor.alloc(edges);
            d.moment.alloc(edges);
            d.start.alloc(n + 1);
            w.sorted.alloc(edges);
            w.index.alloc(edges);
            w.order.alloc(edges);
            sort_edges(w);
            w.temp.alloc(w.scratch);
            return plan;
        }

        void submit(DepositPlan& d, cudaStream_t walk) {
            auto& w = *d.wire;
            auto st = w.stream;
            int blocks = (w.edges + 255) / 256, n = d.grid.n;
            const auto begin = std::chrono::steady_clock::now();
            check(cudaEventRecord(w.roots, walk));
            check(cudaStreamWaitEvent(st, w.roots));
            check(cudaMemcpyAsync(w.input.ptr, w.host, w.bytes, cudaMemcpyHostToDevice, st));
            sequence<<<blocks, 256, 0, st>>>(w.edges, w.index.ptr);
            sort_edges(w);
            ranges<<<n / 256 + 1, 256, 0, st>>>(n, w.edges, w.sorted.ptr, d.start.ptr);
            build_mass<<<(n + 255) / 256, 256, 0, st>>>(d.grid, w.areas, d.mass.ptr);
            pack<<<blocks, 256, 0, st>>>(w.edges, w.order.ptr, w.cols, w.weights, w.moments, d.grid.shift, d.donor.ptr,
                                         d.moment.ptr);
            check(cudaGetLastError());
            check(cudaEventRecord(w.ready, st));
            std::printf("DEPOSIT_WIRE bytes=%zu submit_ms=%.3f\n", w.bytes,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        }
        std::shared_ptr<DepositPlan> prepare(int n, int edges, int pieces, int offsets, const Piece* p,
                                             const Offset* nb, const int* owner, const float* mass,
                                             const float* retained, const void* shift, const int* rows, const int* cols,
                                             const float* weights, const void* moments) {
            Upload upload;
            auto plan = std::make_shared<DepositPlan>();
            auto& d = *plan;
            d.grid = {n,
                      d.pieces.alloc(pieces, p),
                      d.offsets.alloc(offsets, nb),
                      d.owner.alloc(n, owner),
                      d.mass.alloc(n, mass),
                      retained ? d.retained.alloc(n, retained) : nullptr,
                      shift ? d.shift.alloc(n, shift) : nullptr,
                      d.dark.alloc(n)};
            d.light.alloc(6ull * n);
            d.slopes.alloc(6ull * n);
            d.flux.alloc(2ull * n);
            d.result.alloc(2ull * n);
            d.donor.alloc(edges);
            d.moment.alloc(edges);
            d.start.alloc(n + 1);
            Buffer<int> key, sorted, index, order;
            key.alloc(edges, rows);
            sorted.alloc(edges);
            index.alloc(edges);
            order.alloc(edges);
            int blocks = (edges - 1) / 256 + 1;
            sequence<<<blocks, 256, 0, staging>>>(edges, index.ptr);
            size_t bytes = 0;
            Buffer<char> temp;
            auto sort = [&] {
                check(cub::DeviceRadixSort::SortPairs(temp.ptr, bytes, key.ptr, sorted.ptr, index.ptr, order.ptr, edges,
                                                      0, 32, staging));
            };
            sort();
            temp.alloc(bytes);
            sort();
            ranges<<<n / 256 + 1, 256, 0, staging>>>(n, edges, sorted.ptr, d.start.ptr);
            Buffer<float4> m;
            Buffer<float> v;
            check(cudaMemcpyAsync(key.ptr, cols, sizeof(int) * edges, cudaMemcpyHostToDevice, staging));
            m.alloc(edges, moments);
            v.alloc(edges, weights);
            pack<<<blocks, 256, 0, staging>>>(edges, order.ptr, key.ptr, v.ptr, m.ptr, d.grid.shift, d.donor.ptr,
                                              d.moment.ptr);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(staging));
            return plan;
        }
        void apply(DepositPlan& d, const void* flux, const void* residual, const char* dark, int dark_size, void* full,
                   void* rest, double& slopes_ms, double& deposit_ms) {
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            int n = d.grid.n;
            dim3 blocks((n - 1) / 128 + 1, residual ? 2 : 1);
            if (dark_size < n)
                check(cudaMemset(d.dark.ptr, 0, n));
            if (dark_size)
                check(cudaMemcpy(d.dark.ptr, dark, dark_size, cudaMemcpyHostToDevice));
            check(cudaMemcpy(d.flux.ptr, flux, n * sizeof(float3), cudaMemcpyHostToDevice));
            if (residual)
                check(cudaMemcpy(d.flux.ptr + n, residual, n * sizeof(float3), cudaMemcpyHostToDevice));
            radiance<<<blocks, 128>>>(d.grid, d.flux.ptr, d.light.ptr);
            fit<<<blocks, 128>>>(d.grid, d.light.ptr, d.slopes.ptr);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(nullptr));
            auto mark = Clock::now();
            gather<<<blocks, 128>>>(n, d.start.ptr, d.donor.ptr, d.moment.ptr, d.mass.ptr, d.slopes.ptr, d.result.ptr);
            check(cudaGetLastError());
            check(cudaMemcpy(full, d.result.ptr, n * sizeof(float3), cudaMemcpyDeviceToHost));
            if (residual)
                check(cudaMemcpy(rest, d.result.ptr + n, n * sizeof(float3), cudaMemcpyDeviceToHost));
            slopes_ms = std::chrono::duration<double, std::milli>(mark - start).count();
            deposit_ms = std::chrono::duration<double, std::milli>(Clock::now() - mark).count();
        }
        __global__ void unpack_flux(int n, const float4* field, float3* flux, char* dark) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                const auto v = field[i];
                flux[i] = make_float3(v.x, v.y, v.z);
                dark[i] = v.x == 0 && v.y == 0 && v.z == 0;
            }
        }

        const void* apply_device(DepositPlan& d, const void* field, void* stream, int entries) {
            if (entries != d.grid.n) throw std::invalid_argument("resident deposit shape");
            auto st = static_cast<cudaStream_t>(stream);
            if (d.wire)
                check(cudaStreamWaitEvent(st, d.wire->ready));
            const int blocks = (entries + 127) / 128;
            unpack_flux<<<blocks, 128, 0, st>>>(entries, static_cast<const float4*>(field), d.flux.ptr, d.dark.ptr);
            radiance<<<blocks, 128, 0, st>>>(d.grid, d.flux.ptr, d.light.ptr);
            fit<<<blocks, 128, 0, st>>>(d.grid, d.light.ptr, d.slopes.ptr);
            gather<<<blocks, 128, 0, st>>>(entries, d.start.ptr, d.donor.ptr, d.moment.ptr, d.mass.ptr,
                                            d.slopes.ptr, d.result.ptr);
            check(cudaGetLastError());
            return d.result.ptr;
        }

        void download(DepositPlan& d, void* slopes) {
            check(cudaMemcpy(slopes, d.slopes.ptr, 3ull * d.grid.n * sizeof(float4), cudaMemcpyDeviceToHost));
        }
    }  // namespace deposit
}  // namespace bolt
