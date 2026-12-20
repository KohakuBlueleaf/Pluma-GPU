#include <algorithm>
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include "backend/channels/device.hpp"
#include "src/kept/relation/walk.cuh"
#include <climits>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace bolt::channel_gpu {
    namespace {
        using kept_gpu::Bundle;
        using kept_gpu::Face;
        using kept_gpu::Geometry;

        void check(cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }

        // Only the output views outlive construction. Scratch belongs to one stream.
        struct Arena {
            const Input* source = nullptr;
            bool pooled = false;
            std::vector<void*> memory;
            ~Arena() {
                for (auto p : memory)
                    if (pooled) cudaFreeAsync(p, nullptr);
                    else cudaFree(p);
            }
            template <class T> T* alloc(size_t n) {
                if (!n)
                    return nullptr;
                memory.push_back(nullptr);
                if (pooled) check(cudaMallocAsync(&memory.back(), n * sizeof(T), nullptr));
                else check(cudaMalloc(&memory.back(), n * sizeof(T)));
                return static_cast<T*>(memory.back());
            }
            template <class T> T* upload(const std::vector<T>& host) {
                auto p = alloc<T>(host.size());
                if (p) {
                    const void* src = host.data();
                    if (source && !source->pinned.empty())
                        src = source->pinned.at(src);
                    check(cudaMemcpyAsync(p, src, host.size() * sizeof(T), cudaMemcpyHostToDevice));
                }
                return p;
            }
        };

        __global__ void expand(const Range* ranges, int pieces, Task* tasks) {
            int q = (blockIdx.x*blockDim.x + threadIdx.x)/32;
            if (q >= pieces) return;
            Range range = ranges[q];
            for (int k = threadIdx.x%32; k < range.count; k += 32)
                tasks[range.start+k] = {q, range.cone+k, range.entry+k};
        }

        struct Projected {
            Bounds h;
            Vec3 normal;
        };
        struct Scene {
            Geometry geometry;
            const Piece* pieces;
            const Task* tasks;
            const Cone* cones;
            const Vec3 *vertices, *points;
            int nf, words;
        };

        __device__ Vec3 axes(const Piece& p, Vec3 d) {
            return {dot(d, p.x), dot(d, p.y), dot(d, p.z)};
        }

        __global__ void project(Scene s, Projected* pairs, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const Piece& p = s.pieces[i / s.nf];
            const Face& f = s.geometry.faces[i % s.nf];
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi = -lo;
            if (p.cell != f.cell) {
                for (int j = f.polygon; j < f.end; ++j) {
                    Vec3 x = axes(p, s.vertices[j] - p.origin);
                    for (int k = p.first; k < p.end; ++k) {
                        Vec3 d = x - axes(p, s.points[k] - p.origin);
                        lo = {fminf(lo.x, d.x), fminf(lo.y, d.y), fminf(lo.z, d.z)};
                        hi = {fmaxf(hi.x, d.x), fmaxf(hi.y, d.y), fmaxf(hi.z, d.z)};
                    }
                }
                Vec3 size = hi - lo;
                Real w = s.geometry.channel_pad * fmaxf(size.x, fmaxf(size.y, size.z));
                Vec3 pad{w, w, w};
                lo = lo - pad;
                hi = hi + pad;
            }
            pairs[i] = {{lo, hi}, axes(p, f.outward)};
        }

        __device__ bool meets(const Bounds& b, const Bounds& h) {
            Real l = 0, u = INFINITY;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                Real x = b.lo[a], y = b.hi[a];
                if (x > 0)
                    u = fminf(u, h.hi[a] / x);
                else if (x < 0)
                    l = fmaxf(l, h.hi[a] / x);
                else if (h.hi[a] < 0)
                    return false;
                if (y > 0)
                    l = fmaxf(l, h.lo[a] / y);
                else if (y < 0)
                    u = fminf(u, h.lo[a] / y);
                else if (h.lo[a] > 0)
                    return false;
            }
            return u > 0 && l <= u;
        }

        __device__ bool fine_candidate(const Projected& f, const Cone& cone, Real pad) {
            const auto n = f.normal;
#pragma unroll 1
            for (int j = 0; j < 16; ++j) {
                Bounds b = cone.fine[j];
                Real low = (n.x > 0 ? b.lo.x : b.hi.x) * n.x + (n.y > 0 ? b.lo.y : b.hi.y) * n.y +
                           (n.z > 0 ? b.lo.z : b.hi.z) * n.z;
                if (low < pad && meets(b, f.h))
                    return true;
            }
            return false;
        }

        __device__ bool candidate(const Projected& f, const Cone& cone, Real pad) {
            return f.h.hi.z >= 0 && meets(cone.hull, f.h) && fine_candidate(f, cone, pad);
        }

        // Each warp reserves a contiguous range for the surviving face pairs.
        // Queue order never affects CSR order: only face bits are scattered.
        __global__ void coarse_pairs(Scene s, const Projected* pairs, int* queue, int* count, int words) {
            int word = (blockIdx.x*blockDim.x + threadIdx.x)/32;
            if (word >= words) return;
            int lane = threadIdx.x % 32, face = word % s.words * 32 + lane, i = word / s.words;
            Task t = s.tasks[i];
            bool pass = false;
            if (face < s.nf) {
                auto& h = pairs[t.piece*s.nf + face].h;
                pass = h.hi.z >= 0 && meets(s.cones[t.cone].hull, h);
            }
            unsigned valid = __ballot_sync(0xffffffff, pass);
            if (!valid) return;
            int base = lane == 0 ? atomicAdd(count, __popc(valid)) : 0;
            base = __shfl_sync(0xffffffff, base, 0);
            if (pass) queue[base + __popc(valid & ((1u << lane)-1))] = i*s.nf + face;
        }
        __global__ void fine_pairs(Scene s, const Projected* pairs, const int* queue, const int* count,
                                   unsigned* mask) {
            int n = *count;
            for (int j = blockIdx.x*blockDim.x+threadIdx.x; j < n; j += blockDim.x*gridDim.x) {
                int id = queue[j], i = id/s.nf, face = id%s.nf;
                Task t = s.tasks[i];
                if (fine_candidate(pairs[t.piece*s.nf+face], s.cones[t.cone], s.geometry.channel_pad))
                    atomicOr(mask + i*s.words + face/32, 1u << (face%32));
            }
        }

        // Consecutive lanes test faces in carrier order. Each word is a stable
        // compact representation, so no atomics determine the face tie order.
        __global__ void cones(Scene s, const Projected* pairs, unsigned* mask, int words) {
            const int word = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
            if (word >= words)
                return;
            const int lane = threadIdx.x % 32, face = (word % s.words) * 32 + lane;
            Task t = s.tasks[word / s.words];
            bool keep = face < s.nf && candidate(pairs[t.piece * s.nf + face], s.cones[t.cone], s.geometry.channel_pad);
            unsigned bits = __ballot_sync(0xffffffff, keep);
            if (!lane)
                mask[word] = bits;
        }

        __device__ bool covers(Scene s, const Piece& p, const Bounds& b, const Face& f) {
            const auto& cell = s.geometry.cells[f.cell];
            Real pad = s.geometry.channel_pad;
            for (int j = p.first; j < p.end; ++j)
                if (!(dot(s.points[j] - f.world, f.outward) > pad * p.extent))
                    return false;
#pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                Vec3 g = ((k & 1) ? b.hi.x : b.lo.x) * p.x + ((k & 2) ? b.hi.y : b.lo.y) * p.y +
                         ((k & 4) ? b.hi.z : b.lo.z) * p.z;
                Real d = dot(g, f.outward);
                if (!(d < -pad))
                    return false;
                for (int j = p.first; j < p.end; ++j) {
                    Vec3 x = s.points[j];
                    Real t = dot(f.world - x, f.outward) / d;
                    Vec2 st = kept_gpu::coords(f, kept_gpu::local(cell, x + t * g - cell.origin));
                    if (!(kept_gpu::margin(s.geometry, f, st) > pad))
                        return false;
                }
            }
            return true;
        }

        // The behind-plane predicate depends on the two faces alone. Precompute
        // one bit per ordered pair instead of walking every polygon per bundle.
        __global__ void behind(Scene s, unsigned* table) {
            int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
            if (w >= s.nf * s.words)
                return;
            int g = w / s.words, lane = threadIdx.x % 32, f = w % s.words * 32 + lane;
            bool hidden = f < s.nf && f != g;
            if (hidden) {
                const auto& a = s.geometry.faces[g];
                const auto& b = s.geometry.faces[f];
                Real reach = 0, farthest = -INFINITY;
                for (int j = b.polygon; j < b.end; ++j) {
                    Vec3 d = s.vertices[j] - a.world;
                    reach = fmaxf(reach, length(d));
                    farthest = fmaxf(farthest, dot(d, a.outward));
                }
                hidden = farthest <= s.geometry.channel_pad * reach;
            }
            unsigned bits = __ballot_sync(0xffffffff, hidden);
            if (!lane)
                table[w] = bits;
        }

        // Append one queue entry per set bit, using a single reservation per
        // nonempty mask word. Reconstruct the stable bitset before pruning.
        __global__ void list_candidates(const unsigned* mask, int* queue, int* count, int words) {
            const int word = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
            if (word >= words)
                return;
            const unsigned bits = mask[word];
            if (!bits)
                return;
            const int lane = threadIdx.x % 32;
            int base = lane == 0 ? atomicAdd(count, __popc(bits)) : 0;
            base = __shfl_sync(0xffffffff, base, 0);
            if (bits & (1u << lane))
                queue[base + __popc(bits & ((1u << lane) - 1))] = word * 32 + lane;
        }

        __global__ void cover_pairs(Scene s, const int* queue, const int* count, unsigned* block) {
            const int n = *count;
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += blockDim.x * gridDim.x) {
                const int id = queue[j], word = id / 32, face = word % s.words * 32 + id % 32;
                const Task t = s.tasks[word / s.words];
                if (covers(s, s.pieces[t.piece], s.cones[t.cone].coarse, s.geometry.faces[face]))
                    atomicOr(block + word, 1u << (id % 32));
            }
        }

        __global__ void blockers(Scene s, const unsigned* mask, unsigned* block, int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const auto t = s.tasks[i];
            for (int w = 0; w < s.words; ++w) {
                unsigned bits = mask[i * s.words + w], valid = 0;
                while (bits) {
                    int j = __ffs(bits) - 1;
                    if (covers(s, s.pieces[t.piece], s.cones[t.cone].coarse, s.geometry.faces[w * 32 + j]))
                        valid |= 1u << j;
                    bits &= bits - 1;
                }
                block[i * s.words + w] = valid;
            }
        }

        __global__ void prune(Scene s, unsigned* mask, const unsigned* block, const unsigned* table, int* counts,
                              int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            auto* row = mask + i * s.words;
            for (int w = 0; w < s.words; ++w)
                for (unsigned bits = block[i * s.words + w]; bits; bits &= bits - 1) {
                    const unsigned* hides = table + (w * 32 + __ffs(bits) - 1) * s.words;
                    for (int k = 0; k < s.words; ++k)
                        row[k] &= ~hides[k];
                }
            int count = 0;
            for (int w = 0; w < s.words; ++w)
                count += __popc(row[w]);
            counts[s.tasks[i].entry] = count;
        }

        __global__ void init(Bundle* b, const int* offsets, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                b[i] = {-1, offsets[i], offsets[i + 1], -1};
        }
        __global__ void twins(Bundle* b, const Twin* pairs, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            auto t = pairs[i];
            for (int j = 0; j < t.count; ++j)
                b[t.entry + j].twin = t.face;
        }
        __global__ void scatter(Scene s, const unsigned* mask, const int* offsets, int* listed, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            int pos = offsets[s.tasks[i].entry];
            for (int w = 0; w < s.words; ++w)
                for (unsigned bits = mask[i * s.words + w]; bits; bits &= bits - 1)
                    listed[pos++] = w * 32 + __ffs(bits) - 1;
        }

        constexpr int width = 256;
        int grid(int n) {
            return 1 + (n - 1) / width;
        }

        __global__ void prefix(const int* input, int* output, int* totals, int n) {
            __shared__ int sums[width / 32];
            int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            int i = blockIdx.x * width + threadIdx.x;
            int value = i < n ? input[i] : 0;
            int x = value;
            for (int k = 1; k < 32; k *= 2) {
                int prev = __shfl_up_sync(0xffffffff, x, k);
                if (lane >= k)
                    x += prev;
            }
            if (lane == 31)
                sums[warp] = x;
            __syncthreads();
            if (!warp) {
                int y = lane < width / 32 ? sums[lane] : 0;
                for (int k = 1; k < width / 32; k *= 2) {
                    int prev = __shfl_up_sync(0xffffffff, y, k);
                    if (lane >= k)
                        y += prev;
                }
                if (lane < width / 32)
                    sums[lane] = y;
                if (lane == width / 32 - 1 && totals)
                    totals[blockIdx.x] = y;
            }
            __syncthreads();
            if (i < n)
                output[i] = x - value + (warp ? sums[warp - 1] : 0);
        }
        __global__ void shift(int* output, const int* base, int n) {
            int i = blockIdx.x * width + threadIdx.x;
            if (i < n)
                output[i] += base[blockIdx.x];
        }
        void scan(Arena& tmp, const int* counts, int* offsets, int n) {
            int blocks = grid(n);
            auto totals = blocks > 1 ? tmp.alloc<int>(blocks) : nullptr;
            prefix<<<blocks, width>>>(counts, offsets, totals, n);
            if (totals) {
                auto base = tmp.alloc<int>(blocks);
                scan(tmp, totals, base, blocks);
                shift<<<blocks, width>>>(offsets, base, n);
            }
        }
    }  // namespace

    void Device::validate() const {
        int current;
        check(cudaGetDevice(&current));
        if (current != ordinal)
            throw std::runtime_error("channel binding changed CUDA device");
    }

    std::shared_ptr<Device> build(const Input& h, bool custom, const std::function<void()>& submitted) {
        auto result = std::make_shared<Device>();
        check(cudaGetDevice(&result->ordinal));
        auto owner = std::make_shared<Arena>();
        result->owner = owner;
        Arena tmp;
        tmp.source = owner->source = &h;
        int pool = 0;
        if (h.plan) check(cudaDeviceGetAttribute(&pool, cudaDevAttrMemoryPoolsSupported, result->ordinal));
        tmp.pooled = owner->pooled = pool != 0;
        const auto& geo = h.geometry;
        const int n = h.plan ? h.count : int(h.tasks.size());
        const size_t faces = geo.faces.size();
        if (h.entries == INT_MAX || faces > INT_MAX - 31 || faces * size_t(n) > INT_MAX ||
            faces * ((faces + 31) / 32) > INT_MAX)
            throw std::overflow_error("channel GPU CSR index range exceeded");
        int nf = int(faces), words = (nf + 31) / 32;
        auto& v = result->view;
        auto bundles = owner->alloc<Bundle>(h.entries);
        auto listed = owner->alloc<int>(size_t(n) * nf);
        v = {bundles,
             listed,
             owner->upload(geo.cells),
             owner->upload(geo.faces),
             owner->upload(geo.polygons),
             nullptr,
             nullptr,
             nullptr,
             nullptr,
             geo.channel_pad};
        auto tasks = h.plan ? tmp.alloc<Task>(n) : tmp.upload(h.tasks);
        if (h.plan && n) {
            auto ranges = tmp.upload(h.ranges);
            expand<<<1+(h.ranges.size()-1)/(width/32), width>>>(ranges, int(h.ranges.size()), tasks);
        }
        Scene s{v,
                tmp.upload(h.pieces),
                tasks,
                tmp.upload(h.cones),
                tmp.upload(h.vertices),
                tmp.upload(h.points),
                nf,
                words};
        auto shared = tmp.upload(h.twins);
        owner->source = nullptr;
        if (submitted)
            submitted();
        int rows = h.entries + 1;
        auto counts = tmp.alloc<int>(rows), offsets = tmp.alloc<int>(rows);
        auto mask = tmp.alloc<unsigned>(n * words), block = tmp.alloc<unsigned>(n * words);
        auto table = tmp.alloc<unsigned>(nf * words);
        int pairs = int(h.pieces.size()) * nf;
        auto projected = tmp.alloc<Projected>(pairs);
        size_t bytes = 0;
        if (!custom)
            check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, offsets, rows));
        void* scratch = tmp.alloc<unsigned char>(bytes);
        check(cudaMemsetAsync(counts, 0, rows * sizeof(int)));
        if (n && nf) {
            project<<<grid(pairs), width>>>(s, projected, pairs);
            behind<<<1 + (nf * words - 1) / (width / 32), width>>>(s, table);
            if (h.plan == 2) {
                auto queue = tmp.alloc<int>(size_t(n)*nf);
                auto count = tmp.alloc<int>(1);
                check(cudaMemsetAsync(count, 0, sizeof(int)));
                check(cudaMemsetAsync(mask, 0, size_t(n)*words*sizeof(unsigned)));
                coarse_pairs<<<1+(n*words-1)/(width/32), width>>>(s, projected, queue, count, n*words);
                int sms = 0, blocks = 0;
                check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, result->ordinal));
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fine_pairs, width, 0));
                fine_pairs<<<sms*blocks, width>>>(s, projected, queue, count, mask);
            } else {
                cones<<<1 + (n * words - 1) / (width / 32), width>>>(s, projected, mask, n * words);
            }
            if (h.plan == 3 && n * words <= INT_MAX / 32) {
                auto queue = tmp.alloc<int>(size_t(n) * nf);
                auto count = tmp.alloc<int>(1);
                check(cudaMemsetAsync(count, 0, sizeof(int)));
                check(cudaMemsetAsync(block, 0, size_t(n) * words * sizeof(unsigned)));
                list_candidates<<<1 + (n * words - 1) / (width / 32), width>>>(mask, queue, count, n * words);
                int sms = 0, blocks = 0;
                check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, result->ordinal));
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, cover_pairs, width, 0));
                cover_pairs<<<sms * blocks, width>>>(s, queue, count, block);
            } else {
                blockers<<<grid(n), width>>>(s, mask, block, n);
            }
            prune<<<grid(n), width>>>(s, mask, block, table, counts, n);
        }
        if (custom)
            scan(tmp, counts, offsets, rows);
        else
            check(cub::DeviceScan::ExclusiveSum(scratch, bytes, counts, offsets, rows));
        if (h.entries)
            init<<<grid(h.entries), width>>>(bundles, offsets, h.entries);
        if (shared)
            twins<<<grid(int(h.twins.size())), width>>>(bundles, shared, int(h.twins.size()));
        if (n && nf)
            scatter<<<grid(n), width>>>(s, mask, offsets, listed, n);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
        std::printf("CHANNELS_DEVICE entries=%d tasks=%d faces=%d plan=%d pool=%d scan=%s\n", h.entries, n, nf, h.plan, pool,
                    custom ? "custom" : "cub");
        return result;
    }

    void verify(const Device& d, const std::vector<Bundle>& reference, const std::vector<int>& listed) {
        std::vector<Bundle> rows(reference.size());
        if (!rows.empty())
            check(cudaMemcpy(rows.data(), d.view.bundles, rows.size() * sizeof(Bundle), cudaMemcpyDeviceToHost));
        if (!rows.empty() && rows.back().end != int(listed.size()))
            throw std::runtime_error("channel reference count differs");
        std::vector<int> indices(listed.size());
        if (!indices.empty())
            check(cudaMemcpy(indices.data(), d.view.listed, indices.size() * sizeof(int), cudaMemcpyDeviceToHost));
        size_t mismatch = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& a = reference[i];
            const auto& b = rows[i];
            static_assert(sizeof(Bundle) == 4*sizeof(int));
            mismatch += std::memcmp(&a, &b, sizeof(Bundle)) != 0 ||
                        !std::equal(listed.begin() + a.first, listed.begin() + a.end, indices.begin() + b.first);
        }
        std::printf("CHANNELS_CHECK entries=%zu refs=%zu expected=%zu mismatched_rows=%zu\n", rows.size(),
                    indices.size(), listed.size(), mismatch);
        if (mismatch)
            throw std::runtime_error("channel GPU reach differs from reference");
    }
}  // namespace bolt::channel_gpu
