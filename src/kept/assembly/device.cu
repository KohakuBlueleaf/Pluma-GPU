#ifdef BOLT_ASSEMBLY_TELEMETRY
#include "telemetry.cuh"
#endif
#include "backend/assembly/resident.hpp"
#include "backend/assembly/settings.hpp"
#include <cstdio>
#include <climits>
#include <chrono>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include "backend/assembly/wave.hpp"
#include "backend/assembly/device.hpp"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <string>

namespace bolt::assembly2 {
    namespace {
        void require(cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("ASSEMBLY2: ") + cudaGetErrorString(status));
        }
        thread_local size_t uploadedBytes = 0, downloadedBytes = 0;
        template <class T> struct Buffer {
            T* data = nullptr;
            std::size_t capacity = 0;
            ~Buffer() { cudaFree(data); }
            T* reserve(std::size_t n) {
                if (n > capacity) {
                    n = std::max(n, 2 * capacity);
                    require(cudaFree(data));
                    data = nullptr;
                    capacity = 0;
                    require(cudaMalloc(&data, n * sizeof(T)));
                    capacity = n;
                }
                return data;
            }
            T* copy(const T* p, std::size_t n, cudaStream_t stream = nullptr) {
                reserve(n);
                uploadedBytes += n * sizeof(T);
                if (n)
                    require(cudaMemcpyAsync(data, p, n * sizeof(T), cudaMemcpyHostToDevice, stream));
                return data;
            }
            void read(T* p, std::size_t n, cudaStream_t stream) {
                downloadedBytes += n * sizeof(T);
                if (n)
                    require(cudaMemcpyAsync(p, data, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
            }
        };
        // Keep host buffers alive and page locked across launches. Async
        // copies on different workers can overlap without staging by CUDA.
        template <class T> struct Pinned {
            T* data = nullptr;
            std::size_t capacity = 0;
            ~Pinned() {
                if (data)
                    cudaFreeHost(data);
            }
            T* reserve(std::size_t n) {
                if (n > capacity) {
                    n = std::max(n, 2 * capacity);
                    if (data)
                        require(cudaFreeHost(data));
                    data = nullptr;
                    capacity = 0;
                    require(cudaMallocHost(&data, n * sizeof(T)));
                    capacity = n;
                }
                return data;
            }
        };
        constexpr int chunk = 4096, hitSpace = chunk * 512;
        struct Worker {
            cudaStream_t stream = nullptr;
            Buffer<Query> queries;
            Buffer<Candidate> candidates;
            Buffer<int> total;
            Buffer<Result> results;
            Buffer<Hit> scratch, packed;
            Buffer<Group> arena, groups;
            Pinned<Group> quarters;
            Pinned<Query> in;
            Pinned<Candidate> indices;
            Pinned<int> count;
            Pinned<Result> summaries;
            Pinned<Hit> values;
            void init() {
                in.reserve(chunk);
                indices.reserve(chunk * 8);
                count.reserve(4);
                quarters.reserve(chunk * 8);
                summaries.reserve(chunk);
                values.reserve(chunk * 16);
                queries.reserve(chunk);
                candidates.reserve(chunk * 8);
                results.reserve(chunk);
                total.reserve(4);
                arena.reserve(chunk * classes);
                groups.reserve(chunk * classes);
                scratch.reserve(hitSpace);
                packed.reserve(hitSpace);
                require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            }
            ~Worker() { if (stream) cudaStreamDestroy(stream); }
        };
        // Only the storage offsets race. Within each leaf, and later within
        // each column, additions use the original face and grid traversal order.
        __global__ void land_all(Scene s, Sender src, const Query* queries, const Candidate* faces, int n,
                                 Result* results, Hit* scratch, int* total, Hit* packed, Group* arena, Group* groups) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            // A class comes from one candidate face or the sink. The
            // receiver bitset admits at most 64 faces. Scan this bound
            // before clipping, then compact only the actual classes.
            using Scan = cub::BlockScan<int, 64>;
            __shared__ typename Scan::TempStorage storage;
            __shared__ int base;
            int prefix, sum;
            int count = i < n ? min(classes, queries[i].end - queries[i].begin + 1) : 0;
            Scan(storage).ExclusiveSum(count, prefix, sum);
            if (!threadIdx.x)
                base = atomicAdd(total + 2, sum);
            __syncthreads();
            if (i >= n)
                return;
            Group* local = arena + base + prefix;
            auto& r = results[i];
            // Adjacent lanes write adjacent records at a given hit index.
            HitList tmp{scratch + i, scratch + n * HitList::common, n, total + 1, hitSpace - n * HitList::common, {}};
            if (!evaluate(s, src, queries[i], faces, r, tmp, local)) {
                r.count = -1;
                return;
            }
            r.groupStart = atomicAdd(total + 3, r.groups);
            for (int j = 0; j < r.groups; ++j)
                groups[r.groupStart + j] = local[j];
            r.start = r.count ? atomicAdd(total, r.count) : 0;
            for (int j = 0; j < r.count; j++)
                packed[r.start + j] = tmp[j];
        }
    }  // namespace
    struct Device {
        Scene scene;
        int ordinal;
        cudaEvent_t sceneReady{};
        ~Device() { if (sceneReady) cudaEventDestroy(sceneReady); }
        Buffer<unsigned char> packedScene;
        Pinned<unsigned char> packedHost;
        Buffer<assembly_gpu::Piece> pieces;
        Buffer<std::size_t> polygons;
        Buffer<Point> points;
        Buffer<Face> faces;
        Buffer<Vec3> corners;
        Buffer<int> offsets, ids;
        Buffer<Item> terminal;
        Buffer<Root> roots;
        std::unique_ptr<Worker[]> workers;
    };
#include "kernel_times.cuh"
#ifdef BOLT_ASSEMBLY_TELEMETRY
#include "telemetry_host.cuh"
#endif
#include "tree_device.cuh"
#include "wave_device.cuh"
#include "row_device.cuh"
    Device* upload(Scene s, Sizes n, int workers) {
        uploadedBytes = downloadedBytes = 0;
        auto d = std::make_unique<Device>();
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        require(cudaGetDevice(&d->ordinal));
        require(cudaFree(nullptr));
        auto warm = Clock::now();
        d->workers = std::make_unique<Worker[]>(workers);
        if (!gpu_default_on("BOLT_GPU_ASSEMBLY2_COMPACT"))
            for (int i = 0; i < workers; ++i)
                d->workers[i].init();
        if (gpu_default_on("BOLT_GPU_ASSEMBLY2_STAGING")) {
            // All scene arrays have the same lifetime. Upload them together
            // on the default stream before the first probe on that stream.
            size_t cursor = 0;
            auto pack = [&](auto& ptr, size_t count, bool copy) {
                using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
                static_assert(alignof(T) <= 16);
                cursor = (cursor + 15) & ~size_t(15);
                if (copy && count) {
                    std::memcpy(d->packedHost.data + cursor, ptr, count * sizeof(T));
                    ptr = reinterpret_cast<T*>(d->packedScene.data + cursor);
                }
                cursor += count * sizeof(T);
            };
            auto arrays = [&](bool copy) {
                cursor = 0;
                pack(s.geo.pieces, n.pieces, copy);
                pack(s.geo.polygons, n.polygons, copy);
                pack(s.geo.vertices, n.points, copy);
                pack(s.faces, n.faces, copy);
                pack(s.corners, n.corners, copy);
                pack(s.offsets, n.offsets, copy);
                pack(s.ids, n.ids, copy);
            };
            arrays(false);
            d->packedHost.reserve(cursor);
            d->packedScene.reserve(cursor);
            arrays(true);
            d->packedScene.copy(d->packedHost.data, cursor);
            require(cudaEventCreateWithFlags(&d->sceneReady, cudaEventDisableTiming));
            require(cudaEventRecord(d->sceneReady));
            // Other entry points use nonblocking streams without a probe.
            if (!gpu_default_on("BOLT_GPU_ASSEMBLY2_WAVE") || flag("BOLT_GPU_ASSEMBLY2_PROFILE"))
                require(cudaStreamSynchronize(nullptr));
        } else {
            s.geo.pieces = d->pieces.copy(s.geo.pieces, n.pieces);
            s.geo.polygons = d->polygons.copy(s.geo.polygons, n.polygons);
            s.geo.vertices = d->points.copy(s.geo.vertices, n.points);
            s.faces = d->faces.copy(s.faces, n.faces);
            s.corners = d->corners.copy(s.corners, n.corners);
            s.offsets = d->offsets.copy(s.offsets, n.offsets);
            s.ids = d->ids.copy(s.ids, n.ids);
            require(cudaStreamSynchronize(nullptr));
        }
        if (flag("BOLT_GPU_ASSEMBLY2_PROFILE"))
            std::fprintf(stderr, "ASSEMBLY2_UPLOAD context_ms=%.3f buffers_and_scene_ms=%.3f\n",
                         std::chrono::duration<double, std::milli>(warm - start).count(),
                         std::chrono::duration<double, std::milli>(Clock::now() - warm).count());
        d->scene = s;
        return d.release();
    }
    void touch_context() {
        int ordinal = 0;
        require(cudaGetDevice(&ordinal));
        require(cudaFree(nullptr));
    }
    void release(Device* d) {
        if (d && flag("BOLT_GPU_ASSEMBLY2_PROFILE"))
            std::fprintf(stderr, "ASSEMBLY2_BUS main_h2d=%zu main_d2h=%zu\n", uploadedBytes, downloadedBytes);
        delete d;
    }
    void execute(Device* d, int worker, Sender src, const std::vector<Query>& queries,
                 const std::vector<Candidate>& faces, std::vector<Result>& results, std::vector<Hit>& output,
                 std::vector<Group>& groups) {
        require(cudaSetDevice(d->ordinal));
        auto& w = d->workers[worker];
        // Each OpenMP thread owns this slot. Resident rows normally
        // complete without allocating any of these legacy batches.
        if (!w.stream)
            w.init();
        auto stream = w.stream;
        if (d->sceneReady)
            require(cudaStreamWaitEvent(stream, d->sceneReady, 0));
        std::copy(faces.begin(), faces.end(), w.indices.reserve(faces.size()));
        w.candidates.copy(w.indices.data, faces.size(), stream);
        for (std::size_t begin = 0; begin < queries.size(); begin += chunk) {
            int n = int(std::min<std::size_t>(queries.size() - begin, chunk));
            std::copy_n(queries.data() + begin, n, w.in.data);
            w.queries.copy(w.in.data, n, stream);
            require(cudaMemsetAsync(w.total.data, 0, 4 * sizeof(int), stream));
            land_all<<<(n + 63) / 64, 64, 0, stream>>>(d->scene, src, w.queries.data, w.candidates.data, n,
                                                       w.results.data, w.scratch.data, w.total.data, w.packed.data,
                                                       w.arena.data, w.groups.data);
            require(cudaGetLastError());
            w.total.read(w.count.data, 4, stream);
            w.results.read(w.summaries.data, n, stream);
            require(cudaStreamSynchronize(stream));
            int count = *w.count.data;
            auto start = output.size();
            int ng = w.count.data[3];
            w.groups.read(w.quarters.reserve(ng), ng, stream);
            w.packed.read(w.values.reserve(count), count, stream);
            std::copy_n(w.summaries.data, n, results.data() + begin);
            for (int j = 0; j < n; j++) {
                auto& r = results[begin + j];
                if (r.count >= 0) {
                    r.start += int(start);
                    r.groupStart += int(groups.size());
                }
            }
            require(cudaStreamSynchronize(stream));
            output.insert(output.end(), w.values.data, w.values.data + count);
            groups.insert(groups.end(), w.quarters.data, w.quarters.data + ng);
        }
    }
}  // namespace bolt::assembly2
