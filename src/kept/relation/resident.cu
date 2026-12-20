#include "bolt/unified/kept_arena.cuh"
#include "bolt/unified/scope_budget.hpp"
#include <bit>
#include <cub/device/device_scan.cuh>
#include "preload.hpp"
#include "kept_wave_fast.hpp"
#include "sweep_pass.hpp"
#include "bolt/backend/solve/device_relation.hpp"
#include "bolt/core/gpu_fast.hpp"
#include <algorithm>
#include <future>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include "sources.cuh"
#include "source_statistics.cuh"
#include "segment_sort.cuh"
#include "segments.cuh"
#include "tree.cuh"
#include "wavefront.cuh"
#include "fold_segments.cuh"
#include <stdexcept>
#include <string>
#include <type_traits>
#include <tuple>

#ifdef BOLT_KEPT3_TRAFFIC
extern "C" {
__device__ unsigned long long kept_bytes[9];
}
#endif

namespace bolt::resident {
    namespace {
        void check(cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string("GPU_KEPT3 ") + cudaGetErrorString(error));
        }
        struct Warp {
            unsigned long long cycles;
            unsigned iterations, live;
        };
        struct Counters {
            int next, rows, events, stops, live;
        };
        // A persistent wave of independent origins. Only allocation offsets
        // depend on scheduling. Each segment is already reduced in caller order.
        template <bool Extended>
        __global__ void follow(View v, Lane* lanes, int n, Counters* counters, Result* results, Entry* rows,
                               int capacity, Event* events, int limit, Stop* stops, int cap, const int* active,
                               Warp* profile, int step_limit, Segment slice
#ifdef BOLT_KEPT3_CYCLES
                               ,
                               Detail* detail
#endif
        ) {
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int slot = slice.slot(tid);
            auto& lane = lanes[slot];
            Walker walk{v, lane};
            extern __shared__ short bins[];
            if (v.shared_bins) {
                // Two warps use opposite halfwords of each 32-bit bank.
                // Each lane owns its entire chain. No block barrier is needed.
                walk.heads = bins + 2 * (threadIdx.x & 31) + (threadIdx.x >> 5);
                walk.stride = 64;
            }
            int index = -1;
            if (slice.order) {
                if (tid < slice.count) {
                    const auto& saved = slice.state[slot];
                    saved.restore(walk);
                    index = saved.index;
                } else
                    index = n;
            }
#ifdef BOLT_KEPT3_CYCLES
            walk.detail = &detail[tid];
            Ticks last = 0;
            int previous = 0;
#endif
            int remaining = slice.budget;
            unsigned iterations = 0, live = 0;
            const auto start = profile ? clock64() : 0;
            for (;;) {
                if (index < 0) {
                    if (v.shared_bins) {
                        // Reserve a consecutive batch for just the refilling lanes.
                        const unsigned mask = __activemask();
                        const int rank = __popc(mask & ((1u << (tid & 31)) - 1));
                        int base = rank ? 0 : atomicAdd(&counters->next, __popc(mask));
                        index = __shfl_sync(mask, base, __ffs(mask) - 1) + rank;
                    } else
                        index = atomicAdd(&counters->next, 1);
                    walk.reset();
                }
                if (slice.budget && !remaining--)
                    break;
                const auto mask = __ballot_sync(0xffffffffu, index < n);
#ifdef BOLT_KEPT3_CYCLES
                if (!(tid & 31)) {
                    const Ticks now = clock64();
                    if (previous) {
                        ++detail[tid].turns[previous];
                        detail[tid].cycles[previous] += now - last;
                    }
                    previous = __popc(mask);
                    last = now;
                }
                const auto begin = clock64();
                const int prior = walk.r.steps;
#endif
                if (!mask)
                    break;
                if (profile) {
                    ++iterations;
                    live += __popc(mask);
                }
                if (index >= n)
                    continue;
                Result& r = walk.r;
                r.reason = walk.advance<Extended>(v.origins[active[index]]);
#ifdef BOLT_KEPT3_CYCLES
                auto& d = detail[tid];
                d.private_cycles += clock64() - begin;
                unsigned length = r.steps - prior;
                ++d.packets;
                d.multi += length > 1;
                d.deep += length >= 8;
                d.longest = max(d.longest, length);
#endif
                // The CPU completes rare long-running origins while the
                // device orders and returns all other columns. Roll back
                // only at a packet boundary, before any segment is published.
                if (r.reason < 0 && step_limit > 0 && r.steps >= step_limit)
                    r.reason = Tail;
                if (r.reason < 0)
                    continue;
                if (!r.reason) {
                    r.first = atomicAdd(&counters->rows, r.count);
                    r.start = atomicAdd(&counters->events, r.events);
                    r.stop = atomicAdd(&counters->stops, r.stopped);
                    if (r.first + r.count > capacity || r.start + r.events > limit || r.stop + r.stopped > cap)
                        r.reason = Space;
                    else {
                        for (int j = 0; j < r.stopped; ++j)
                            stops[r.stop + j] = lane.stops[j];
                        for (int j = 0; j < r.count; ++j)
                            rows[r.first + j] = lane.rows[j];
                        for (int j = 0; j < r.events; ++j)
                            events[r.start + j] = lane.events[j];
                    }
                }
                results[index] = r;
                index = -1;
            }
            if (slice.state) {
                if (index < n) {
                    slice.save(tid, slot, walk, index, v.origins[active[index]]);
                    atomicAdd(&counters->live, 1);
                } else
                    slice.keys[tid] = ~0u;
            }
            if (profile && !(tid & 31)) {
                auto& w = profile[tid / 32];
                w.cycles += clock64() - start;
                w.iterations += iterations;
                w.live += live;
            }
        }
        template <class T> void receive(std::vector<T>& out, const T* source, int n) {
            out.resize(n);
            if (n)
                check(kept_copy(out.data(), source, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }  // namespace
    // The two waves submit scratch work to the default stream. Reclaim
    // scratch in order on that stream and retain reusable pages until the
    // binding dies. Published matrices and result rows have separate owners.
    struct WavePool {
        cudaMemPool_t handle{};
        int ordinal;
        std::shared_ptr<KeptArena> binding;
        explicit WavePool(std::shared_ptr<KeptArena> arena) : handle(arena->pool), binding(std::move(arena)) {
            check(cudaGetDevice(&ordinal));
        }
        explicit WavePool(int device) : ordinal(device) {
            cudaMemPoolProps props{};
            props.allocType = cudaMemAllocationTypePinned;
            props.location.type = cudaMemLocationTypeDevice;
            props.location.id = device;
            check(cudaMemPoolCreate(&handle, &props));
        }
        ~WavePool() {
            if (!binding)
                cudaMemPoolDestroy(handle);
        }
    };
    struct State {
        bool device_rows = false;
        std::shared_ptr<WavePool> pool;
        State() {
            if (kept_arena)
                pool = std::make_shared<WavePool>(kept_arena);
        }
        void enable_pool() {
            if (pool)
                return;
            const char* flag = std::getenv("BOLT_KEPT4_WAVE_POOL");
            if (!flag || *flag != '1')
                return;
            int supported = 0;
            check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device));
            if (!supported)
                return;
            if (bound_wave_pool && *bound_wave_pool && (*bound_wave_pool)->ordinal == device) {
                pool = *bound_wave_pool;
                return;
            }
            pool = std::make_shared<WavePool>(device);
            std::uint64_t retain = UINT64_MAX;
            check(cudaMemPoolSetAttribute(pool->handle, cudaMemPoolAttrReleaseThreshold, &retain));
            if (bound_wave_pool)
                *bound_wave_pool = pool;
            std::printf("KEPT_WAVE_POOL device=%d\n", device);
        }
        int entry_count = 0;
        bool split = false;
        std::vector<void*> buffers;
        template <class T> T* allocate(size_t n) {
            if (!n)
                return nullptr;
            buffers.push_back(nullptr);
            if (pool)
                bolt::note_pool_alloc(__PRETTY_FUNCTION__, n * sizeof(T));
            if (pool)
                check(cudaMallocFromPoolAsync(&buffers.back(), n * sizeof(T), pool->handle, nullptr));
            else
                check(cudaMalloc(&buffers.back(), n * sizeof(T)));
            return static_cast<T*>(buffers.back());
        }
        template <class T> T* copy(const std::vector<T>& in) {
            T* p = allocate<T>(in.size());
            if (p)
                check(kept_copy(p, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice));
            return p;
        }
        // One contiguous range per group of immutable resident inputs.
        template <class... T> auto inputs(const std::vector<T>&... vectors) {
            if (packing_scene)
                return std::tuple<T*...>{packing_scene->put(vectors)...};
            if (!kept_arena)
                return std::tuple<T*...>{copy(vectors)...};
            const size_t bytes = ((vectors.size() * sizeof(T) + 15) + ...);
            char* base = allocate<char>(bytes);
            size_t offset = 0;
            std::vector<KeptSpan> spans;
            auto append = [&]<class U>(const std::vector<U>& values) -> U* {
                if (values.empty())
                    return nullptr;
                static_assert(alignof(U) <= 16);
                offset = (offset + 15) & ~size_t(15);
                auto* result = reinterpret_cast<U*>(base + offset);
                spans.push_back({offset, values.size() * sizeof(U), values.data(), std::is_same_v<U, int>});
                offset += values.size() * sizeof(U);
                return result;
            };
            std::tuple<T*...> result{append(vectors)...};
            kept_arena->pack(base, spans);
            return result;
        }
        ~State() {
            prefix.reset();  // The independent stream borrows lane and input storage.
            for (auto p : buffers) {
                if (pool)
                    cudaFreeAsync(p, nullptr);
                else
                    cudaFree(p);
            }
        }
        // Scratch is owned by this relation. Keep it between the two waves,
        // then release it before solve. Each newly claimed lane calls reset.
        Lane* lanes = nullptr;
        int lane_blocks = 0;
        wave::AnswerCache cache;
        std::unique_ptr<State> wave_storage;
        wave::Queue saved{};
        int saved_origins = 0;
        int device = 0;
        View v;
        std::shared_ptr<sweep::Prefix> prefix;
        std::vector<int> pilot;
        const int* public_indices = nullptr;
        int public_tasks = 0;
        std::shared_ptr<SourcePipeline> sources;
    };
#include "publish.cuh"
    namespace {
        __global__ void reduce_origins(View v, Lane* lanes, int n, wave::Queue q, Counters* counts, Result* results,
                                       Entry* rows, int nr, Event* events, int ne, Stop* stops, int cap) {
            KEPT4_WATCH(wave::Fold);
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            auto& lane = lanes[tid];
            for (;;) {
                int index = atomicAdd(&counts->next, 1);
                if (index >= n)
                    return;
                Walker w{v, lane};
                w.r = results[index];
                if (!w.r.reason)
                    wave::gather(w, q, q.roots[index]);
                auto& r = w.r;
                if (!r.reason) {
                    r.first = atomicAdd(&counts->rows, r.count);
                    r.start = atomicAdd(&counts->events, r.events);
                    r.stop = atomicAdd(&counts->stops, r.stopped);
                    if (r.first + r.count > nr || r.start + r.events > ne || r.stop + r.stopped > cap)
                        r.reason = Space;
                    else {
                        for (int j = 0; j < r.count; ++j)
                            rows[r.first + j] = lane.rows[j];
                        for (int j = 0; j < r.events; ++j)
                            events[r.start + j] = lane.events[j];
                        for (int j = 0; j < r.stopped; ++j)
                            stops[r.stop + j] = lane.stops[j];
                    }
                }
                results[index] = r;
            }
        }
        wave::Packets packets(State& work, int n) {
            return {work.allocate<Vec3>(n), work.allocate<Vec3>(n),          work.allocate<Vec3>(n),
                    work.allocate<Vec2>(n), work.allocate<std::uint64_t>(n), work.allocate<std::uint64_t>(n),
                    work.allocate<Real>(n), work.allocate<int>(n),           work.allocate<int>(n),
                    work.allocate<int>(n),  work.allocate<int>(n),           work.allocate<int>(n),
                    work.allocate<int>(n),  work.allocate<int>(n),           work.allocate<unsigned char>(n)};
        }
        bool batch_enabled() {
            auto* mode = gpu_setting("BOLT_KEPT4_BATCH");
            return mode && *mode == '1';
        }
        // Bound scratch independently of the frontier and reuse it in tiles.
        wave::Queue allocate_wave(State& work, State& state, int n, int ne, int cap) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total));
            free = std::min(free, bolt::arena_budget_bytes());  // the budget, not the card's free memory
            wave::Queue q{};
            auto* cooperative = gpu_setting("BOLT_KEPT4_ROWS");
            q.cooperative = cooperative && *cooperative == '1';
            auto* compact = std::getenv("BOLT_KEPT4_COMPACT");
            q.compact = compact && *compact == '1';
#ifdef BOLT_KEPT4_COUNTERS
            if (auto* hw = std::getenv("BOLT_KEPT4_HW"); hw && *hw == '1') {
                q.stats = work.allocate<wave::Stat>(wave::PhaseCount);
                check(cudaMemset(q.stats, 0, wave::PhaseCount * sizeof(wave::Stat)));
            }
#endif
            const char* reuse = std::getenv("BOLT_KEPT4_REUSE");
            if (reuse && *reuse == '1' && ne && !state.cache.size) {
                auto& cache = state.cache;
                cache.size = unsigned(std::min(size_t(n) * 64, free / (10 * (sizeof(wave::Memo) + sizeof(int)))));
                if (cache.size) {
                    cache.entries = state.allocate<wave::Memo>(cache.size);
                    cache.occupied = state.allocate<int>(cache.size);
                    check(cudaMemset(cache.occupied, 0, sizeof(int) * cache.size));
                    check(cudaMemGetInfo(&free, &total));
                    free = std::min(free, bolt::arena_budget_bytes());
                }
            }
            q.cache = state.cache;
            q.capacity = int(std::min(size_t(n) * 24, free / (16 * 2 * sizeof(Packet))));
            const char* wide = gpu_setting("BOLT_KEPT4_TILE", "2");
            size_t divisor = wide && *wide == '1' ? 4 : 6;
            q.slots = int(std::min(size_t(q.capacity), free / (divisor * sizeof(wave::Scratch))));
            q.node_limit = int(std::min(size_t(n) * 384, free / (5 * sizeof(wave::Node))));
            q.row_limit = int(std::min(size_t(n) * 4096, free / (4 * sizeof(Entry))));
            if (batch_enabled()) {
                // Raw rows last until fold, unlike scratch, which is reused
                // after each tile. Trade excess node capacity for row space.
                // With pool reuse, the smaller final set can use the space
                // freed by finished pilot origins. Overestimates steal tile
                // space, while underestimates just require another batch.
                const size_t rows_per_origin = ne ? max_rows * 9 / 16 : max_rows * 3 / 4;
                q.node_limit = int(std::min(size_t(n) * 96, free / (8 * sizeof(wave::Node))));
                q.row_limit = int(std::min(size_t(n) * rows_per_origin, free / 16 * 7 / sizeof(Entry)));
            }
            q.event_limit = ne;
            q.stop_limit = cap;
            if (wide && *wide == '2') {
                // Account for the actual scene-specific reservation before
                // apportioning scratch. Leave a third of the balance free.
                const size_t reserved = 2 * size_t(q.capacity) * sizeof(Packet) +
                                        size_t(q.node_limit) * sizeof(wave::Node) +
                                        size_t(q.row_limit) * sizeof(Entry) + size_t(ne) * sizeof(Event) +
                                        size_t(cap) * sizeof(Stop) + n * sizeof(int);
                const size_t stride = sizeof(wave::Scratch) + (wave::Kinds + 3) * sizeof(int);
                if (free > reserved)
                    q.slots = int(std::min(size_t(q.capacity), (free - reserved) / 3 * 2 / stride));
            }
            if (batch_enabled()) {
                // Let the memory-derived tile cover a full frontier when
                // requested. Retain the same row and node retry policy.
                const char* full = std::getenv("BOLT_KEPT4_FULL_TILE");
                if (!full || *full != '1')
                    q.slots = std::min(q.slots, std::max(1, q.capacity / 6));
                if (std::getenv("BOLT_KEPT3_PROFILE"))
                    printf("GPU_KEPT4 pool free=%zu rows=%zu nodes=%zu scratch=%zu frontier=%d\n", free,
                           q.row_limit * sizeof(Entry), q.node_limit * sizeof(wave::Node),
                           q.slots * sizeof(wave::Scratch), q.capacity);
            }
            if (!q.slots || !q.node_limit)
                throw std::runtime_error("GPU_KEPT4 insufficient device scratch");
            const char* cells = gpu_setting("BOLT_KEPT4_CELLS");
            if (cells && *cells == '1') {
                q.histogram = work.allocate<int>(2 * wave::Queue::bins);
                q.sorted = work.allocate<int>(2 * q.slots);
            }
            q.in = packets(work, q.capacity);
            q.out = packets(work, q.capacity);
            q.nodes = work.allocate<wave::Node>(q.node_limit);
            q.roots = work.allocate<int>(n);
            q.ids = work.allocate<int>(wave::Kinds * q.slots);
            q.counts = work.allocate<int>(wave::Kinds);
            q.children = work.allocate<int>(q.slots);
            q.totals = work.allocate<wave::Totals>(1);
            q.scratch = work.allocate<wave::Scratch>(q.slots);
            q.rows = work.allocate<Entry>(q.row_limit);
            q.events = work.allocate<Event>(ne);
            q.stops = work.allocate<Stop>(cap);
            check(cudaMemset(q.totals, 0, sizeof(wave::Totals)));
            return q;
        }
        int traverse(wave::Queue q, View v, Lane* lanes, int blocks, int n, const int* active, Result* result,
                     Counters* counts, Entry* rows, int nr, Event* events, int ne, Stop* stops, int cap, bool profile,
                     bool retry) {
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
#ifdef BOLT_KEPT4_COUNTERS
            State audit;
            wave::Distribution* hist = nullptr;
            if (auto* x = std::getenv("BOLT_KEPT4_AUDIT"); x && *x == '1') {
                hist = audit.allocate<wave::Distribution>(1);
                check(cudaMemset(hist, 0, sizeof(*hist)));
            }
#endif
            auto surface = wave::answer<false>;
            const char* ordinary = gpu_setting("BOLT_KEPT4_ORDINARY");
            const bool separate = ordinary && *ordinary == '1';
            auto roots = v.fogs ? wave::roots<true> : wave::roots<false>;
            auto pass = v.fogs ? wave::finish<wave::Pass, true> : wave::finish<wave::Pass>;
            auto deposit = v.fogs ? wave::finish<wave::Deposit, true> : wave::finish<wave::Deposit>;
#ifdef BOLT_KEPT4_BOUNDS
            if (auto* bounded = gpu_setting("BOLT_KEPT4_OCC"); bounded && *bounded == '1') {
                auto select = [](auto original, auto alternate) {
                    int before, after;
                    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&before, original, wave::threads, 0));
                    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&after, alternate, wave::threads, 0));
                    return after > before ? alternate : original;
                };
                surface = select(surface, wave::bounded_answer);
                if (!v.fogs)
                    deposit = select(deposit, wave::bounded_deposit);
            }
#endif
            const auto* pairs = gpu_setting("BOLT_KEPT4_PAIRS");
            // Medium rows are inserted after the geometric answer. They
            // cannot use the optional pre-expanded receiver layout.
            const bool flat = !v.fogs && pairs && *pairs == '1';
            if (flat)
                deposit = wave::flat_deposit;
            const char* truncate = std::getenv("BOLT_KEPT4_TRUNCATE");
            q.truncate = truncate && *truncate == '1';
            if (const char* threshold = std::getenv("BOLT_KEPT4_RELATIVE_CUT")) {
                char* end = nullptr;
                float cut = std::strtof(threshold, &end);
                if (end == threshold || *end || !(cut >= 0 && cut < 1))
                    throw std::invalid_argument("BOLT_KEPT4_RELATIVE_CUT must be in [0,1)");
                q.relative_cut = cut;
            }
            roots<<<blocks, 64>>>(v, lanes, active, n, q, result);
            check(cudaGetLastError());
            wave::Totals used{};
            check(cudaMemcpy(&used, q.totals, sizeof(used), cudaMemcpyDeviceToHost));
            auto seeded = Clock::now();
            int waves = 0, peak = 0, tail_limit = 0, tail_threads = wave::threads;
            const char* tail = gpu_setting("BOLT_KEPT4_TAIL", "4");
            if (tail && *tail >= '1' && *tail <= '4') {
                int device, sm, warp;
                check(cudaGetDevice(&device));
                check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
                check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device));
                if (*tail >= '2')
                    tail_threads = warp;
                int scale = *tail == '4' ? 16 : *tail == '3' ? 4 : 1;
                tail_limit = std::min(q.slots, sm * warp * scale);
            }
            const char* departures = std::getenv("BOLT_KEPT4_DEPARTURES");
            const bool grouped = departures && *departures == '1' && q.histogram;
            while (used.next) {
                if (used.next > q.capacity || used.next > q.node_limit - q.base) {
                    if (retry)
                        return -1;
                    // A block may straddle the last valid slot. Do not
                    // consume uninitialized entries from its partial range.
                    check(cudaMemset(result, 0, n * sizeof(Result)));
                    auto fallback = v.fogs ? follow<true> : follow<false>;
                    fallback<<<blocks, 64>>>(v, lanes, n, counts, result, rows, nr, events, ne, stops, cap, active,
                                             nullptr, 0, {}
#ifdef BOLT_KEPT3_CYCLES
                                             ,
                                             nullptr
#endif
                    );
                    check(cudaGetLastError());
                    if (profile)
                        printf("GPU_KEPT4 frontier overflow, replaying pass\n");
                    return waves;
                }
                if (retry && (used.rows > q.row_limit || used.events > q.event_limit || used.stops > q.stop_limit))
                    return -1;
                int size = used.next;
                if (!size)
                    break;
                peak = std::max(size, peak);
                ++waves;
                if (profile)
                    printf("GPU_KEPT4 wave=%d size=%d rows=%d\n", waves, size, used.rows);
                q.target = q.base + size;
                check(cudaMemset(&q.totals->next, 0, sizeof(int)));
                if (size <= tail_limit) {
                    auto finish_tail = v.fogs ? wave::tail<true> : wave::tail<false>;
                    finish_tail<<<(size + tail_threads - 1) / tail_threads, tail_threads>>>(v, q, size);
                    check(cudaGetLastError());
                    check(cudaMemcpy(&used, q.totals, sizeof(used), cudaMemcpyDeviceToHost));
                    if (profile)
                        printf("GPU_KEPT4 tail=%d descendants=%d\n", size, used.next);
                    if (retry && (used.next > q.capacity || used.next > q.node_limit - q.target))
                        return -1;
                    q.base = q.target + used.next;
                    break;
                }
                for (q.offset = 0; q.offset < size; q.offset += q.slots) {
                    int tile = std::min(size - q.offset, q.slots);
                    int grid = (tile + wave::threads - 1) / wave::threads;
                    check(cudaMemset(q.counts, 0, sizeof(int) * wave::Kinds));
                    if (q.histogram)
                        check(cudaMemset(q.histogram, 0, 2 * wave::Queue::bins * sizeof(int)));
                    if (grouped) {
                        wave::classify<true><<<grid, wave::threads>>>(q, tile);
                        wave::prefixes<<<1, wave::Queue::bins>>>(q);
                        wave::group_departures<<<grid, wave::threads>>>(q);
                        // prepare reads sorted and starts the answer histogram.
                        check(cudaMemset(q.histogram, 0, wave::Queue::bins * sizeof(int)));
                        wave::prepare<true, true><<<grid, wave::threads>>>(v, q);
                    } else {
                        wave::classify<false><<<grid, wave::threads>>>(q, tile);
                        wave::prepare<true><<<grid, wave::threads>>>(v, q);
                    }
                    wave::prepare<false><<<grid, wave::threads>>>(v, q);
                    if (q.histogram) {
                        wave::prefixes<<<2, wave::Queue::bins>>>(q);
                        wave::regroup<<<dim3(grid, 2), wave::threads>>>(q);
                    }
                    wave::answer<true><<<grid, wave::threads>>>(v, q);
                    if (separate) {
                        wave::intersect_ordinary<<<grid, wave::threads>>>(v, q);
                        wave::shade_ordinary<<<grid, wave::threads>>>(v, q);
                    } else
                        surface<<<grid, wave::threads>>>(v, q);
                    if (q.cache.size && !v.shares)
                        wave::remember<<<dim3(grid, 2), wave::threads>>>(v, q);
                    pass<<<grid, wave::threads>>>(v, q);
                    if (flat) {
                        constexpr int warps = wave::threads / 32;
                        wave::pairs<<<(tile + warps - 1) / warps, wave::threads>>>(v, q);
                    }
                    deposit<<<grid, wave::threads>>>(v, q);
                    wave::emit<<<grid, wave::threads>>>(q, tile);
#ifdef BOLT_KEPT4_COUNTERS
                    if (hist) {
                        wave::histogram<<<grid, wave::threads>>>(v, q, hist);
                        if (waves == 1 && !q.offset) {
                            int c[wave::Kinds];
                            check(cudaMemcpy(c, q.counts, sizeof(c), cudaMemcpyDeviceToHost));
                            printf(
                                "KEPT4_TILE n=%d tile=%d channel=%d direct=%d glass=%d surface=%d pass=%d deposit=%d\n",
                                n, tile, c[0], c[1], c[2], c[3], c[4], c[5]);
                        }
                    }
#endif
                    check(cudaGetLastError());
                }
                check(cudaMemcpy(&used, q.totals, sizeof(used), cudaMemcpyDeviceToHost));
                q.base = q.target;
                std::swap(q.in, q.out);
            }
            if (retry && (used.rows > q.row_limit || used.events > q.event_limit || used.stops > q.stop_limit))
                return -1;
            auto walked = Clock::now();
            const char* fold = gpu_setting("BOLT_KEPT4_FOLD");
            if (fold && *fold == '1' && !v.tree) {
                const char* crt = std::getenv("BOLT_KEPT4_CRT");
                auto reduce =
                    crt && *crt == '1' ? wave::fold_segments<true, Counters> : wave::fold_segments<false, Counters>;
                reduce<<<std::min(blocks * 16, (n + 3) / 4), 128>>>(lanes, n, q, counts, result, rows, nr, events, ne,
                                                                    stops, cap);
            } else
                reduce_origins<<<blocks, 64>>>(v, lanes, n, q, counts, result, rows, nr, events, ne, stops, cap);
            check(cudaGetLastError());
            if (profile) {
                check(cudaDeviceSynchronize());
                auto ms = [](auto t) { return std::chrono::duration<double, std::milli>(t).count(); };
                printf("GPU_KEPT4 truncated=%d relative_cut=%.7g\n", used.truncated, q.relative_cut);
                printf("GPU_KEPT4 cache=%u hits=%d cells=%d\n", q.cache.size, used.hits, int(q.histogram != nullptr));
                printf("GPU_KEPT4 waves=%d nodes=%d/%d raw=%d/%d peak=%d slots=%d roots_ms=%.3f walk_ms=%.3f "
                       "fold_ms=%.3f\n",
                       waves, q.base, q.node_limit, used.rows, q.row_limit, peak, q.slots, ms(seeded - start),
                       ms(walked - seeded), ms(Clock::now() - walked));
            }
#ifdef BOLT_KEPT4_COUNTERS
            if (hist) {
                wave::Distribution d;
                check(cudaMemcpy(&d, hist, sizeof(d), cudaMemcpyDeviceToHost));
                printf("KEPT4_DIST bins=%llu,%llu,%llu,%llu,%llu,%llu receivers=%llu warp_slots=%llu masks=%llu "
                       "narrow=%llu zerochild=%llu rejected=%llu multi=%llu children=%llu mixed=%llu\n",
                       d.items[0], d.items[1], d.items[2], d.items[3], d.items[4], d.items[5], d.receivers,
                       d.warp_slots, d.masked, d.narrow, d.no_draw, d.rejected, d.many, d.children, d.mixed);
            }
            if (q.stats) {
                std::vector<wave::Stat> stats;
                receive(stats, q.stats, wave::PhaseCount);
                const char* names[] = {"source", "channel", "direct", "glass", "surface",
                                       "pass",   "deposit", "emit",   "fold"};
                for (int k = 0; k < wave::PhaseCount; ++k) {
                    auto s = stats[k];
                    printf("KEPT4_WARP kernel=%s warp_ns=%llu warps=%llu samples=%llu lanes=%llu longest_ns=%llu\n",
                           names[k], s.warp_ns, s.warps, s.groups, s.live, s.tail_ns);
                }
            }
#endif
            return waves;
        }
        __global__ void sample(const answer_kernel::View* views, const Source* input, int n, std::uint64_t stream,
                               const answer_detail::Support::Fragment* fragments, const Vec3* points, Probe* output,
                               AnswerSlot* answers, bool multi_probe) {
            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            for (int i = tid; i < n; i += gridDim.x * blockDim.x)
                output[i] =
                    source_probe(views[input[i].cell], input[i], fragments, points, stream, answers[tid], multi_probe);
        }
    }  // namespace
    // Resolve the first kept kernel on the maps worker's current device.
    // No launch, scene access, or persistent allocation by the caller.
    void preload() {
        const auto start = std::chrono::steady_clock::now();
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, sample));
        if (bolt::kept_wave_fast::requested())
            bolt::kept_wave_fast::preload();
        std::printf("KEPT_PRELOAD active_ms=%.3f\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }

    // Nonnegative values are original non-pass status codes. The complement
    // of a compact slot is negative, and is indexed by the original source.
    // The slot assignment does not alter the subsequent beam order.
    __device__ inline void project_one(int i, const Source& source, const Probe& p, std::uint64_t stream,
                                       const kept_gpu::Cell* cells, int* status, ProjectedSource* passed, int* count) {
        if (p.kind != Pass) {
            status[i] = p.kind;
            return;
        }
        const auto& cell = cells[source.cell];
        auto key = mix64(mix64(0x4c4541564e47ULL ^ stream) ^ std::uint64_t(source.global));
        int slot = atomicAdd(count, 1);
        passed[slot] = {cell.origin + world(cell, p.point),
                        world(cell, p.direction),
                        p.direction,
                        p.st,
                        mix64(key ^ 1ULL),
                        p.out,
                        p.face};
        status[i] = ~slot;
    }

    __global__ void project_sources(const Source* sources, const Probe* probes, int n, std::uint64_t stream,
                                    const kept_gpu::Cell* cells, int* status, ProjectedSource* passed, int* count) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        const auto& p = probes[i];
        project_one(i, sources[i], p, stream, cells, status, passed, count);
    }

    // Per-cell counts never cross a cell boundary. Unit departures use
    // the same significance test as departure_beams; use the existing
    // median quadrants for the pooled positional estimate at every density.
    struct SourceCounts {
        float bins[16];
    };
    struct PieceCounts {
        float bins[4];
    };
    struct CellProbe {
        const SourceGrid* grid;
        const int* outputs;
        const Real* receiver;
        SourceCounts* beam;
        PieceCounts* position;
        int* status;
        ProjectedSource* passed;
        LiveSource* live;
        sweep::PrivateRoot* roots;
        int* count;
        Real cut;
        PrivateExit* exits;
        const Real* reduced;
    };
    struct ProbeJob {
        answer_kernel::View view;
        const answer_detail::Support::Fragment* fragments;
        const Vec3* points;
        const int* leaving;
        const answer_detail::Support::Patch* patches;
        int patch_count, n, cell, global;
        std::uint64_t stream;
        CellProbe q;
    };
    struct ProbeTile {
        int job, first;
    };
    __device__ __forceinline__ void probe_one(int i, int tid, const answer_kernel::View& view,
                                              const answer_detail::Support::Fragment* fragments, const Vec3* points,
                                              const int* leaving, const answer_detail::Support::Patch* patches,
                                              int patch_count, int n, int cell, int global, std::uint64_t stream,
                                              const kept_gpu::Cell* cells, AnswerSlot* answers, CellProbe q) {
        const int p = leaving[i];
        if (p < 0 || p >= patch_count)
            return;
        const auto& patch = patches[p];
        Source source{cell, global + i, i, p, patch.first, patch.last, patch.side, patch.area};
        auto result = source_probe(view, source, fragments, points, stream, answers[tid], true);
        auto draw = stream;
        if (result.kind == Retry) {
            atomicAdd(q.count + 2, 1);
            draw = mix64(stream ^ std::uint64_t(source.global));
            result = source_probe(view, source, fragments, points, draw, answers[tid], true);
        }
        project_one(i, source, result, draw, cells, q.status, q.passed, q.count);
        if (result.kind != Pass)
            return;
        if (q.exits)
            q.exits[~q.status[i]] = {cell, result.out, result.face, i, result.st, result.direction, Real(1)};
        if (q.reduced)
            return;
        const int out = result.out, pc = view.out_ref_piece[out];
        const auto m = q.grid[pc].median;
        const int pos = int(result.st.x >= m.x) + 2 * int(result.st.y >= m.y);
        const auto& frame = view.faces[result.face].frame;
        const auto d =
            answer_kernel::disc_to_square({dot(result.direction, frame.t1), dot(result.direction, frame.t2)});
        const int square = out - view.out_group_first[pc];
        const int dir = int(d.x * view.K - square % view.K >= 0.5f) + 2 * int(d.y * view.K - square / view.K >= 0.5f);
        atomicAdd(&q.position[pc].bins[pos], 1.f);
        atomicAdd(&q.beam[out].bins[pos + 4 * dir], 1.f);
    }
    __global__ void probe_cell(answer_kernel::View view, const answer_detail::Support::Fragment* fragments,
                               const Vec3* points, const int* leaving, const answer_detail::Support::Patch* patches,
                               int patch_count, int n, int cell, int global, std::uint64_t stream,
                               const kept_gpu::Cell* cells, AnswerSlot* answers, CellProbe q) {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        for (int i = tid; i < n; i += blockDim.x * gridDim.x)
            probe_one(i, tid, view, fragments, points, leaving, patches, patch_count, n, cell, global, stream, cells,
                      answers, q);
    }
    // Each tile stays inside one cell. The fixed worker grid reuses the
    // answer slots across all cells, including the short final tiles.
    __global__ void probe_tiles(const ProbeJob* jobs, const ProbeTile* tiles, int count, const kept_gpu::Cell* cells,
                                AnswerSlot* answers) {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        for (int z = blockIdx.x; z < count; z += gridDim.x) {
            auto tile = tiles[z];
            const auto& j = jobs[tile.job];
            const int i = tile.first + threadIdx.x;
            if (i < j.n)
                probe_one(i, tid, j.view, j.fragments, j.points, j.leaving, j.patches, j.patch_count, j.n, j.cell,
                          j.global, j.stream, cells, answers, j.q);
        }
    }
    __device__ float private_share(answer_kernel::View view, const ProjectedSource& x, CellProbe q) {
        const float c = q.receiver[x.out];
        if (!(c > 0))
            return 0.f;
        const int pc = view.out_ref_piece[x.out];
        const auto& g = q.grid[pc];
        const auto& beam = q.beam[x.out];
        float folded[4]{}, m[16], sum = 0, total = 0;
        for (int k = 0; k < 16; ++k) {
            m[k] = 0.25f * g.measure[k % 4];
            folded[k % 4] += beam.bins[k];
            sum += beam.bins[k];
        }
        for (int k = 0; k < 4; ++k)
            total += q.position[pc].bins[k];
        const auto pos = unit_spread(q.position[pc].bins, g.measure, 4, total);
        const auto entry = unit_spread(beam.bins, m, 16, sum);
        const auto quarters = unit_spread(folded, g.measure, 4, sum);
        const float direction = entry.carries ? fmaxf(0.f, entry.spread - quarters.spread) : 0.f;
        const float spread = fmaxf((pos.carries ? pos.spread : 0.f) + direction, entry.carries ? entry.spread : 0.f);
        const float a = entry.neff * spread * c;
        if (!(a > 1.f))
            return 0.f;
        const float root = a + c - a * c;
        const float share = 1.f - (root >= 0.f ? (c + sqrtf(root)) / (a + c) : c / (a + c));
        return share;
    }
    __device__ __forceinline__ void emit_private(const answer_kernel::View& view, int n, int cell, CellProbe q, int i) {
        if (i >= n || q.status[i] >= 0)
            return;
        const auto& x = q.passed[~q.status[i]];
        const float share = q.reduced ? q.reduced[x.out] : private_share(view, x, q);
        if (!(share > 0.f))
            return;
        const int at = atomicAdd(q.count + 1, 1);
        q.live[at] = {x, cell, i, share};
        Packet packet{};
        packet.d = x.direction;
        packet.point = x.point;
        packet.w = {share, share, share};
        packet.st = x.st;
        packet.key = x.key;
        packet.cut = q.cut;
        packet.cell = cell;
        packet.face = x.face;
        q.roots[at] = {packet, q.outputs[x.out]};
    }
    __global__ void private_roots(answer_kernel::View view, int n, int cell, CellProbe q) {
        emit_private(view, n, cell, q, blockIdx.x * blockDim.x + threadIdx.x);
    }
    __global__ void emit_tiles(const ProbeJob* jobs, const ProbeTile* tiles) {
        const auto tile = tiles[blockIdx.x];
        const auto& j = jobs[tile.job];
        emit_private(j.view, j.n, j.cell, j.q, tile.first + threadIdx.x);
    }
    struct SourcePipeline {
        std::vector<ProbeJob> jobs;
        std::vector<ProbeTile> tiles;
        ProbeJob* device_jobs = nullptr;
        ProbeTile* device_tiles = nullptr;
        SourceCounts* bins = nullptr;
        PieceCounts* positions = nullptr;
        bool tiled = false;
        State work;
        cudaStream_t stream{}, walk{};
        cudaEvent_t ready{}, bound{};
        int *status, *count, total;
        AnswerSlot* answers;
        ProjectedSource* passed;
        LiveSource* live;
        sweep::PrivateRoot* roots;
        int cells = 0, submitted = 0;
        std::vector<std::function<void(const kept_gpu::Cell*)>> stages;
        std::vector<std::function<void()>> continuations;
        PrivateBatch batch{};
        PrivateExit* exits = nullptr;
        explicit SourcePipeline(int n) : total(n) {
            static_assert(Retry == 0);
            if (packing_scene) {
                check(cudaGetDevice(&work.device));
                work.enable_pool();
            }
            status = work.allocate<int>(n);
            count = work.allocate<int>(3);
            answers = work.allocate<AnswerSlot>(256 * 64);
            passed = work.allocate<ProjectedSource>(n);
            if (packing_scene)
                exits = work.allocate<PrivateExit>(n);
            const char* toggle = std::getenv("BOLT_KEPT_T1");
            tiled = packing_scene && toggle && *toggle == '1';
            live = work.allocate<LiveSource>(n);
            roots = work.allocate<sweep::PrivateRoot>(n);
            if (!packing_scene) {
                check(cudaMemsetAsync(status, 0, n * sizeof(int)));
                check(cudaMemsetAsync(count, 0, 3 * sizeof(int)));
            }
            check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            try {
                check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                if (tiled) {
                    check(cudaStreamCreateWithFlags(&walk, cudaStreamNonBlocking));
                    check(cudaEventCreateWithFlags(&bound, cudaEventDisableTiming));
                }
            } catch (...) {
                if (stream)
                    cudaStreamDestroy(stream);
                if (walk)
                    cudaStreamDestroy(walk);
                cudaEventDestroy(ready);
                throw;
            }
        }
        ~SourcePipeline() {
            if (walk) {
                cudaStreamSynchronize(walk);
                cudaStreamDestroy(walk);
            }
            if (bound)
                cudaEventDestroy(bound);
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            cudaEventDestroy(ready);
        }
    };
    void stage_cell(std::shared_ptr<SourcePipeline>& pipeline, int total, int offset, int n, int cell, int global,
                    std::uint64_t stream, const kept_gpu::Cell* cells, const DeviceAnswerTables& device,
                    const answer_detail::Support& h, const std::vector<SourceGrid>& grid,
                    const std::vector<int>& outputs, const std::vector<Real>& receivers, Real cut,
                    const ShareCell* descriptor) {
        if (!pipeline)
            pipeline = std::make_shared<SourcePipeline>(total);
        auto& p = *pipeline;
        auto [fragments, points, leaving, patches, out] =
            p.work.inputs(h.fragments, h.points, h.leaving, h.patches, outputs);
        auto* g = descriptor ? descriptor->grid : p.work.copy(grid);
        auto* r = descriptor ? descriptor->receiver : p.work.copy(receivers);
        auto* bins = p.tiled ? nullptr : p.work.allocate<SourceCounts>(outputs.size());
        auto* pos = p.tiled ? nullptr : p.work.allocate<PieceCounts>(grid.size());
        CellProbe q{g, out, r, bins, pos, p.status + offset, p.passed, p.live, p.roots, p.count, cut, p.exits, nullptr};
        int out_base = descriptor ? descriptor->out_base : 0;
        const auto view = answer_device_view(device);
        if (p.tiled) {
            for (int i = 0; i < n; i += 64)
                p.tiles.push_back({int(p.jobs.size()), i});
            p.jobs.push_back(
                {view, fragments, points, leaving, patches, int(h.patches.size()), n, cell, global, stream, q});
            ++p.cells;
            p.submitted += n;
            return;
        }
        auto launch = [=, &p, nout = outputs.size(), ngrid = grid.size(),
                       npatch = int(h.patches.size())](const kept_gpu::Cell* cells) mutable {
            if (p.batch.r_o)
                q.reduced = p.batch.r_o + out_base;
            check(cudaMemsetAsync(bins, 0, sizeof(SourceCounts) * nout, p.stream));
            check(cudaMemsetAsync(pos, 0, sizeof(PieceCounts) * ngrid, p.stream));
            probe_cell<<<std::min(256, (n + 63) / 64), 64, 0, p.stream>>>(
                view, fragments, points, leaving, patches, npatch, n, cell, global, stream, cells, p.answers, q);
            check(cudaGetLastError());
        };
        auto emit = [=, &p]() mutable {
            if (p.batch.r_o)
                q.reduced = p.batch.r_o + out_base;
            private_roots<<<(n + 255) / 256, 256, 0, p.stream>>>(view, n, cell, q);
            check(cudaGetLastError());
        };
        if (packing_scene) {
            p.stages.push_back(std::move(launch));
            p.continuations.push_back(std::move(emit));
        } else {
            check(cudaEventRecord(p.ready));
            check(cudaStreamWaitEvent(p.stream, p.ready));
            launch(cells);
            emit();
        }
        ++p.cells;
        p.submitted += n;
    }
    std::vector<LiveSource> finish_cells(State& state, std::shared_ptr<SourcePipeline> owner,
                                         std::vector<int>& status) {
        auto& p = *owner;
        int counts[3];
        check(cudaMemcpyAsync(counts, p.count, sizeof(counts), cudaMemcpyDeviceToHost, p.stream));
        check(cudaStreamSynchronize(p.stream));
        std::vector<LiveSource> live;
        receive(status, p.status, p.total);
        receive(live, p.live, counts[1]);
        std::printf("KEPT_PROJECT cells=%d sources=%d passes=%d roots=%d device_retry=%d missing=%d field_retry=%ld\n",
                    p.cells, p.submitted, counts[0], counts[1], counts[2], p.total - p.submitted,
                    long(std::count(status.begin(), status.end(), int(Retry))) - (p.total - p.submitted));
        if (!p.tiled && p.stages.empty() && state.prefix)
            sweep::attach(*state.prefix, p.roots, counts[1], std::move(owner));
        return live;
    }

    std::vector<Probe> place(const Places& input, std::uint64_t stream, const kept_gpu::Cell* cells,
                             Projections* pack) {
        State work;
        const char* sw = std::getenv("BOLT_KEPT_SWEEP");
        const bool multi_probe = sw && *sw == '1';
        if (multi_probe) {
            check(cudaGetDevice(&work.device));
            work.enable_pool();
        }
        int n = int(input.sources.size());
        if (!n)
            return {};
        auto [views, sources, fragments, points] =
            work.inputs(input.views, input.sources, input.fragments, input.points);
        auto probes = work.allocate<Probe>(n);
        int blocks = std::min(256, (n + 63) / 64);
        auto answers = work.allocate<AnswerSlot>(64 * blocks);
        const auto start = std::chrono::steady_clock::now();
        sample<<<blocks, 64>>>(views, sources, n, stream, fragments, points, probes, answers, multi_probe);
        check(cudaGetLastError());
        if (std::getenv("BOLT_KEPT3_PROFILE")) {
            check(cudaStreamSynchronize(nullptr));
            std::printf("GPU_KEPT3 sample_ms=%.3f sources=%d\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), n);
        }
        std::vector<Probe> out;
        if (pack) {
            auto* status = work.allocate<int>(n);
            auto* passed = work.allocate<ProjectedSource>(n);
            int* count = work.allocate<int>(1);
            check(cudaMemset(count, 0, sizeof(int)));
            project_sources<<<(n + 255) / 256, 256>>>(sources, probes, n, stream, cells, status, passed, count);
            check(cudaGetLastError());
            int size;
            check(kept_copy(&size, count, sizeof(int), cudaMemcpyDeviceToHost));
            receive(pack->status, status, n);
            receive(pack->passed, passed, size);
            std::printf("KEPT_PROJECT sources=%d passes=%d\n", n, size);
        } else
            receive(out, probes, n);
        return out;
    }
    void accept_device_rows(State& s, bool on) { s.device_rows = on; }
    bool accepts_device_rows(const State& s) { return s.device_rows; }
    std::shared_ptr<State> upload(const Input& in) {
        auto s = std::make_shared<State>();
        s->device_rows = accept_device_relation;  // the caller's choice now; start_pilot states it again where the pass starts on another thread
        s->split = in.split;
        s->entry_count = in.entry_count;
        check(cudaGetDevice(&s->device));
        s->enable_pool();
        auto [cells, map, seeds, origins, fan, departures, fogs, boxes] =
            s->inputs(in.cells, in.map, in.seeds, in.origins, in.fan, in.departures, in.fogs, in.boxes);
        s->v = {in.cfg, in.geometry, cells, map, seeds, origins, fan, departures};
        s->v.fogs = fogs;
        s->v.boxes = boxes;
        s->v.packed_route = in.packed_route;
        return s;
    }
    int current_device() {
        int device;
        check(cudaGetDevice(&device));
        return device;
    }
    void select_device(int device) {
        check(cudaSetDevice(device));
    }
    // The start-up of the kept relation that does not depend on a scene, for a thread of its own beside the host's work before the solve:
    // the context (and with CUDA_MODULE_LOADING=EAGER set before it, every module of the process) and the sweep's constant state.
    void prepare_device(int device) {
        check(cudaSetDevice(device));
        check(cudaFree(nullptr));
        sweep::prepare();
    }
    void start_public(State& s, const std::vector<int>& active) {
        if (active.empty() || active.size() > size_t(INT_MAX / 96))
            return;
        const int n = int(active.size());
        auto* index = s.copy(active);
        s.lane_blocks = std::min(sweep::root_grid(s.v.fogs != nullptr, std::max(n, 32768)),
                                 std::max(1, int(bolt::lane_budget_bytes() / (64 * sizeof(Lane)))));
        s.lanes = s.allocate<Lane>(s.lane_blocks * 64);
        s.prefix = sweep::start(s.v, s.lanes, s.lane_blocks, n, index, s.pool ? s.pool->handle : nullptr);
    }
    void append_private(State& s, const std::vector<Origin>& tasks, const std::vector<Departure>& departures) {
        // Publication and the final pass both consume the complete index space.
        auto [origins, exits] = s.inputs(tasks, departures);
        s.v.origins = origins;
        s.v.departures = exits;
    }
    __global__ void index_departures(const LiveSource* live, const int* count, const Meta* cells, const int* map,
                                     Origin* origins, Departure* departures, int* active, Real cut, int tasks) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= *count)
            return;
        const auto& r = live[i];
        const auto& x = r.exit;
        const Colour weight{r.share, r.share, r.share};
        origins[tasks + i] = {r.cell, cells[r.cell].base + r.local, -2, i, i + 1, weight, {}};
        departures[i] = {x.point, x.direction, weight, x.st, x.key, cut, x.face, map[cells[r.cell].out + x.out], false};
        active[i] = tasks + i;
    }
    void plan_probes(int cells, int total) {
        packing_scene->plan(sizeof(ProbeJob) * cells);
        packing_scene->plan(sizeof(ProbeTile) * (cells + size_t(total) / 64));
    }
    void prepare_pilot(State& s, const std::vector<int>& active, int tasks, std::shared_ptr<SourcePipeline> sources,
                       const std::vector<ShareCell>& cells) {
        s.pilot = active;
        s.public_tasks = tasks;
        s.public_indices = packing_scene->put(active);
        const auto& last = cells.back();
        const int pieces = last.piece_base + last.piece_count, outs = last.out_base + last.out_count;
        const char* reduce = std::getenv("BOLT_PRIVATE_REDUCTION");
        const bool reduced = reduce && *reduce == '1' && pieces && outs;
        sources->batch = {s.v.cells,
                          packing_scene->put(cells),
                          sources->exits,
                          sources->count,
                          sources->total,
                          int(cells.size()),
                          pieces,
                          outs,
                          reduced ? s.allocate<Real>(outs) : nullptr,
                          nullptr};
        if (reduced) {
            const auto bytes = private_workspace_bytes(sources->total, pieces, outs);
            sources->batch.workspace = s.allocate<char>(bytes);
            std::printf("KEPT_PRIVATE_REDUCTION capacity=%d pieces=%d outputs=%d workspace=%zu\n", sources->total,
                        pieces, outs, bytes);
        }
        if (sources->tiled) {
            auto& p = *sources;
            p.bins = s.allocate<SourceCounts>(outs);
            p.positions = s.allocate<PieceCounts>(pieces);
            for (auto& j : p.jobs) {
                const auto& c = cells[j.cell];
                j.q.beam = p.bins + c.out_base;
                j.q.position = p.positions + c.piece_base;
                if (reduced)
                    j.q.reduced = p.batch.r_o + c.out_base;
            }
            p.device_jobs = packing_scene->put(p.jobs);
            p.device_tiles = packing_scene->put(p.tiles);
        }
        s.sources = std::move(sources);
        s.lane_blocks = std::min(sweep::root_grid(s.v.fogs != nullptr, std::max(32768, int(active.size()))),
                                 std::max(1, int(bolt::lane_budget_bytes() / (64 * sizeof(Lane)))));
        s.lanes = s.allocate<Lane>(s.lane_blocks * 64);
    }
    Output launch_pilot(State& s, kept_gpu::Geometry geometry, cudaEvent_t ready, const Estimate& estimate,
                        const std::function<void()>& staged) {
        check(cudaSetDevice(s.device));
        s.v.geo = geometry;
        auto& p = *s.sources;
        check(cudaStreamWaitEvent(p.stream, ready));
        check(cudaMemsetAsync(p.status, 0, p.total * sizeof(int), p.stream));
        check(cudaMemsetAsync(p.count, 0, 3 * sizeof(int), p.stream));
        if (p.batch.r_o)
            check(cudaMemsetAsync(p.batch.r_o, 0, p.batch.out_count * sizeof(Real), p.stream));
        if (p.tiled) {
            check(cudaMemsetAsync(p.bins, 0, sizeof(SourceCounts) * p.batch.out_count, p.stream));
            check(cudaMemsetAsync(p.positions, 0, sizeof(PieceCounts) * p.batch.piece_count, p.stream));
            probe_tiles<<<std::min(256, int(p.tiles.size())), 64, 0, p.stream>>>(
                p.device_jobs, p.device_tiles, int(p.tiles.size()), geometry.cells, p.answers);
            check(cudaGetLastError());
        }
        for (auto& stage : p.stages)
            stage(geometry.cells);
        if (p.batch.r_o)
            reduce_private(p.batch, p.stream);
        if (p.tiled) {
            emit_tiles<<<p.tiles.size(), 64, 0, p.stream>>>(p.device_jobs, p.device_tiles);
            check(cudaGetLastError());
        }
        for (auto& emit : p.continuations)
            emit();
        check(cudaEventRecord(p.ready, p.stream));
        check(cudaStreamWaitEvent(nullptr, ready));
        s.prefix = sweep::direct_roots(p.roots, p.count + 1, int(s.pilot.size()), s.public_tasks, p.ready);
        if (p.tiled)
            sweep::on_roots(*s.prefix, staged, p.walk, p.bound);
        else
            staged();
        std::vector<Real> initial;
        if (estimate)
            initial.resize(p.batch.piece_count);
        return run(s, s.pilot, initial, [](const auto&) {}, estimate);
    }
    Output run(State& s, const std::vector<int>& active, const std::vector<Real>& shares, const Ready& notify,
               const Estimate& estimate) {
        const bool direct = s.sources && &active == &s.pilot;
        int n = int(active.size()) + (direct ? s.sources->total : 0);
        Output out;
        if (!n) {
            notify(out.results);
            return out;
        }
        check(cudaSetDevice(s.device));
        KeptArenaScope scope(s.pool ? s.pool->binding : nullptr);
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
        const auto start = Clock::now();
        State work;
        work.pool = s.pool;
        View v = s.v;
        const auto* survey_flag = std::getenv("BOLT_KEPT_SWEEP_DEVICE_SHARES");
        const bool on_device = direct && estimate && survey_flag && *survey_flag == '1';
        auto* device_shares = direct && estimate ? work.allocate<Real>(shares.size()) : work.copy(shares);
        if (direct && estimate)
            check(cudaMemsetAsync(device_shares, 0, shares.size() * sizeof(Real)));
        v.shares = device_shares;
        const char* tree = std::getenv("BOLT_KEPT3_TREE");
        v.tree = tree && *tree == '1';
        const char* dev_pub_env = std::getenv("BOLT_KEPT_DEVICE_PUBLISH");
        const char* sw_env = std::getenv("BOLT_KEPT_SWEEP");
        // Rows are left on the device (no host payload) only for a caller that takes the device's relation (device_relation.hpp).
        const bool dev_pub = ((dev_pub_env && *dev_pub_env == '1') || (sw_env && *sw_env == '1')) && s.device_rows;
        int* indices = nullptr;
        if (dev_pub) {
            if (s.pool) {
                check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&indices), size_t(n) * sizeof(int),
                                              s.pool->handle, nullptr));
                out.device_active.reset(indices, [pool = s.pool](int* ptr) { cudaFreeAsync(ptr, nullptr); });
            } else {
                check(cudaMalloc(&indices, size_t(n) * sizeof(int)));
                out.device_active.reset(indices, [](int* ptr) { cudaFree(ptr); });
            }
            if (direct) {
                auto& p = *s.sources;
                auto* all = s.allocate<Origin>(s.public_tasks + p.total);
                auto* exits = s.allocate<Departure>(p.total);
                check(
                    cudaMemcpyAsync(indices, s.public_indices, active.size() * sizeof(int), cudaMemcpyDeviceToDevice));
                check(cudaMemcpyAsync(all, v.origins, s.public_tasks * sizeof(Origin), cudaMemcpyDeviceToDevice));
                check(cudaEventRecord(p.ready, nullptr));
                check(cudaStreamWaitEvent(p.stream, p.ready));
                index_departures<<<(p.total + 255) / 256, 256, 0, p.stream>>>(p.live, p.count + 1, v.cells, v.map, all,
                                                                              exits, indices + active.size(), v.cfg.cut,
                                                                              s.public_tasks);
                check(cudaGetLastError());
                check(cudaEventRecord(p.ready, p.stream));
                v.origins = s.v.origins = all;
                v.departures = s.v.departures = exits;
            } else
                check(
                    kept_copy_async(indices, active.data(), size_t(n) * sizeof(int), cudaMemcpyHostToDevice, nullptr));
            out.device_all_origins = v.origins;
        } else {
            indices = work.copy(active);
        }
        const int cap = n * 2;
        Stop* stops = work.allocate<Stop>(cap);
        // Refill a bounded set of workers, sized by this kernel's actual
        // occupancy. Avoid reserving a large stack for every scene origin.
        int device, sm, per;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        // A split queue owns global scratch and cannot use the fused
        // kernel's shared hash heads or per-lane clock instrumentation.
#ifdef BOLT_KEPT3_CYCLES
        const bool split_walk = false;
#else
        const bool split_walk = s.split;
#endif
        const auto kernel = v.fogs ? follow<true> : follow<false>;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, 64, 0));
        // Keep the original global heads across segmented launches. Tree
        // mode also depends on the original number of collision buckets.
        const char* shared = std::getenv("BOLT_KEPT3_SHARED");
        const char* slicing = std::getenv("BOLT_KEPT3_SEGMENT");
        if (!split_walk && shared && *shared == '1' && !v.tree && !(slicing && std::atoi(slicing) > 0)) {
            for (int count : {256, 128}) {
                int resident = 0;
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, 64, count * 64 * sizeof(short)));
                if (resident >= per && resident > 0) {
                    v.shared_bins = count;
                    break;
                }
            }
        }
        const size_t shared_bytes = v.shared_bins * 64 * sizeof(short);
        int blocks = std::min({512, sm * std::max(1, per), (n + 63) / 64});
        // The second wave has already dropped the short replayable
        // columns. Give the remaining long paths a larger result pool.
        const int per_origin = (shares.empty() ? 96 : 448) * (v.tree ? 2 : 1);
        if (n > INT_MAX / per_origin)
            throw std::overflow_error("GPU_KEPT3 result pool exceeds 32-bit indexing");
        const bool sweep_pass = split_walk && !v.tree && sweep::requested();
        int nr = n * per_origin;
        const int ne = shares.empty() ? n * 24 : 0;
        if (sweep_pass) {
            // The rows of the fold are at most its triples: size them from the roots (public roots and an allowance for
            // the private ones; n holds slots that never walk) and a share of the arena's budget, as the sweep does.
            const long long pub = direct ? (long long)active.size() : n;
            const long long roots = direct ? std::min<long long>(n, pub + std::max<long long>(2048, pub / 4)) : n;
            const long long by_roots = (long long)bolt::scope_env_number("BOLT_SCOPE_TRIPLES_PER_ROOT", 384) * roots;
            const long long by_budget = (long long)(bolt::arena_budget_bytes() / 100 * 6 / sizeof(Entry));
            nr = int(std::min({(long long)nr, by_roots, by_budget}));
        }
        if (!s.lanes) {
            s.lane_blocks = std::min(blocks, std::max(1, int(bolt::lane_budget_bytes() / (64 * sizeof(Lane)))));
            s.lanes = s.allocate<Lane>(s.lane_blocks * 64);
        }
        blocks = std::min(blocks, s.lane_blocks);
        Lane* lanes = s.lanes;
        Result* result = nullptr;
        if (dev_pub) {
            if (s.pool) {
                check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&result), size_t(n) * sizeof(Result),
                                              s.pool->handle, nullptr));
                out.device_results.reset(result, [pool = s.pool](Result* ptr) { cudaFreeAsync(ptr, nullptr); });
            } else {
                check(cudaMalloc(&result, size_t(n) * sizeof(Result)));
                out.device_results.reset(result, [](Result* ptr) { cudaFree(ptr); });
            }
        } else {
            result = work.allocate<Result>(n);
        }
        const char* publish = std::getenv("BOLT_KEPT4_DEVICE_G");
        Entry* rows;
        if ((publish && *publish == '1') || dev_pub) {
            if (s.pool) {
                check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&rows), size_t(nr) * sizeof(Entry),
                                              s.pool->handle, nullptr));
                out.device_rows.reset(rows, [pool = s.pool](Entry* ptr) { cudaFreeAsync(ptr, nullptr); });
            } else {
                check(cudaMalloc(&rows, size_t(nr) * sizeof(Entry)));
                out.device_rows.reset(rows, [](Entry* ptr) { cudaFree(ptr); });
            }
        } else {
            rows = work.allocate<Entry>(nr);
        }
        const auto* trim = std::getenv("BOLT_KEPT4_COMPACT");
        const char* aux = std::getenv("BOLT_KEPT4_AUX");
        const bool keep_aux = aux && *aux == '1';
        const bool compact = out.device_rows && (dev_pub || keep_aux || (trim && *trim == '1'));
        auto* host_rows = compact ? work.allocate<Entry>(nr) : nullptr;
        const auto* tail = std::getenv("BOLT_KEPT_SWEEP_T3");
        out.compact_exceptions = direct && estimate && dev_pub && compact && tail && *tail == '1';
        const auto* device_tail = std::getenv("BOLT_KEPT_SWEEP_DEVICE_T3");
        out.device_tail =
            out.compact_exceptions && kept_arena && kept_arena->scene() && device_tail && *device_tail == '1';
        auto* delivery = out.device_tail ? work.allocate<Delivery>(n) : nullptr;
        auto* totals = out.device_tail ? work.allocate<DeliveryCounts>(1) : nullptr;
        auto* slices = compact && !delivery ? work.allocate<HostSlice>(n) : nullptr;
        auto* exceptions = out.compact_exceptions && !delivery ? work.allocate<int>(n) : nullptr;
        auto* host_count = slices ? work.allocate<int>(2) : nullptr;
        if (totals)
            check(cudaMemsetAsync(totals, 0, sizeof(DeliveryCounts)));
        if (host_count)
            check(cudaMemset(host_count, 0, 2 * sizeof(int)));
        const auto* raw = std::getenv("BOLT_KEPT4_EVENT_VIEW");
        const auto* survey = std::getenv("BOLT_KEPT4_SURVEY");
        const bool retain = ne && raw && *raw == '1' && survey && *survey == '1';
        Event* events = retain ? s.allocate<Event>(ne) : work.allocate<Event>(ne);
        if (retain)
            out.event_view = events;
        Counters* counts = work.allocate<Counters>(1);
        check(cudaMemset(counts, 0, sizeof(Counters)));
        auto profile = std::getenv("BOLT_KEPT3_PROFILE") ? work.allocate<Warp>(2 * blocks) : nullptr;
        const char* limit = std::getenv("BOLT_KEPT3_TAIL");
        const int step_limit = limit ? std::atoi(limit) : 0;
        if (profile)
            check(cudaMemset(profile, 0, 2 * blocks * sizeof(Warp)));
        Segment slice;
        const char* setting = std::getenv("BOLT_KEPT3_SEGMENT");
        slice.budget = setting ? std::max(0, std::atoi(setting)) : 0;
        unsigned* order = nullptr;
        void* scratch = nullptr;
        size_t bytes = 0;
        if (slice.budget) {
            slice.count = blocks * 64;
            slice.state = work.allocate<Saved>(slice.count);
            slice.keys = work.allocate<unsigned>(slice.count);
            order = work.allocate<unsigned>(slice.count);
            check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, slice.keys, order, slice.count, Segment::bits, 32));
            scratch = work.allocate<char>(bytes);
        }
#ifdef BOLT_KEPT3_TRAFFIC
        unsigned long long traffic[9]{};
        check(cudaMemcpyToSymbol(kept_bytes, traffic, sizeof(traffic)));
#endif
#ifdef BOLT_KEPT3_CYCLES
        auto detail = work.allocate<Detail>(blocks * 64);
        check(cudaMemset(detail, 0, blocks * 64 * sizeof(Detail)));
#endif
        cudaFuncAttributes attrs{};
        if (profile) {
            check(cudaFuncGetAttributes(&attrs, kernel));
            std::printf("GPU_KEPT3 registers=%d local_bytes=%zu lane_bytes=%zu packet_bytes=%zu answer_bytes=%zu\n",
                        attrs.numRegs, attrs.localSizeBytes, sizeof(Lane), sizeof(Packet), sizeof(AnswerSlot));
        }
        wave::Queue queue{};
        std::future<void> touch;
        // The device sweep replaces the wave traversal and its fold.
        const bool sweeping = split_walk && !v.tree && sweep::requested();
        if (split_walk) {
            const auto* recycle = gpu_setting("BOLT_KEPT4_POOL");
            if (sweeping) {
            } else if (recycle && *recycle == '1') {
                // The final pass normally retains a strict subset of pilot
                // origins. Reset only counters. All payloads are write-first.
                if (s.wave_storage && s.saved_origins >= n && s.saved.event_limit >= ne) {
                    queue = s.saved;
                    check(cudaMemset(queue.totals, 0, sizeof(wave::Totals)));
#ifdef BOLT_KEPT4_COUNTERS
                    if (queue.stats)
                        check(cudaMemset(queue.stats, 0, wave::PhaseCount * sizeof(wave::Stat)));
#endif
                } else {
                    s.wave_storage.reset();
                    s.wave_storage = std::make_unique<State>();
                    s.wave_storage->pool = s.pool;
                    queue = allocate_wave(*s.wave_storage, s, n, ne, cap);
                    s.saved = queue;
                    s.saved_origins = n;
                }
            } else
                queue = allocate_wave(work, s, n, ne, cap);
            const auto* early = gpu_setting("BOLT_KEPT4_TOUCH");
            if (early && *early == '1' && nr) {
                // Hide pageable vector initialization behind the walk.
                // Bound speculation by the scratch reservation. The exact
                // counts are applied by receive after the worker joins.
                int entries =
                    sweeping ? int(size_t(nr) / 16) : int(std::min(size_t(nr) * 5 / 8, size_t(queue.row_limit) / 8));
                touch = std::async(std::launch::async, [&out, entries, ne, retain] {
                    out.rows.resize(entries);
                    if (!retain)
                        out.events.resize(ne);
                });
            }
        }
        const auto ready = Clock::now();
        Counters used{};
        const char* stage = std::getenv("BOLT_KEPT3_STAGE");
        const bool prefill = stage && *stage == '1';
        double touch_ms = 0;
        int waves = 0, grid = blocks;
        double regroup = 0;
        if (estimate && !sweeping)
            throw std::runtime_error("A deferred survey requires the device sweep");
        if (sweeping) {
            sweep::Resume resume;
            DeviceSurvey survey{};
            if (on_device)
                survey = {s.sources->batch.cells, int(shares.size()), device_shares};
            else if (estimate) {
                resume = [&](EventBatch& batch) {
                    const auto updated = estimate(batch);
                    if (updated.size() != shares.size())
                        throw std::runtime_error("Deferred share table size differs from uploaded geometry");
                    check(cudaMemcpy(device_shares, updated.data(), updated.size() * sizeof(Real),
                                     cudaMemcpyHostToDevice));
                };
            }
            const auto pass = sweep::run_pass(v, lanes, blocks * 64, n, indices, result, rows, nr, events, ne, stops,
                                              cap, s.pool ? s.pool->handle : nullptr, profile != nullptr, resume,
                                              survey, std::move(s.prefix));
            if (direct)
                n = pass.active_count;
            used.rows = out.folded_rows = pass.rows;
            used.events = pass.events;
            used.stops = pass.stops;
            waves = pass.rounds;
        } else if (split_walk) {
            const bool batch = batch_enabled();
            // Estimate the initial partition from log capacity. On overflow,
            // retry only the current range, before reduce_origins publishes
            // anything. Completed batches keep their final row offsets.
            int chunk = n;
            if (batch) {
                int demand = shares.empty() ? max_rows * 3 / 8 : max_rows * 3 / 4;
                int visits = shares.empty() ? 64 : 96;
                int fit = std::max(1, std::min(queue.row_limit / demand, queue.node_limit / visits));
                int parts = 1 + (n - 1) / fit;
                chunk = 1 + (n - 1) / parts;
            }
            for (int first = 0; first < n;) {
                int length = std::min(n - first, chunk);
                if (batch) {
                    check(cudaMemset(queue.totals, 0, sizeof(wave::Totals)));
                    check(cudaMemset(&counts->next, 0, sizeof(int)));
                }
                int count = traverse(queue, v, lanes, blocks, length, indices + first, result + first, counts, rows, nr,
                                     events, ne, stops, cap, profile != nullptr, batch && length > 1);
                if (batch && profile)
                    printf("GPU_KEPT4 batch first=%d n=%d waves=%d\n", first, length, count);
                if (count < 0) {
                    chunk = (length + 1) / 2;
                    continue;
                }
                waves += count;
                first += length;
            }
            check(cudaMemcpy(&used, counts, sizeof(used), cudaMemcpyDeviceToHost));
        } else {
            do {
                ++waves;
                kernel<<<grid, 64, shared_bytes>>>(v, lanes, n, counts, result, rows, nr, events, ne, stops, cap,
                                                   indices, profile, step_limit, slice
#ifdef BOLT_KEPT3_CYCLES
                                                   ,
                                                   detail
#endif
                );
                check(cudaGetLastError());
                // The first launch is asynchronous. Fault in the destination
                // pages now while the walk owns the device, up to half the
                // bounded pool. Smaller waves touch only their own allocation.
                if (prefill && waves == 1) {
                    const auto touch = Clock::now();
                    auto prepare = [](auto& target, size_t count) {
                        try {
                            target.reserve(count);
                            target.resize(count / 2);
                        } catch (const std::bad_alloc&) {
                            // Fall back to allocating just the final payload.
                            target = std::decay_t<decltype(target)>{};
                        }
                    };
                    prepare(out.rows, nr);
                    if (!retain)
                        prepare(out.events, ne);
                    prepare(out.results, n);
                    touch_ms = ms(Clock::now() - touch);
                }
                check(cudaMemcpy(&used, counts, sizeof(used), cudaMemcpyDeviceToHost));
                if (!used.live)
                    break;
                const auto begin = Clock::now();
                check(cudaMemset(&counts->live, 0, sizeof(int)));
                auto available = bytes;
                check(cub::DeviceRadixSort::SortKeys(scratch, available, slice.keys, order, grid * 64, Segment::bits,
                                                     32));
                if (profile) {
                    check(cudaStreamSynchronize(nullptr));
                    regroup += ms(Clock::now() - begin);
                }
                slice.count = used.live;
                slice.order = order;
                grid = (used.live + 63) / 64;
            } while (true);
            if (prefill)
                std::printf("GPU_KEPT3 overlapped_touch_ms=%.3f\n", touch_ms);
        }
        if (profile)
            std::printf("GPU_KEPT3 segment=%d waves=%d regroup_ms=%.3f\n", slice.budget, waves, regroup);
        const auto traced = Clock::now();
#ifdef BOLT_KEPT3_CYCLES
        std::vector<Detail> details;
        receive(details, detail, blocks * 64);
        print_detail(details);
#endif
        // A global pool overflow would select CPU recomputations by atomic
        // completion order. Never publish such a mix of reduction orders.
        if (v.tree && (used.rows > nr || used.events > ne || used.stops > cap))
            throw std::runtime_error("GPU_KEPT3_TREE aggregate result pool exceeded");
        // Report complete origins before sorting or transferring row payloads.
        // Results are immutable after follow, even if a segment sort fails.
        if (on_device) {
            // Queue the retry table beside the existing result transfer.
            out.retry_shares.resize(shares.size());
            check(kept_copy_async(out.retry_shares.data(), device_shares, shares.size() * sizeof(Real),
                                  cudaMemcpyDeviceToHost, nullptr));
        }
        if (!delivery)
            receive(out.results, result, n);
#ifdef BOLT_KEPT3_TRAFFIC
        check(cudaMemcpyFromSymbol(traffic, kept_bytes, sizeof(traffic)));
        long long dispatches = 0, steps = 0;
        for (const auto& r : out.results) {
            dispatches += r.dispatched;
            steps += r.steps;
        }
        for (int i = 0; i < 3; ++i)
            std::printf(
                "GPU_KEPT3 traffic=%d dispatches=%lld steps=%lld global_read=%llu local_read=%llu local_write=%llu\n",
                i, dispatches, steps, traffic[3 * i], traffic[3 * i + 1], traffic[3 * i + 2]);
#endif
        notify(out.results);
        const auto notified = Clock::now();
        static_assert(max_rows == 512 * 8);
        order_segments<64, 2, 1><<<n, 64>>>(result, rows);
        check(cudaGetLastError());
        if (profile)
            check(cudaStreamSynchronize(nullptr));
        const auto split = Clock::now();
        order_segments<256, 8, 128><<<n, 256>>>(result, rows);
        check(cudaGetLastError());
        order_segments<512, 8, 2048><<<n, 512>>>(result, rows);
        check(cudaGetLastError());
        if (v.tree) {
            combine_runs<64, 2, 1><<<n, 64>>>(result, rows);
            check(cudaGetLastError());
            combine_runs<256, 8, 128><<<n, 256>>>(result, rows);
            check(cudaGetLastError());
            combine_runs<512, 8, 2048><<<n, 512>>>(result, rows);
            check(cudaGetLastError());
        }
        if (!delivery || profile)
            check(cudaStreamSynchronize(nullptr));
        const auto ordered = Clock::now();
        if (v.tree && !delivery)
            receive(out.results, result, n);
        if (touch.valid())
            touch.get();
        receive(out.stopped, stops, std::min(used.stops, cap));
        if (delivery) {
            const auto* patch_device = std::getenv("BOLT_KEPT_T3_PATCH_DEVICE");
            const bool host_additive = !patch_device || *patch_device != '1' || v.cfg.flight;
            deliver_exceptions<<<(n + 3) / 4, 128>>>(result, n, v.origins, indices, rows, host_rows, delivery, totals,
                                                     host_additive);
            check(cudaGetLastError());
            check(kept_copy(&out.counts, totals, sizeof(DeliveryCounts), cudaMemcpyDeviceToHost));
            receive(out.delivery, delivery, out.counts.exceptions);
            receive(out.rows, host_rows, out.counts.rows);
        } else if (compact) {
            int width;
            check(cudaDeviceGetAttribute(&width, cudaDevAttrWarpSize, device));
            host_slices<<<(n + 3) / 4, 4 * width>>>(result, n, v.origins, indices, rows, host_rows, slices, host_count,
                                                    dev_pub ? -2 : (keep_aux ? s.entry_count : -1), exceptions);
            check(cudaGetLastError());
            int counts[2];
            check(kept_copy(counts, host_count, sizeof(counts), cudaMemcpyDeviceToHost));
            const int payload = counts[0];
            if (exceptions)
                receive(out.exceptions, exceptions, counts[1]);
            receive(out.slices, slices, n);
            receive(out.rows, host_rows, payload);
            std::printf("KEPT_COMPACT rows=%d transferred=%d\n", used.rows, payload);
        } else
            receive(out.rows, rows, std::min(used.rows, nr));
        if (!retain)
            receive(out.events, events, std::min(used.events, ne));
        out.prepare_ms = ms(ready - start);
        out.kernel_ms = ms(traced - ready);
        out.sort_ms = ms(ordered - notified);
        out.receive_ms = ms(Clock::now() - ordered) + ms(notified - traced);
        if (profile && !split_walk) {
            std::vector<Warp> stats;
            receive(stats, profile, 2 * blocks);
            unsigned long long iterations = 0, live = 0, total = 0, longest = 0;
            for (auto w : stats) {
                iterations += w.iterations;
                live += w.live;
                total += w.cycles;
                longest = std::max(longest, w.cycles);
            }
            int limit;
            check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxThreadsPerMultiProcessor, device));
            std::vector<int> steps;
            for (auto r : out.results)
                steps.push_back(r.steps);
            std::sort(steps.begin(), steps.end());
            std::printf("GPU_KEPT3 wave=%s blocks=%d resident_pct=%.1f lanes_pct=%.2f mean_max_cycles=%.4f "
                        "packets=%llu zero=%ld steps_p50=%d steps_p99=%d steps_max=%d small_ms=%.3f large_ms=%.3f\n",
                        shares.empty() ? "pilot" : "final", blocks, 6400. * blocks / (sm * limit),
                        100. * live / (32 * iterations), double(total) / (2 * blocks * longest), live,
                        long(std::count(steps.begin(), steps.end(), 0)), steps[n / 2], steps[99 * n / 100],
                        steps.back(), ms(split - notified), ms(ordered - split));
        }
        return out;
    }
}  // namespace bolt::resident
