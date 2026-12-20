// The pass that drives the sweep kernels (sweep_<part>.cu, sweep_kinds.cu) and the fold of the triples into
// per-origin sorted rows.
#include "sweep_device.cuh"
#include "sweep_kind_launch.cuh"
#include "sweep_pass.hpp"
#include "bolt/unified/scope_budget.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace bolt::resident::sweep {
    namespace {
        __global__ void calibrate(long long* out) {
            long long g0, g1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
            const long long c0 = clock64();
            do
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
            while (g1 - g0 < 2000000);
            out[0] = clock64() - c0;
            out[1] = g1 - g0;
        }

        // Items sorted by origin, and each origin's [first, end) of them.
        template <class T>
        __global__ void items_of(int count, const int* origin, const int* index, const T* in, T* out, int cap,
                                 int* first, int* end) {
            for (int t = global_thread(); t < count; t += gridDim.x * blockDim.x) {
                const int o = origin[t];
                if (t < cap)
                    out[t] = in[index[t]];
                if (!t || origin[t - 1] != o)
                    first[o] = t;
                if (t + 1 == count || origin[t + 1] != o)
                    end[o] = t + 1;
            }
        }

        // Merge equal tags of one 32-entry segment into the warp's hash fold;
        // false when the origin exceeds max_rows (as fold_segments does).
        __device__ inline bool fold_segment(Lane& scratch, int* head, int& count, const Entry* src, int length,
                                            int lane) {
            constexpr unsigned full = ~0u;
            const unsigned bit = 1u << lane;
            const Entry e = lane < length ? src[lane] : Entry{};
            const bool merge = lane < length && e.group() != Straight;
            const unsigned valid = __ballot_sync(full, merge);
            const unsigned peers = __match_any_sync(full, e.tag) & valid;
            const bool owner = lane < length && (!merge || lane == __ffs(peers) - 1);
            const unsigned bin = (e.tag * 0x9e3779b9u) >> 23;
            int pos = -1;
            if (owner && merge)
                for (pos = head[bin]; pos >= 0 && scratch.rows[pos].tag != e.tag; pos = scratch.link[pos]) {
                }
            const bool fresh = owner && pos < 0;
            const unsigned added = __ballot_sync(full, fresh);
            if (count + __popc(added) > max_rows)
                return false;
            if (fresh)
                pos = count + __popc(added & (bit - 1));
            if (fresh && merge)
                scratch.link[pos] = atomicExch(head + bin, pos);
            count += __popc(added);
            Colour sum = e.weight;
            if (owner && !fresh)
                sum = scratch.rows[pos].weight + e.weight;
            if (merge && (peers & (peers - 1)))
                for (unsigned rest = peers & (peers - 1); rest; rest &= rest - 1) {
                    const int i = __ffs(rest) - 1;
                    const Colour w{__shfl_sync(peers, e.weight.x, i), __shfl_sync(peers, e.weight.y, i),
                                   __shfl_sync(peers, e.weight.z, i)};
                    if (owner)
                        sum = sum + w;
                }
            if (owner)
                scratch.rows[pos] = {e.tag, sum};
            __syncwarp();
            return true;
        }

        // One warp folds one origin's blocks of triples into its rows and
        // writes its result; events and stops come sorted by origin.
        __global__ void __launch_bounds__(128)
            fold_origins(Sweep s, Lane* lanes, int* next, Result* results, Entry* rows, int nr, int* placed,
                         const int* ef, const int* ee, int ne, const int* sf, const int* se, int cap) {
            constexpr int warps = 4;
            __shared__ int heads[warps][512];
            const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
            int* head = heads[warp];
            Lane& scratch = lanes[blockIdx.x * warps + warp];
            const int n = s.origin_count;
            for (;;) {
                int i = lane ? 0 : atomicAdd(next, 1);
                i = __shfl_sync(~0u, i, 0);
                if (i >= n)
                    return;
                const auto st = s.origins[i];
                Result r{};
                r.reason = st.reason;
                r.steps = st.steps;
                r.dispatched = st.dispatched;
                r.sample = st.sample;
                r.absorbed = st.absorbed;
                r.cut = st.cut;
                r.unresolved = st.unresolved;
                r.sink = st.sink;
                if (!r.reason) {
                    for (int k = lane; k < 512; k += 32)
                        head[k] = -1;
                    __syncwarp();
                    int count = 0;
                    for (int c = s.head[i]; c >= 0 && !r.reason; c = s.chunks[c].next) {
                        const Chunk block = s.chunks[c];
                        for (int j = 0; j < block.count; j += 32)
                            if (!fold_segment(scratch, head, count, s.triples + block.first + j,
                                              min(32, block.count - j), lane)) {
                                r.reason = Space;
                                break;
                            }
                    }
                    if (!r.reason) {
                        int first = lane ? 0 : atomicAdd(placed, count);
                        first = __shfl_sync(~0u, first, 0);
                        r.first = first;
                        r.count = count;
                        r.events = st.events;
                        r.start = st.events ? ef[i] : 0;
                        r.stopped = st.stops;
                        r.stop = st.stops ? sf[i] : 0;
                        if (first + count > nr || r.stopped > 16 || r.stop + r.stopped > cap ||
                            (st.stops && se[i] - sf[i] != st.stops))
                            r.reason = Space;
                        else if (r.events > max_events || r.start + r.events > ne ||
                                 (st.events && ee[i] - ef[i] != st.events))
                            r.reason = EventLimit;
                        else
                            for (int j = lane; j < count; j += 32)
                                rows[first + j] = scratch.rows[j];
                    }
                }
                if (!lane)
                    results[i] = r;
                __syncwarp();
            }
        }

        // Stream-ordered scratch of one pass, from the binding's pool if any.
        struct Arena {
            cudaMemPool_t pool;
            std::vector<void*> blocks;
            template <class T> T* get(size_t n) {
                if (!n)
                    return nullptr;
                void* p = nullptr;
                if (pool)
                    bolt::note_pool_alloc("sweep arena", n * sizeof(T));
                if (pool)
                    check(cudaMallocFromPoolAsync(&p, n * sizeof(T), pool, nullptr));
                else
                    check(cudaMallocAsync(&p, n * sizeof(T), nullptr));
                blocks.push_back(p);
                return static_cast<T*>(p);
            }
            void clear() {
                for (auto p : blocks)
                    cudaFreeAsync(p, nullptr);
                blocks.clear();
            }
            ~Arena() { clear(); }
        };

        size_t aligned_bytes(size_t bytes, size_t alignment) {
            return (bytes + alignment - 1) / alignment * alignment;
        }

        int bit_width(int n) {
            return std::max(1, int(std::bit_width(unsigned(n))));
        }

        struct SortPlan {
            int count;
            int end_bit;
            size_t temp_bytes = 0;

            SortPlan(int count, int n, const int* origin) : count(count), end_bit(bit_width(n)) {
                if (count)
                    check(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, origin, static_cast<int*>(nullptr),
                                                          static_cast<const int*>(nullptr), static_cast<int*>(nullptr),
                                                          count, 0, end_bit));
            }
            size_t indices_at() const { return aligned_bytes(temp_bytes, alignof(int)); }
            size_t bytes() const { return indices_at() + 3 * size_t(count) * sizeof(int); }
        };

        Beams beams(Arena& a, int n) {
            return {a.get<Vec3>(n),          a.get<Vec3>(n),          a.get<Colour>(n), a.get<Vec2>(n),
                    a.get<std::uint64_t>(n), a.get<std::uint64_t>(n), a.get<Real>(n),   a.get<int>(n),
                    a.get<int>(n),           a.get<int>(n),           a.get<int>(n),    a.get<int>(n),
                    a.get<int>(n),           a.get<int>(n),           a.get<int>(n),    a.get<unsigned char>(n)};
        }

        template <class K> int resident_grid(K kernel, int block, int sm, int cap) {
            int per = 0;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, block, 0));
            return std::max(1, std::min(cap, sm * std::max(1, per)));
        }

        __global__ void iota(int count, int* out) {
            for (int t = global_thread(); t < count; t += gridDim.x * blockDim.x)
                out[t] = t;
        }

        template <class Out>
        void sort_items(Arena& a, SortPlan plan, const int* origin, const Out* in, Out* out, int cap, int* first,
                        int* end, char* workspace = nullptr) {
            const int count = plan.count;
            if (!count)
                return;
            auto* keys = workspace ? reinterpret_cast<int*>(workspace + plan.indices_at()) : a.get<int>(count);
            auto* index = workspace ? keys + count : a.get<int>(count);
            auto* input_index = workspace ? index + count : a.get<int>(count);
            const int blocks = std::min(1024, (count + 255) / 256);
            iota<<<blocks, 256>>>(count, input_index);
            void* temp = workspace ? workspace : a.get<char>(plan.temp_bytes);
            check(cub::DeviceRadixSort::SortPairs(temp, plan.temp_bytes, origin, keys, input_index, index, count, 0,
                                                  plan.end_bit));
            items_of<Out><<<blocks, 256>>>(count, keys, index, in, out, cap, first, end);
            check(cudaGetLastError());
        }

        // Every kernel file has its own copy of the state: write them all.
        void set_state(const State& state) {
            set_state_enter(state);
            set_state_mask(state);
            set_state_roots_extended(state);
            set_state_roots_pair(state);
            set_state_roots_plain(state);
            set_state_rounds(state);
            set_state_route(state);
            set_state_wrapped_extended(state);
            set_state_wrapped_plain(state);
        }
    }  // namespace

    bool requested() {
        const char* flag = std::getenv("BOLT_KEPT_SWEEP");
        return flag && *flag == '1';
    }

    // The constant state the kernels read (the chain switch and the roulette's rule) follows from the environment alone: written once
    // per process, by the preparation before the scope when there is one, else by the first pass.
    void write_rule_state() {
        static std::once_flag once;
        std::call_once(once, [] {
            const char* x = std::getenv("BOLT_KEPT_SWEEP_CHAIN");
            const bool on = x && *x == '1';
            set_state({.chain_passes = &on});
            // theta, s0 and q follow from the census (the weight a tail writes against the
            // 8-bit resolution): set once, not tuned.
            Roulette rule{};
            if (const char* r = std::getenv("BOLT_KEPT_ROULETTE"); r && *r == '1') {
                rule.theta = roulette_theta;
                rule.s0 = roulette_s0;
                rule.q = roulette_q;
            }
            set_state({.roulette = &rule});
        });
    }
    void prepare() {
        write_rule_state();
    }

    // A public root writes only the first beam buffer, one ledger and at
    // most one row chunk. Defer the large round and fold allocations until
    // the number of live private departures is known.
    struct Prefix {
        Arena arena;
        Sweep s{};
        cudaStream_t stream{};
        cudaEvent_t ready{};
        std::shared_ptr<SourcePipeline> owner;
        const PrivateRoot* private_roots = nullptr;
        int private_count = 0;
        const int* device_count = nullptr;
        int public_count = 0, public_tasks = 0;
        cudaEvent_t source_ready{};
        std::function<void()> submitted;
        cudaStream_t walk{};
        cudaEvent_t bound{};
        explicit Prefix(cudaMemPool_t pool) : arena{pool, {}} {}
        ~Prefix() {
            if (stream) {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
            if (ready)
                cudaEventDestroy(ready);
        }
    };

    std::shared_ptr<Prefix> direct_roots(const PrivateRoot* roots, const int* count, int public_count, int public_tasks,
                                         cudaEvent_t ready) {
        auto p = std::make_shared<Prefix>(nullptr);
        p->private_roots = roots;
        p->device_count = count;
        p->public_count = public_count;
        p->public_tasks = public_tasks;
        p->source_ready = ready;
        return p;
    }
    void on_roots(Prefix& p, std::function<void()> signal, cudaStream_t stream, cudaEvent_t bound) {
        p.walk = stream;
        p.bound = bound;
        p.submitted = std::move(signal);
    }
    void attach(Prefix& p, const PrivateRoot* roots, int count, std::shared_ptr<SourcePipeline> owner) {
        p.private_roots = roots;
        p.private_count = count;
        p.owner = std::move(owner);
    }
    static __global__ void import_private(Sweep s, const PrivateRoot* roots, int first, int n) {
        int i = global_thread();
        if (i >= n)
            return;
        const auto& r = roots[i];
        s.origins[first + i].dispatched = 1;
        s.beams[0].put(atomicAdd(&s.round->next, 1), r.packet, first + i, r.expected);
    }
    // The device count is consumed in stream order. Host delivery only
    // needs it once the round loop has completed.
    static __global__ void queue_private(Sweep s, const PrivateRoot* roots, const int* count, int first) {
        const int i = global_thread();
        if (i >= *count)
            return;
        const auto& r = roots[i];
        const int slot = atomicAdd(&s.round->next, 1);
        if (slot >= s.capacity) {
            atomicExch(&s.round->overflow, 1);
            fail(s, first + i, Space);
            return;
        }
        s.origins[first + i].dispatched = 1;
        s.beams[0].put(slot, r.packet, first + i, r.expected);
    }
    int root_grid(bool fog, int n) {
        int sm, device;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        return resident_grid(fog ? roots<true> : roots<false>, 64, sm, std::min(512, (n + 63) / 64));
    }
    std::shared_ptr<Prefix> start(const View& v, Lane* lanes, int blocks, int n, const int* active,
                                  cudaMemPool_t pool) {
        auto p = std::make_shared<Prefix>(pool);
        auto& a = p->arena;
        auto& s = p->s;
        s.v = v;
        s.origin_count = n;
        s.capacity = n * 16;  // Walker's bounded home stack
        s.beams[0] = beams(a, s.capacity);
        s.origins = a.get<OriginState>(n);
        s.head = a.get<int>(n);
        s.round = a.get<Round>(1);
        s.triple_cap = n * 96;  // same budget as pilot output, retry on overflow
        s.chunk_cap = n;
        s.triples = a.get<Entry>(s.triple_cap);
        s.chunks = a.get<Chunk>(s.chunk_cap);
        check(cudaMemsetAsync(s.round, 0, sizeof(Round)));
        check(cudaMemsetAsync(s.head, 0xff, n * sizeof(int)));
        check(cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming));
        check(cudaEventRecord(p->ready));
        check(cudaStreamWaitEvent(p->stream, p->ready));
        if (v.fogs)
            roots<true><<<blocks, 64, 0, p->stream>>>(s, lanes, active, n, 0);
        else
            roots<false><<<blocks, 64, 0, p->stream>>>(s, lanes, active, n, 0);
        check(cudaGetLastError());
        return p;
    }
    static __global__ void copy_public(Sweep dst, Sweep src) {
        for (int i = global_thread(); i < src.round->next; i += gridDim.x * blockDim.x) {
            const auto& b = src.beams[0];
            dst.beams[0].put(i, b.get(i), b.origin[i], b.expected[i]);
        }
    }
    static int join(Sweep& s, Prefix& p) {
        auto& src = p.s;
        Round r{};
        check(cudaMemcpyAsync(&r, src.round, offsetof(Round, range), cudaMemcpyDeviceToHost, p.stream));
        check(cudaStreamSynchronize(p.stream));
        const int n = src.origin_count;
        const bool fits = !r.overflow && n + p.private_count <= s.origin_count &&
                          r.next + p.private_count <= s.capacity && r.triples <= s.triple_cap &&
                          r.chunks <= s.chunk_cap;
        std::printf("KEPT_PREROOT public=%d private=%d beams=%d triples=%d reused=%d\n", n, s.origin_count - n, r.next,
                    r.triples, int(fits));
        if (!fits)
            return 0;
        auto copy = [](auto* dst, const auto* src, int count) {
            if (count)
                check(cudaMemcpyAsync(dst, src, size_t(count) * sizeof(*dst), cudaMemcpyDeviceToDevice));
        };
        copy(s.head, src.head, n);
        copy(s.origins, src.origins, n);
        copy(s.triples, src.triples, r.triples);
        copy(s.chunks, src.chunks, r.chunks);
        // Keep parity=1 from the initial round and import only append counters.
        copy(&s.round->next, &src.round->next, 1);
        copy(&s.round->triples, &src.round->triples, 2);
        if (r.next)
            copy_public<<<(r.next + 255) / 256, 256>>>(s, src);
        if (p.private_count)
            import_private<<<(p.private_count + 255) / 256, 256>>>(s, p.private_roots, n, p.private_count);
        check(cudaGetLastError());
        return n + p.private_count;
    }

    PassOut run_pass(const View& v, Lane* lanes, int lane_count, int n, const int* active, Result* results, Entry* rows,
                     int nr, Event* events, int ne, Stop* stops, int cap, cudaMemPool_t pool, bool profile,
                     const Resume& resume, DeviceSurvey survey, std::shared_ptr<Prefix> prefix) {
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
        const auto start = Clock::now();
        PassOut out;
        Arena a{pool, {}};
        const bool device_survey = survey.grids != nullptr;
        const char* workspace_setting = gpu_setting("BOLT_KEPT_SWEEP_WORKSPACE");
        const bool reuse_workspace = workspace_setting && *workspace_setting == '1';
        int device, sm;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        // What the scope's budget leaves for this pass: the arena's share less what its pool holds in use now (the
        // results and rows made before the pass). Never a share of the card's free memory.
        const size_t room = kept_arena ? kept_arena->room_bytes() : bolt::arena_budget_bytes();
        if (std::getenv("BOLT_KEPT_SWEEP_LOG") && kept_arena) {
            size_t reserved = 0, high = 0;
            kept_arena->stats(reserved, high);
            std::printf("KEPT_SWEEP_POOL used_mb=%zu reserved_high_mb=%zu used_high_mb=%zu budget_mb=%zu\n",
                        kept_arena->used_bytes() >> 20, reserved >> 20, high >> 20, bolt::arena_budget_bytes() >> 20);
        }

        Sweep s{};
        s.v = v;
        const auto* timeline = std::getenv("BOLT_KEPT4_TIMELINE");
        s.trace_rounds = timeline && *timeline == '1';
        const char* reuse = std::getenv("BOLT_KEPT_SWEEP_REUSE_ENTRY");
        s.reuse_entry = !reuse || *reuse != '0';
        write_rule_state();
        s.origin_count = n;
        // Every block is sized from the roots of the pass (the public roots and an allowance for the private ones; the
        // origin count n holds slots that never walk) and from what the budget leaves. A beam of a round costs the two
        // beam buffers, its meeting, the order, the law scratch and, with a deferred survey, its frontier copies.
        const bool frontier_copies = bool(resume) || device_survey;
        const bool direct_roots_pass = prefix && prefix->device_count;
        const int roots_bound =
            direct_roots_pass ? int(std::min<long long>(n, (long long)prefix->public_count +
                                                               std::max(2048, prefix->public_count / 4)))
                              : n;
        constexpr int threads_per_visit = 128;
        const int visit_blocks_fit = int(std::max<size_t>(sm, room / 8 / (threads_per_visit * sizeof(Visit))));
        const size_t fixed_bytes = size_t(n) * (sizeof(OriginState) + sizeof(int)) + size_t(ne) * (sizeof(Event) + sizeof(int)) +
                                   size_t(cap) * (sizeof(Stop) + sizeof(int)) +
                                   size_t(visit_blocks_fit) * threads_per_visit * sizeof(Visit);
        const size_t fit = room > fixed_bytes ? room - fixed_bytes : 0;
        // The law scratch of a fat round: a record for each SurfaceLaw event (the beams resumed after a deferred survey are all of
        // them, so as many as the beams: BOLT_SCOPE_LAW_EVENTS_PCT of the capacity, default 100), its groups and its narrow blocks.
        const size_t law_events_pct = bolt::scope_env_number("BOLT_SCOPE_LAW_EVENTS_PCT", 100);
        const size_t law_groups_pct = bolt::scope_env_number("BOLT_SCOPE_LAW_GROUPS_PCT", 150);
        const size_t law_narrow_pct = bolt::scope_env_number("BOLT_SCOPE_LAW_NARROW_PCT", 13);
        const size_t beam_bytes = 2 * sizeof(Packet) + sizeof(Meeting) + 2 * sizeof(int) +
                                  (sizeof(LawGroup) * law_groups_pct + sizeof(LawEvent) * law_events_pct +
                                   sizeof(LawChild) * law::draws * law_narrow_pct) / 100 +
                                  (frontier_copies ? sizeof(Deferred) + sizeof(Event) + sizeof(int) : 0);
        const long long beam_factor = bolt::scope_env_number("BOLT_SCOPE_BEAMS_PER_ROOT", 32);
        const long long triple_factor = bolt::scope_env_number("BOLT_SCOPE_TRIPLES_PER_ROOT", 384);
        s.capacity = int(std::max<long long>(
            2LL * roots_bound, std::min<long long>({beam_factor * roots_bound, (long long)(fit * 17 / 25 / beam_bytes),
                                                    (long long)std::numeric_limits<int>::max() / 2})));
        if (s.capacity < n && !direct_roots_pass)
            s.capacity = n;
        s.beams[0] = beams(a, s.capacity);
        s.beams[1] = beams(a, s.capacity);
        s.meet = a.get<Meeting>(s.capacity);
        s.order = a.get<int>(2 * size_t(s.capacity));
        const int visit_blocks = std::min(resident_grid(v.fogs ? wrapped<true> : wrapped<false>, threads, sm, 65536 / threads),
                                          visit_blocks_fit);
        const size_t visits = size_t(visit_blocks) * threads;
        char* round_workspace = nullptr;
        size_t round_workspace_bytes = 0;
        size_t law_bytes = 0;
        int* law_counts = nullptr;
        {
            // The law flat map: one record a SurfaceLaw event of a round (at most half the live beams), its
            // groups (one a non-split lobe), and the lattice children of its narrow lobes.
            LawScratch law{};
            law.event_cap = int(std::max<long long>(1, (long long)s.capacity * law_events_pct / 100));
            law.group_cap = int(std::max<long long>(1, (long long)s.capacity * law_groups_pct / 100));
            law.narrow_cap = int(std::max<long long>(1, (long long)s.capacity * law_narrow_pct / 100));
            const size_t children = size_t(law.narrow_cap) * law::draws;
            law_bytes = size_t(law.event_cap) * sizeof(LawEvent) + size_t(law.group_cap) * sizeof(LawGroup) +
                        children * sizeof(LawChild);
            if (reuse_workspace) {
                const size_t groups_at = aligned_bytes(size_t(law.event_cap) * sizeof(LawEvent), alignof(LawGroup));
                const size_t children_at =
                    aligned_bytes(groups_at + size_t(law.group_cap) * sizeof(LawGroup), alignof(LawChild));
                round_workspace_bytes = std::max(children_at + children * sizeof(LawChild), visits * sizeof(Visit));
                round_workspace = a.get<char>(round_workspace_bytes);
                law.events = reinterpret_cast<LawEvent*>(round_workspace);
                law.groups = reinterpret_cast<LawGroup*>(round_workspace + groups_at);
                law.narrow = reinterpret_cast<LawChild*>(round_workspace + children_at);
            } else {
                law.events = a.get<LawEvent>(law.event_cap);
                law.groups = a.get<LawGroup>(law.group_cap);
                law.narrow = a.get<LawChild>(children);
            }
            law.counts = a.get<int>(2);
            s.law = a.get<LawScratch>(1);
            check(cudaMemcpyAsync(s.law, &law, sizeof(law), cudaMemcpyHostToDevice, nullptr));
            law_counts = law.counts;
        }
        s.round = a.get<Round>(1);
        s.origins = a.get<OriginState>(n);
        // Triples and their blocks take most of the free memory; the fold
        // works in place in the walk's lanes.
        s.triple_cap = int(std::min<long long>({triple_factor * roots_bound, (long long)(fit * 27 / 100 / sizeof(Entry)),
                                                (long long)std::numeric_limits<int>::max() / 2}));
        s.triples = a.get<Entry>(s.triple_cap);
        // A block of triples holds at least one; the measured scenes make a block of about every six triples (at most a third).
        s.chunk_cap = int(std::min<long long>({(long long)s.triple_cap / 3, (long long)(fit / 20 / sizeof(Chunk))}));
        s.chunks = a.get<Chunk>(s.chunk_cap);
        s.head = a.get<int>(n);
        check(cudaMemsetAsync(s.head, 0xff, n * sizeof(int), nullptr));
        s.event_cap = ne;
        s.events = a.get<Event>(ne);
        s.event_origin = a.get<int>(ne);
        s.stop_cap = cap;
        s.stops = a.get<Stop>(cap);
        s.stop_origin = a.get<int>(cap);
        // The local memory the driver holds for a launch follows the launched
        // kernel's frame; held at the largest frame of the round's kernels it is
        // not resized between them (once a process).
        {
            size_t frame = 0;
            const auto take = [&](const void* f) {
                cudaFuncAttributes at{};
                check(cudaFuncGetAttributes(&at, f));
                frame = std::max(frame, size_t(at.localSizeBytes));
            };
            take(reinterpret_cast<const void*>(wrapped<true>));
            take(reinterpret_cast<const void*>(wrapped<false>));
            take(reinterpret_cast<const void*>(enter<false>));
            take(reinterpret_cast<const void*>(enter<true>));
            take(v.packed_route ? reinterpret_cast<const void*>(route_ordinary<false, true>)
                                : reinterpret_cast<const void*>(route_ordinary<false>));
            take(reinterpret_cast<const void*>(route_ordinary<true>));
            take(reinterpret_cast<const void*>(kind<Pass, false>));
            take(reinterpret_cast<const void*>(kind<Pass, true>));
            take(reinterpret_cast<const void*>(kind<Ended, false>));
            take(reinterpret_cast<const void*>(kind<SurfaceUniform, false>));
            take(reinterpret_cast<const void*>(kind<SurfaceUniform, true>));
            take(reinterpret_cast<const void*>(law_events));
            take(reinterpret_cast<const void*>(law_items));
            take(reinterpret_cast<const void*>(law_finish));
            take(reinterpret_cast<const void*>(kind<SurfaceLaw, true>));
            take(reinterpret_cast<const void*>(kind<GlassEvent, false>));
            take(reinterpret_cast<const void*>(kind<GlassEvent, true>));
            take(reinterpret_cast<const void*>(route_masked));
            size_t limit = 0;
            check(cudaDeviceGetLimit(&limit, cudaLimitStackSize));
            if (limit < frame)
                check(cudaDeviceSetLimit(cudaLimitStackSize, frame));
        }
        // wrapped follows law_finish on the round stream.
        auto* scratch = reuse_workspace ? reinterpret_cast<Visit*>(round_workspace) : a.get<Visit>(visits);
        Arena larger_sort_workspace{pool, {}};
        char* sort_workspace = round_workspace;
        size_t sort_workspace_bytes = round_workspace_bytes;
        const auto sort_space = [&](size_t bytes) -> char* {
            if (!reuse_workspace)
                return nullptr;
            if (bytes > sort_workspace_bytes) {
                larger_sort_workspace.clear();
                sort_workspace = larger_sort_workspace.get<char>(bytes);
                sort_workspace_bytes = bytes;
            }
            return sort_workspace;
        };
        size_t survey_sort_bytes = 0;
        bool collecting = bool(resume);
        const bool frontiers = collecting || device_survey;
        auto* saved = frontiers ? a.get<Deferred>(s.capacity) : nullptr;
        auto* samples_in = frontiers ? a.get<Event>(s.capacity) : nullptr;
        auto* sample_origin = frontiers ? a.get<int>(s.capacity) : nullptr;
        auto* survey_scratch = device_survey ? a.get<char>(survey_workspace_bytes(s.capacity, survey.pieces)) : nullptr;
        const char* interior = std::getenv("BOLT_KEPT_ENTER_INTERIOR");
        const auto scalar_enter = interior && *interior == '1' ? enter<false, true> : enter<false>;
        const int enter_blocks = resident_grid(scalar_enter, threads, sm, 1 << 16);
        const int warp_enter_blocks = resident_grid(enter<true>, threads, sm, 1 << 16);
        const int scatter_blocks = resident_grid(scatter<0, routes>, threads, sm, 1 << 16);

        Round initial{};
        initial.parity = 1;  // roots fill beams[0], the first close makes it live
        check(cudaMemsetAsync(s.round, 0, sizeof(Round), nullptr));
        if (kept_arena)
            check(cudaMemsetAsync(&s.round->parity, 1, 1, nullptr));
        else
            check(cudaMemcpyAsync(s.round, &initial, offsetof(Round, range), cudaMemcpyHostToDevice, nullptr));
        check(cudaMemsetAsync(s.origins, 0, n * sizeof(OriginState), nullptr));
        const int root_blocks = std::max(1, std::min(lane_count / 64, (n + 63) / 64));
        const bool direct = prefix && prefix->device_count;
        const auto* trace = std::getenv("BOLT_KEPT_SWEEP_LOG");
        const bool timed = !device_survey && trace && *trace == '2';
        const auto walk = direct && (device_survey || (resume && !timed)) ? prefix->walk : nullptr;
        // Order the walk after allocation and, for the host survey, after the share upload.
        auto join_inputs = [&] {
            if (walk) {
                check(cudaEventRecord(prefix->bound, nullptr));
                check(cudaStreamWaitEvent(walk, prefix->bound));
            }
        };
        join_inputs();
        const int public_end = direct ? prefix->public_count : n;
        const int begin = prefix && !direct ? join(s, *prefix) : 0;
        if (begin < public_end) {
            if (direct && prefix->submitted && !v.fogs && v.cfg.side == 1)
                paired_roots<<<root_blocks, 64, 0, walk>>>(s, lanes, active, public_end);
            else if (v.fogs)
                roots<true><<<root_blocks, 64, 0, walk>>>(s, lanes, active, public_end, begin);
            else
                roots<false><<<root_blocks, 64, 0, walk>>>(s, lanes, active, public_end, begin);
        }
        check(cudaGetLastError());
        if (direct) {
            // Deposit reads only its own packed descriptions. Give public roots
            // the first slot and let the private producer finish independently.
            if (kept_arena && kept_arena->scene() && kept_arena->scene()->after_roots)
                kept_arena->scene()->after_roots(walk);
            check(cudaStreamWaitEvent(walk, prefix->source_ready));
            queue_private<<<(n - public_end + 255) / 256, 256, 0, walk>>>(s, prefix->private_roots,
                                                                          prefix->device_count, public_end);
            check(cudaGetLastError());
        } else
            prefix.reset();
        if (!device_survey)
            close<false><<<1, 1024, 0, walk>>>(s, cudaGraphConditionalHandle{}, 0);
        check(cudaGetLastError());


        constexpr int limit = 100000;
        const char* kinds_setting = gpu_setting("BOLT_KEPT_SWEEP_KINDS");
        const bool kinds = kinds_setting && *kinds_setting == '1';
        const char* pair = std::getenv("BOLT_KEPT_SWEEP_PAIR_ROUTE");
        s.pair_route = kinds && (!pair || *pair != '0');
        const auto scalar_route = v.packed_route ? route_ordinary<false, true> : route_ordinary<false>;
        const int route_blocks = resident_grid(scalar_route, threads, sm, 1 << 16);
        const int warp_route_blocks = resident_grid(route_ordinary<true>, threads, sm, 1 << 16);
        const int masked_blocks = resident_grid(route_masked, threads, sm, 1 << 16);
        // BOLT_KEPT_SWEEP_WARP=1: rounds that leave the machine idle take a warp a beam.
        const char* warp_setting = std::getenv("BOLT_KEPT_SWEEP_WARP");
        if (warp_setting && *warp_setting == '1') {
            int per_sm = 0;
            check(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
            s.warp_below = sm * per_sm / 32;
        }
        const int pass_blocks = resident_grid(kind<Pass, false>, KindLaunch<Pass>::block, sm, 1 << 16);
        const int warp_pass_blocks = resident_grid(kind<Pass, true>, KindLaunch<Pass>::block, sm, 1 << 16);
        const int ended_blocks = resident_grid(kind<Ended, false>, KindLaunch<Ended>::block, sm, 1 << 16);
        const int uniform_blocks =
            resident_grid(kind<SurfaceUniform, false>, KindLaunch<SurfaceUniform>::block, sm, 1 << 16);
        const int warp_uniform_blocks =
            resident_grid(kind<SurfaceUniform, true>, KindLaunch<SurfaceUniform>::block, sm, 1 << 16);
        const int pair_blocks = resident_grid(kind<GlassEvent, false>, KindLaunch<GlassEvent>::block, sm, 1 << 16);
        const int warp_pair_blocks = resident_grid(kind<GlassEvent, true>, KindLaunch<GlassEvent>::block, sm, 1 << 16);
        const int law_event_blocks = resident_grid(law_events, 256, sm, 1 << 16);
        const int law_item_blocks = resident_grid(law_items, 128, sm, 1 << 16);
        const int law_finish_blocks = resident_grid(law_finish, 256, sm, 1 << 16);
        const int warp_law_blocks = resident_grid(kind<SurfaceLaw, true>, KindLaunch<SurfaceLaw>::block, sm, 1 << 16);
        // Under BOLT_KEPT_SWEEP_LOG=2 the host loop times each kernel of a round.
        static const char* names[] = {"enter", "offsets1", "scatter1", "route", "forward", "offsets2", "scatter2",
                                      "pass",  "ended",    "uniform",  "law",   "pair",    "wrapped",  "close"};
        constexpr int stages = sizeof(names) / sizeof(*names);
        cudaEvent_t marks[stages + 1];
        double stage_ms[2][stages]{};
        if (timed)
            for (auto& e : marks)
                check(cudaEventCreate(&e));
        const char* graph_probe = gpu_setting("BOLT_KEPT_SWEEP_GRAPH");
        const bool probed = timed && !(graph_probe && *graph_probe == '1');
        Probe host_probe{};
        double cycles_per_us = 1;
        if (probed) {
            const size_t c = s.capacity;
            host_probe.enter = a.get<long long>(c);
            host_probe.query = a.get<long long>(c);
            host_probe.trace = a.get<long long>(c);
            host_probe.chain[0] = a.get<long long>(c);
            host_probe.chain[1] = a.get<long long>(c);
            host_probe.work = a.get<int>(c);
            host_probe.children = a.get<int>(c);
            host_probe.rows = a.get<int>(c);
            host_probe.cell = a.get<int>(c);
            host_probe.nodes = a.get<int>(c);
            host_probe.tests = a.get<int>(c);
            host_probe.tree = a.get<int>(c);
            host_probe.cross = a.get<long long>(c);
            host_probe.march = a.get<long long>(c);
            host_probe.split = a.get<long long>(c * splits);
            host_probe.chain_max = a.get<unsigned long long>(1);
            check(cudaMemsetAsync(host_probe.chain[0], 0, c * sizeof(long long), nullptr));
            check(cudaMemsetAsync(host_probe.chain[1], 0, c * sizeof(long long), nullptr));
            check(cudaMemsetAsync(host_probe.chain_max, 0, sizeof(unsigned long long), nullptr));
            set_state({.probe = &host_probe});
            const bool on = true;
            set_state({.probing = &on});
            auto* cal = a.get<long long>(2);
            calibrate<<<1, 1>>>(cal);
            long long hc[2];
            check(cudaMemcpy(hc, cal, sizeof(hc), cudaMemcpyDeviceToHost));
            cycles_per_us = double(hc[0]) / (double(hc[1]) / 1000.0);
        }
        std::vector<long long> pe, pq, pt;
        std::vector<int> pw, pc, pr, pl, pn, ptst, ptr;
        std::vector<long long> px, pm, psp;
        double slow_sum_us[2]{};
        const auto slow_enter_of = [](const std::vector<long long>& e) {
            return int(std::max_element(e.begin(), e.end()) - e.begin());
        };
        auto mark = [&](cudaStream_t stream, int k) {
            if (timed && !stream)
                check(cudaEventRecord(marks[k], stream));
        };
        auto route_launch = [&](cudaStream_t stream) {
            if (v.packed_route)
                route_ordinary<false, true><<<route_blocks, threads, 0, stream>>>(s);
            else
                route_ordinary<false><<<route_blocks, threads, 0, stream>>>(s);
            if (s.warp_below > 0)
                route_ordinary<true><<<warp_route_blocks, threads, 0, stream>>>(s);
        };
        auto pass_launch = [&](cudaStream_t stream) {
            kind<Pass, false><<<pass_blocks, KindLaunch<Pass>::block, 0, stream>>>(s);
            if (s.warp_below > 0)
                kind<Pass, true><<<warp_pass_blocks, KindLaunch<Pass>::block, 0, stream>>>(s);
        };
        auto uniform_launch = [&](cudaStream_t stream) {
            kind<SurfaceUniform, false><<<uniform_blocks, KindLaunch<SurfaceUniform>::block, 0, stream>>>(s);
            if (s.warp_below > 0)
                kind<SurfaceUniform, true><<<warp_uniform_blocks, KindLaunch<SurfaceUniform>::block, 0, stream>>>(s);
        };
        auto law_launch = [&](cudaStream_t stream) {
            // Fat rounds: the flat map (events, items, finish); thin rounds: a warp an event.
            check(cudaMemsetAsync(law_counts, 0, 2 * sizeof(int), stream));
            law_events<<<law_event_blocks, 256, 0, stream>>>(s);
            law_items<<<law_item_blocks, 128, 0, stream>>>(s);
            law_finish<<<law_finish_blocks, 256, 0, stream>>>(s);
            if (s.warp_below > 0)
                kind<SurfaceLaw, true><<<warp_law_blocks, KindLaunch<SurfaceLaw>::block, 0, stream>>>(s);
        };
        auto pair_launch = [&](cudaStream_t stream) {
            kind<GlassEvent, false><<<pair_blocks, KindLaunch<GlassEvent>::block, 0, stream>>>(s);
            if (s.warp_below > 0)
                kind<GlassEvent, true><<<warp_pair_blocks, KindLaunch<GlassEvent>::block, 0, stream>>>(s);
        };
        Round now{};
        auto first_enter =
            direct && frontiers && kept_arena && kept_arena->scene() ? kept_arena->scene()->first_enter : nullptr;
        auto mark_first_enter = [&](cudaStream_t stream) {
            if (first_enter) {
                check(cudaEventRecord(first_enter, stream));
                first_enter = nullptr;
            }
        };
        auto body = [&](cudaStream_t stream, bool collect, bool restore) {
            mark(stream, 0);
            scalar_enter<<<enter_blocks, threads, 0, stream>>>(s);
            if (s.warp_below > 0)
                enter<true><<<warp_enter_blocks, threads, 0, stream>>>(s);
            if (restore)
                resume_hits<<<scatter_blocks, threads, 0, stream>>>(s, saved, sample_origin);
            mark(stream, 1);
            offsets<0, routes><<<1, 1024, 0, stream>>>(s);
            mark(stream, 2);
            scatter<0, routes><<<scatter_blocks, threads, 0, stream>>>(s);
            mark(stream, 3);
            if (kinds)
                route_launch(stream);
            mark(stream, 4);
            // Under the paired route the masked cells have their own route and only fog visits
            // go to the walker step.
            if (s.pair_route) {
                route_masked<<<masked_blocks, threads, 0, stream>>>(s);
                if (v.fogs)
                    forward<RouteFog, routes><<<scatter_blocks, threads, 0, stream>>>(s);
            } else if (kinds)
                forward<RouteGlass, routes><<<scatter_blocks, threads, 0, stream>>>(s);
            else
                forward<RouteOrdinary, routes><<<scatter_blocks, threads, 0, stream>>>(s);
            if (collect)
                defer_hits<<<scatter_blocks, threads, 0, stream>>>(s, saved, samples_in, sample_origin);
            mark(stream, 5);
            offsets<routes, Kinds><<<1, 1024, 0, stream>>>(s);
            mark(stream, 6);
            scatter<routes, Kinds><<<scatter_blocks, threads, 0, stream>>>(s);
            mark(stream, 7);
            if (kinds)
                pass_launch(stream);
            mark(stream, 8);
            if (kinds)
                kind<Ended, false><<<ended_blocks, KindLaunch<Ended>::block, 0, stream>>>(s);
            mark(stream, 9);
            if (kinds)
                uniform_launch(stream);
            mark(stream, 10);
            if (kinds)
                law_launch(stream);
            mark(stream, 11);
            if (s.pair_route)
                pair_launch(stream);
            mark(stream, 12);
            if (v.fogs)
                wrapped<true><<<visit_blocks, threads, 0, stream>>>(s, scratch);
            else if (!s.pair_route)
                wrapped<false><<<visit_blocks, threads, 0, stream>>>(s, scratch);
            mark(stream, 13);
        };
        const char* graph_setting = gpu_setting("BOLT_KEPT_SWEEP_GRAPH");
        Clock::time_point rounds_observed;
        if (direct && prefix->submitted && !device_survey) {
            // The frontier path always enters the initial round. Queue it
            // before competing default-stream deposit and operator uploads.
            if (collecting && !timed) {
                mark_first_enter(walk);
                body(walk, collecting, false);
                close<false><<<1, 1024, 0, walk>>>(s, cudaGraphConditionalHandle{}, limit);
                check(cudaGetLastError());
            }
            prefix->submitted();
        }
        const bool graph = device_survey || (!resume && graph_setting && *graph_setting == '1');
        if (device_survey) {
            cudaStream_t capture;
            check(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking));
            const auto condition = [&](cudaGraph_t g) {
                cudaGraphConditionalHandle handle;
                check(cudaGraphConditionalHandleCreate(&handle, g, 0, cudaGraphCondAssignDefault));
                return handle;
            };
            const auto setup = [&](cudaGraph_t g, auto launch) {
                check(cudaStreamBeginCaptureToGraph(capture, g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
                launch();
                check(cudaStreamEndCapture(capture, &g));
                cudaGraphNode_t node;
                size_t count = 1;
                check(cudaGraphGetNodes(g, &node, &count));
                return node;
            };
            enum class Phase { Collect, Restore, Finish };
            const auto round_node = [&](cudaGraph_t g, cudaGraphNode_t predecessor, cudaGraphConditionalHandle run,
                                        cudaGraphConditionalHandle next, Phase phase) {
                cudaGraphNodeParams params{};
                params.type = cudaGraphNodeTypeConditional;
                params.conditional.handle = run;
                params.conditional.type = phase == Phase::Restore ? cudaGraphCondTypeIf : cudaGraphCondTypeWhile;
                params.conditional.size = 1;
                cudaGraphNode_t node;
                check(cudaGraphAddNode(&node, g, &predecessor, nullptr, 1, &params));
                auto round = params.conditional.phGraph_out[0];
                check(cudaStreamBeginCaptureToGraph(capture, round, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
                body(capture, phase == Phase::Collect, phase == Phase::Restore);
                close<true><<<1, 1024, 0, capture>>>(s, next, limit, phase == Phase::Collect ? fat_round_beams : 0);
                check(cudaStreamEndCapture(capture, &round));
                return node;
            };

            cudaGraph_t phase_a;
            check(cudaGraphCreate(&phase_a, 0));
            const auto collect = condition(phase_a);
            const auto roots_ready = setup(phase_a, [&] { close<true><<<1, 1024, 0, capture>>>(s, collect, limit); });
            round_node(phase_a, roots_ready, collect, collect, Phase::Collect);
            cudaGraphExec_t exec_a;
            check(cudaGraphInstantiate(&exec_a, phase_a, 0));
            mark_first_enter(walk);
            check(cudaGraphLaunch(exec_a, walk));
            if (direct && prefix->submitted)
                prefix->submitted();

            reduce_events(survey, v.cells, samples_in, sample_origin, &s.round->deferred, s.capacity, survey_scratch,
                          walk);

            cudaGraph_t phase_b;
            check(cudaGraphCreate(&phase_b, 0));
            const auto first_round = condition(phase_b), finish = condition(phase_b);
            const auto ready = setup(phase_b, [&] { prepare_resume<<<1, 1, 0, capture>>>(s, first_round, limit); });
            // Restore the deferred hits in the first round, after enter and before the offsets.
            const auto first = round_node(phase_b, ready, first_round, finish, Phase::Restore);
            round_node(phase_b, first, finish, finish, Phase::Finish);
            cudaGraphExec_t exec_b;
            check(cudaGraphInstantiate(&exec_b, phase_b, 0));
            check(cudaGraphLaunch(exec_b, walk));
            if (walk)
                kept_arena->download(&now, s.round, offsetof(Round, range), walk);
            else
                check(kept_copy(&now, s.round, offsetof(Round, range), cudaMemcpyDeviceToHost));
            rounds_observed = Clock::now();
            check(cudaGraphExecDestroy(exec_b));
            check(cudaGraphExecDestroy(exec_a));
            check(cudaGraphDestroy(phase_b));
            check(cudaGraphDestroy(phase_a));
            check(cudaStreamDestroy(capture));
        } else if (graph) {
            // One WHILE node holds the round body; the close kernel sets its
            // condition. The host orders it after the roots and before the fold.
            cudaStream_t stream;
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            cudaGraph_t g;
            check(cudaGraphCreate(&g, 0));
            cudaGraphConditionalHandle handle;
            check(cudaGraphConditionalHandleCreate(&handle, g, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = handle;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            cudaGraphNode_t node;
            check(cudaGraphAddNode(&node, g, nullptr, nullptr, 0, &params));
            cudaGraph_t loop = params.conditional.phGraph_out[0];
            check(cudaStreamBeginCaptureToGraph(stream, loop, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
            body(stream, false, false);
            close<true><<<1, 1024, 0, stream>>>(s, handle, limit);
            check(cudaStreamEndCapture(stream, &loop));
            cudaGraphExec_t exec;
            check(cudaGraphInstantiate(&exec, g, 0));
            check(cudaStreamSynchronize(nullptr));
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(g));
            check(cudaStreamDestroy(stream));
            check(kept_copy(&now, s.round, offsetof(Round, range), cudaMemcpyDeviceToHost));
            rounds_observed = Clock::now();
        } else {
            // Each round ends in a copy, so its wall time is its device time
            // plus one round trip. Rounds above 32k live beams count as fat.
            constexpr int fat = fat_round_beams;
            auto last = Clock::now();
            int size = 0;
            for (;;) {
                if (walk)
                    kept_arena->download(&now, s.round, offsetof(Round, range), walk);
                else
                    check(kept_copy(&now, s.round, offsetof(Round, range), cudaMemcpyDeviceToHost));
                const auto t = Clock::now();
                if (size)
                    (size > fat ? out.fat_ms : out.thin_ms) += ms(t - last);
                (size > fat ? out.fat_rounds : out.thin_rounds) += size > 0;
                last = t;
                // Freeze the survey at the fat/thin transition. Restore the
                // deferred hits beside the still-live beams in the same round.
                if (collecting && (!now.n || (now.rounds > 1 && now.n <= fat))) {
                    const auto begin = Clock::now();
                    collecting = false;
                    const int count = std::min(now.deferred, s.capacity);
                    Arena tmp{pool, {}};
                    auto* events_by_origin = tmp.get<Event>(std::max(1, count));
                    auto* bounds = tmp.get<int>(2 * n);
                    check(cudaMemsetAsync(bounds, 0, 2 * n * sizeof(int), nullptr));
                    const SortPlan sample_sort(count, n, sample_origin);
                    survey_sort_bytes = sample_sort.bytes();
                    sort_items(tmp, sample_sort, sample_origin, samples_in, events_by_origin, count, bounds, bounds + n,
                               sort_space(survey_sort_bytes));
                    std::vector<int> host(2 * n);
                    check(cudaMemcpy(host.data(), bounds, host.size() * sizeof(int), cudaMemcpyDeviceToHost));
                    EventBatch batch;
                    batch.data = events_by_origin;
                    batch.ranges.resize(n);
                    for (int z = 0; z < n; ++z)
                        batch.ranges[z] = {host[z], host[n + z] - host[z], 0, 0, 0, 0};
                    resume(batch);
                    now.resumed = std::min(count, std::max(0, s.capacity - now.n));  // the rest fails its origins (resume_hits)
                    std::printf("SWEEP_FRONTIER rounds=%d live=%d deferred=%d resumed=%d survey_ms=%.3f\n", now.rounds,
                                now.n, now.deferred, now.resumed, ms(Clock::now() - begin));
                    now.n += now.resumed;
                    now.peak = std::max(now.peak, now.n);
                    check(cudaMemcpy(s.round, &now, offsetof(Round, range), cudaMemcpyHostToDevice));
                    join_inputs();
                    last = Clock::now();
                }
                size = now.n;
                if (!now.n || now.rounds >= limit) {
                    rounds_observed = t;
                    break;
                }
                mark_first_enter(walk);
                body(walk, collecting, now.resumed != 0);
                close<false><<<1, 1024, 0, walk>>>(s, cudaGraphConditionalHandle{}, limit);
                check(cudaGetLastError());
                if (timed) {
                    check(cudaEventRecord(marks[stages], nullptr));
                    check(cudaEventSynchronize(marks[stages]));
                    float round_ms[stages];
                    for (int k = 0; k < stages; ++k) {
                        check(cudaEventElapsedTime(&round_ms[k], marks[k], marks[k + 1]));
                        stage_ms[size > fat ? 0 : 1][k] += round_ms[k];
                    }
                    std::printf("KEPT_SWEEP_ROUND pass=%s round=%d live=%d enter=%.3f route=%.3f law=%.3f "
                                "wrapped=%.3f all=%.3f\n",
                                v.shares ? "final" : "pilot", now.rounds, now.n, round_ms[0], round_ms[3], round_ms[10],
                                round_ms[12], [&] {
                                    float t = 0;
                                    for (float x : round_ms)
                                        t += x;
                                    return t;
                                }());
                }
                if (probed) {
                    const int m = size;
                    pe.resize(m), pq.resize(m), pt.resize(m), pw.resize(m), pc.resize(m), pr.resize(m), pl.resize(m);
                    check(cudaMemcpy(pe.data(), host_probe.enter, m * sizeof(long long), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pq.data(), host_probe.query, m * sizeof(long long), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pt.data(), host_probe.trace, m * sizeof(long long), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pw.data(), host_probe.work, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pc.data(), host_probe.children, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pr.data(), host_probe.rows, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pl.data(), host_probe.cell, m * sizeof(int), cudaMemcpyDeviceToHost));
                    pn.resize(m), ptst.resize(m), ptr.resize(m), px.resize(m), pm.resize(m);
                    check(cudaMemcpy(pn.data(), host_probe.nodes, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(ptst.data(), host_probe.tests, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(ptr.data(), host_probe.tree, m * sizeof(int), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(px.data(), host_probe.cross, m * sizeof(long long), cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(pm.data(), host_probe.march, m * sizeof(long long), cudaMemcpyDeviceToHost));
                    psp.resize(size_t(m) * splits);
                    check(cudaMemcpy(psp.data(), host_probe.split, psp.size() * sizeof(long long),
                                     cudaMemcpyDeviceToHost));
                    int slow_route = 0, slow_patch = 0;
                    for (int j = 0; j < m; ++j) {
                        if (psp[size_t(j) * splits + 8] > psp[size_t(slow_route) * splits + 8])
                            slow_route = j;
                        if (psp[size_t(j) * splits + 6] > psp[size_t(slow_patch) * splits + 6])
                            slow_patch = j;
                    }
                    const auto sp = [&](int j, int k) { return double(psp[size_t(j) * splits + k]) / cycles_per_us; };
                    if (size > fat) {
                        const char* branches[] = {"none", "all_fragments", "entry_list", "signs"};
                        const auto branch = [&](int j) { return branches[psp[size_t(j) * splits + patch_branch]]; };
                        const auto candidates = [&](int j) { return psp[size_t(j) * splits + patch_candidates]; };
                        std::printf("KEPT_SWEEP_PATCH pass=%s round=%d live=%d route_branch=%s route_candidates=%lld "
                                    "route_patch_us=%.1f max_branch=%s max_candidates=%lld max_patch_us=%.1f\n",
                                    v.shares ? "final" : "pilot", now.rounds, m, branch(slow_route),
                                    candidates(slow_route), sp(slow_route, 6), branch(slow_patch),
                                    candidates(slow_patch), sp(slow_patch, 6));
                    }
                    std::printf("KEPT_SWEEP_SPLIT pass=%s round=%d live=%d enter: cross=%.1f locate=%.1f rows=%.1f "
                                "sums=%.1f (locate x3: %.1f %.1f %.1f) | route: march=%.1f locate=%.1f "
                                "patch=%.1f record=%.1f total=%.1f\n",
                                v.shares ? "final" : "pilot", now.rounds, m, sp(slow_enter_of(pe), 0),
                                sp(slow_enter_of(pe), 1), sp(slow_enter_of(pe), 2), sp(slow_enter_of(pe), 3),
                                sp(slow_enter_of(pe), 9), sp(slow_enter_of(pe), 10), sp(slow_enter_of(pe), 11),
                                sp(slow_route, 4), sp(slow_route, 5), sp(slow_route, 6), sp(slow_route, 7),
                                sp(slow_route, 8));
                    std::vector<double> total(m);
                    int slow = 0, slow_enter = 0, slow_visit = 0;
                    for (int j = 0; j < m; ++j) {
                        total[j] = double(pe[j] + pq[j] + pt[j]) / cycles_per_us;
                        if (total[j] > total[slow])
                            slow = j;
                        if (pe[j] > pe[slow_enter])
                            slow_enter = j;
                        if (pq[j] + pt[j] > pq[slow_visit] + pt[slow_visit])
                            slow_visit = j;
                    }
                    auto sorted = total;
                    std::sort(sorted.begin(), sorted.end());
                    const auto at = [&](double q) { return sorted[std::min(m - 1, int(q * m))]; };
                    int over100 = 0;
                    for (double x : sorted)
                        over100 += x > 100;
                    slow_sum_us[size > fat ? 0 : 1] += sorted.back();
                    const auto us = [&](long long c) { return double(c) / cycles_per_us; };
                    std::printf("KEPT_SWEEP_SLOW pass=%s round=%d live=%d p50_us=%.1f p99_us=%.1f max_us=%.1f "
                                "over100us=%d | slowest: enter_us=%.1f query_us=%.1f trace_us=%.1f cell=%d "
                                "locate_work=%d children=%d rows=%d | slowest_enter: us=%.1f cell=%d "
                                "locate_work=%d | slowest_visit: query_us=%.1f trace_us=%.1f cell=%d children=%d "
                                "rows=%d march_us=%.1f nodes=%d tests=%d tree=%d | slowest_enter cross_us=%.1f\n",
                                v.shares ? "final" : "pilot", now.rounds, m, at(0.5), at(0.99), sorted.back(), over100,
                                us(pe[slow]), us(pq[slow]), us(pt[slow]), pl[slow], pw[slow], pc[slow], pr[slow],
                                us(pe[slow_enter]), pl[slow_enter], pw[slow_enter], us(pq[slow_visit]),
                                us(pt[slow_visit]), pl[slow_visit], pc[slow_visit], pr[slow_visit], us(pm[slow_visit]),
                                pn[slow_visit], ptst[slow_visit], ptr[slow_visit], us(px[slow_enter]));
                }
                if (profile)
                    std::printf("KEPT_SWEEP round=%d live=%d\n", now.rounds, now.n);
            }
        }
        if (probed) {
            unsigned long long chain = 0;
            check(cudaMemcpy(&chain, host_probe.chain_max, sizeof(chain), cudaMemcpyDeviceToHost));
            std::printf("KEPT_SWEEP_CHAIN pass=%s longest_chain_us=%.1f sum_round_max_us fat=%.1f thin=%.1f "
                        "cycles_per_us=%.1f\n",
                        v.shares ? "final" : "pilot", double(chain) / cycles_per_us, slow_sum_us[0], slow_sum_us[1],
                        cycles_per_us);
            const bool off = false;
            set_state({.probing = &off});
        }
        if (timed) {
            for (int f = 0; f < 2; ++f) {
                std::printf("KEPT_SWEEP_KERNELS pass=%s rounds=%s", v.shares ? "final" : "pilot", f ? "thin" : "fat");
                for (int k = 0; k < stages; ++k)
                    std::printf(" %s=%.3f", names[k], stage_ms[f][k]);
                std::printf("\n");
            }
            for (auto& e : marks)
                check(cudaEventDestroy(e));
        }
        if (now.n) {
            fail_live<<<enter_blocks, threads>>>(s);
            check(cudaGetLastError());
        }
        const auto looped = Clock::now();

        if (direct) {
            int private_count;
            check(cudaMemcpy(&private_count, prefix->device_count, sizeof(int), cudaMemcpyDeviceToHost));
            n = s.origin_count = public_end + private_count;
            std::printf("KEPT_ROOTS public=%d private=%d direct=1\n", public_end, private_count);
        }
        out.active_count = n;
        // Fold: events and stops sorted by origin, then a warp per origin.
        auto* bounds = a.get<int>(4 * size_t(n) + 2);
        check(cudaMemsetAsync(bounds, 0, (4 * size_t(n) + 2) * sizeof(int), nullptr));
        const int event_count = std::min(now.events, s.event_cap);
        const int stop_count = std::min(now.stops, s.stop_cap);
        const SortPlan event_sort(event_count, n, s.event_origin), stop_sort(stop_count, n, s.stop_origin);
        // Both gathers follow the last round and may use the same workspace in stream order.
        auto* gather_workspace = sort_space(std::max(event_sort.bytes(), stop_sort.bytes()));
        sort_items(a, event_sort, s.event_origin, s.events, events, ne, bounds, bounds + n, gather_workspace);
        sort_items(a, stop_sort, s.stop_origin, s.stops, stops, cap, bounds + 2 * n, bounds + 3 * n, gather_workspace);
        int* counters = bounds + 4 * n;
        const int fold_blocks = std::max(1, std::min(lane_count / 4, (n + 3) / 4));
        fold_origins<<<fold_blocks, 128>>>(s, lanes, counters, results, rows, nr, counters + 1, bounds, bounds + n, ne,
                                           bounds + 2 * n, bounds + 3 * n, cap);
        check(cudaGetLastError());
        int placed = 0;
        check(kept_copy(&placed, counters + 1, sizeof(int), cudaMemcpyDeviceToHost));
        const auto folded = Clock::now();
        out.rows = std::min(placed, nr);
        out.events = event_count;
        out.stops = stop_count;
        out.rounds = now.rounds;
        out.peak = now.peak;
        out.triples = now.triples;
        out.overflow = now.overflow;
        out.loop_ms = ms(looped - start);
        out.fold_ms = ms(folded - looped);
        if (s.trace_rounds && now.last_done) {
            const auto ns = [](auto stamp) {
                return static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(stamp.time_since_epoch()).count());
            };
            const auto last_done = ns(rounds_observed);
            const auto fat_done = now.fat_done ? last_done - static_cast<long long>(now.last_done - now.fat_done) : 0;
            std::printf("KEPT_SWEEP_MILESTONES device_survey=%d fat_end_est_ns=%lld round_end_observed_ns=%lld "
                        "fold_end_ns=%lld\n",
                        int(device_survey), fat_done, last_done, ns(folded));
        }
        if (profile || std::getenv("BOLT_KEPT_SWEEP_LOG")) {
            std::printf(
                "KEPT_SWEEP pass=%s origins=%d rounds=%d peak=%d capacity=%d triples=%d/%d chunks=%d/%d rows=%d events=%d "
                "stops=%d overflow=%d graph=%d kinds=%d visit_blocks=%d loop_ms=%.3f fold_ms=%.3f fat_rounds=%d "
                "fat_ms=%.3f thin_rounds=%d thin_ms=%.3f room_mb=%zu roots_bound=%d beam_bytes=%zu\n",
                v.shares ? "final" : "pilot", n, out.rounds, out.peak, s.capacity, out.triples, s.triple_cap, now.chunks,
                s.chunk_cap, out.rows, out.events, out.stops, out.overflow, int(graph), int(kinds), visit_blocks,
                out.loop_ms, out.fold_ms, out.fat_rounds, out.fat_ms, out.thin_rounds, out.thin_ms, room >> 20,
                roots_bound, beam_bytes);
            std::printf("KEPT_SWEEP_WORKSPACE reuse=%d law_bytes=%zu visit_bytes=%zu survey_sort_bytes=%zu "
                        "event_sort_bytes=%zu stop_sort_bytes=%zu round_workspace_bytes=%zu extra_sort_bytes=%zu\n",
                        int(reuse_workspace), law_bytes, visits * sizeof(Visit), survey_sort_bytes, event_sort.bytes(),
                        stop_sort.bytes(), round_workspace_bytes,
                        sort_workspace == round_workspace ? size_t(0) : sort_workspace_bytes);
        }
        return out;
    }
}  // namespace bolt::resident::sweep
