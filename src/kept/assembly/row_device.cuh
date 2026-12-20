// Included inside assembly2, using Device's immutable scene and buffers.
namespace {
    constexpr int launchSize = 16384, maxLeaves = 131072, maxColumns = 4096;
    constexpr int hitSlots = launchSize * 512;
#include "stripe.cuh"
#include "warp_rows.cuh"
#include "pair_wave.cuh"
#include "pair_clip.cuh"
#include "pair_fold.cuh"
#include "pair_dispatch.cuh"
    template <bool fused, bool compact = false, bool tiled = false>
    __global__ void land_rows(Scene scene, View v, int begin, int start, int size, LeafResult* results, Group* groups,
                              Hit* scratch, Hit* packed, int* totals, Stripes stripe, Pool pool, Summary* summaries,
                              const unsigned* groupBases, unsigned origin, pairs::Counts* retry = nullptr) {
#ifdef BOLT_ASSEMBLY_TELEMETRY
        telemetry::Trace trace(1, start);
#endif
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        using Scan = cub::BlockScan<int, 64>;
        __shared__ typename Scan::TempStorage storage;
        __shared__ int base;
        Item x = i < size ? v.items[start + i] : Item{};
        Run range = i < size ? v.lists[x.square] : Run{};
        const Candidate* candidates = v.faces;
        if constexpr (tiled) {
            // A warp's first direction supplies the candidate interval.
            // Lanes crossing a column boundary retain their original list.
            __shared__ Candidate tiles[2][32];
            auto* tile = tiles[threadIdx.x / 32];
            int lane = threadIdx.x % 32;
            int first = __shfl_sync(0xffffffff, range.first, 0);
            int count = __shfl_sync(0xffffffff, range.count, 0);
            if (lane < count && count <= 32)
                tile[lane] = v.faces[first + lane];
            __syncwarp();
            if (count <= 32 && range.first == first && range.count == count) {
                range.first = 0;
                candidates = tile;
            }
        }
        int groupStart;
        if (groupBases) {
            if (i >= size)
                return;
            int stride = min(classes, range.count + 1);
            groupStart = int(groupBases[x.square] - origin) + stride * (start + i - v.offsets[x.square]);
        } else {
            int prefix, sum;
            Scan(storage).ExclusiveSum(i < size ? min(classes, range.count + 1) : 0, prefix, sum);
            if (!threadIdx.x)
                base = atomicAdd(totals + 2, sum);
            __syncthreads();
            if (i >= size)
                return;
            groupStart = base + prefix;
        }
        if (retry) {
            if (summaries[start+i-begin].valid) return;
            atomicAdd(&retry->fallback,1);
        }
        auto src = v.senders[v.roots[x.square].piece];
        Query query{rotate(src.frame, v.patterns[(~x.patch) / 2].local), range.first, range.first + range.count};
        LeafResult local;
        auto& out = compact ? local : results[start + i - begin];
        auto& r = out.r;
        r.groupStart = groupStart;
        if constexpr (fused) {
            Stripe h{stripe, i, size, totals + 1, {}};

            auto f = v.roots[x.square].frame;
            const auto& pattern = v.patterns[(~x.patch) / 2];
            if (!evaluate<tiled>(scene, src, query, candidates, r, h, groups + r.groupStart) ||
                !combine_terms(v, pattern, f, rotate(f, pattern.local), h, out, pool))
                r.count = -1;
            if constexpr (compact)
                summaries[start + i - begin].save(out);
        } else {
            HitList h{scratch + i, scratch + size * HitList::common,  size,
                      totals + 1,  hitSlots - size * HitList::common, {}};
            if (!evaluate(scene, src, query, v.faces, r, h, groups + r.groupStart)) {
                r.count = -1;
                return;
            }
            r.start = r.count ? atomicAdd(totals, r.count) : 0;
            for (int j = 0; j < r.count; ++j)
                packed[r.start + j] = h[j];
        }
    }
    __global__ void project_rows(View v, int begin, int start, int size, LeafResult* results, Hit* packed, Pool pool,
                                 int* links) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= size)
            return;
        auto& out = results[start + i - begin];
        if (out.r.count < 0)
            return;
        Item x = v.items[start + i];
        Frame f = v.roots[x.square].frame;
        const auto& a = v.patterns[(~x.patch) / 2];
        if (!project_terms(v, a, f, rotate(f, a.local), packed + out.r.start, out, pool, links + out.r.start))
            out.r.count = -1;
    }

    struct RowBuffers {
        pairs::Scratch scratchPairs;
        Buffer<LeafResult> results;
        Buffer<Summary> summaries;
        Buffer<Group> groups;
        Buffer<Hit> scratch, packed;
        Buffer<int> piece;
        Buffer<Real> mass, x, y;
        Stripes stripe{};
        Buffer<Block> blocks;
        Buffer<int> totals, links;
        Buffer<Line> hash;
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        ~RowBuffers() {
            if (stream)
                cudaStreamDestroy(stream);
            if (done)
                cudaEventDestroy(done);
        }
        void init(int leaves, int columns, bool fused, bool compactResults, int hitBudget, int termBudget,
                  int groupSlots) {
            if (compactResults)
                summaries.reserve(leaves);
            else
                results.reserve(leaves);
            groups.reserve(groupSlots);
            if (fused) {
                int slots = leaves * hitBudget;
                stripe = {piece.reserve(slots), links.reserve(slots), mass.reserve(slots),
                          x.reserve(slots),     y.reserve(slots),     slots};
            } else {
                scratch.reserve(hitSlots);
                packed.reserve(hitSlots);
                links.reserve(hitSlots);
            }
            blocks.reserve(leaves * termBudget);
            totals.reserve(4);
            hash.reserve(columns * warpHash);
            require(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
    };
}  // namespace
void rows(Device* device, const Wave&, const std::vector<int>& offsets, Resident& host) {
    using Clock = std::chrono::steady_clock;
    auto stamp = Clock::now();
    auto lap = [&]() {
        auto old = stamp;
        stamp = Clock::now();
        return std::chrono::duration<double, std::milli>(stamp - old).count();
    };
    Buffer<Sender> senders;
    Buffer<Target> targets;
    Buffer<Frame> frames;
    Buffer<Pattern> patterns;
    Buffer<Sample> samples;
    Buffer<Run> lists;
    Buffer<Candidate> faces;
    Buffer<int> positions, total;
    Pinned<int> count;
    Pinned<Answer> columns;
    Pinned<Line> output;
    Buffer<Answer> answers;
    Buffer<Line> lines;
    View v{senders.copy(host.senders.data(), host.senders.size()),
           targets.copy(host.targets.data(), host.targets.size()),
           frames.copy(host.frames.data(), host.frames.size()),
           patterns.copy(host.patterns.data(), host.patterns.size()),
           samples.copy(host.samples.data(), host.samples.size()),
           lists.copy(host.lists.data(), host.lists.size()),
           faces.copy(host.faces.data(), host.faces.size()),
           positions.copy(offsets.data(), offsets.size()),
           device->terminal.data,
           device->roots.data,
           host.boundary};
    bool detail = flag("BOLT_GPU_ASSEMBLY2_PROFILE");
    if (detail)
        require(cudaStreamSynchronize(nullptr));
    double uploadMs = lap();
    int squares = int(host.answers.size()), capacity = squares * 160;
    const bool ordered = gpu_default_on("BOLT_GPU_ASSEMBLY2_ORDERED");
    static_assert(sizeof(Answer) % alignof(Line) == 0);
    Buffer<unsigned char> payload;
    if (ordered)
        payload.reserve(squares * sizeof(Answer) + capacity * sizeof(Line));
    auto* ans = ordered ? reinterpret_cast<Answer*>(payload.data) : answers.reserve(squares);
    auto* dst = ordered ? reinterpret_cast<Line*>(ans + squares) : lines.reserve(capacity);
    require(cudaMemset(total.reserve(1), 0, sizeof(int)));
    count.reserve(1);
    if (!ordered)
        columns.reserve(squares);
    // Every stream owns its temporary arrays. Only compact output addresses
    // use a global counter. This barrier publishes the immutable tables.
    const bool fused = gpu_default_on("BOLT_GPU_ASSEMBLY2_FUSED");
    const bool packed = ordered && fused;
    const bool wide = packed && gpu_default_on("BOLT_GPU_ASSEMBLY2_WIDE");
    bool tile = wide && gpu_default_on("BOLT_GPU_ASSEMBLY2_TILE");
    const bool paired = tile && gpu_default_on("BOLT_GPU_ASSEMBLY2_PAIRS");
    int hitBudget = wide && !tile ? 64 : 128;
    int termBudget = wide && !tile ? 4 : 8;
    int leaves = maxLeaves, columnsPerBand = maxColumns;
    Buffer<unsigned> groupBases;
    std::vector<unsigned> bases;
    if (wide) {
        // Every direction of a square has the same candidate upper bound.
        // Prefix once per square. Only a within-band difference is used,
        // so unsigned wraparound across bands does not change an address.
        bases.resize(squares + 1);
        for (int i = 0; i < squares; ++i)
            bases[i + 1] =
                bases[i] + unsigned(offsets[i + 1] - offsets[i]) * std::min(classes, host.lists[i].count + 1);
        groupBases.copy(bases.data(), bases.size());
    }
    if (fused) {
        size_t available, bytes;
        require(cudaMemGetInfo(&available, &bytes));
        // Two streams. Budget one quarter of remaining memory per stream,
        // split between hit/term storage (3/4) and reduction tables (1/4).
        int cost = sizeof(LeafResult) + classes * sizeof(Group) + termBudget * sizeof(Block) +
                   hitBudget * (2 * sizeof(int) + 3 * sizeof(Real));
        // Even if every lane grows its hit list to the hard limit, the
        // pooled signed allocation counter must remain representable.
        size_t limit = wide ? size_t(INT_MAX / hits) : size_t(1 << 18);
        leaves = std::min<size_t>({size_t(offsets.back()), limit, available / 16 * 3 / cost});
        if (paired)
            leaves = std::min<size_t>(leaves, available / 8 / pairs::Scratch::cost);
        columnsPerBand = std::min<size_t>(squares, available / 16 / (warpHash * sizeof(Line)));
        if (leaves < 1 || columnsPerBand < 1)
            throw std::runtime_error("insufficient row scratch");
    }
    int groupSlots = leaves * classes;
    if (wide) {
        groupSlots = 0;
        for (int first = 0; first < squares;) {
            int last = std::min(first + columnsPerBand, squares);
            auto bound = std::upper_bound(offsets.begin() + first, offsets.begin() + last + 1, offsets[first] + leaves);
            int end = int(bound - offsets.begin()) - 1;
            if (end <= first)
                throw std::runtime_error("assembly square exceeds row band");
            groupSlots = std::max(groupSlots, int(bases[end] - bases[first]));
            first = end;
        }
    }
    RowBuffers workers[2];
    for (auto& w : workers) {
        w.init(leaves, columnsPerBand, fused, packed, hitBudget, termBudget, groupSlots);
        if (paired) w.scratchPairs.init(leaves, device->ordinal);
    }
    require(cudaStreamSynchronize(nullptr));
#ifdef BOLT_ASSEMBLY_TELEMETRY
    Meter measure(1, 3, size_t(offsets.back()) / 32 + 4 * squares + 64);
#endif
    KernelTimes timing;
    double allocMs = lap();
    long long blockCount = 0;
    double landing = 0, projection = 0, reduction = 0;
    const bool bounded = paired && gpu_default_on("BOLT_GPU_ASSEMBLY2_LEVELS");
    const bool runs = paired && ordered && gpu_default_on("BOLT_GPU_ASSEMBLY2_FOLD") && gpu_default_on("BOLT_GPU_ASSEMBLY2_RUNS");
    int splitLaunches = 0;
    int band = 0;
    for (int first = 0; first < squares;) {
        auto& w = workers[(band++) % 2];
        auto stream = w.stream;
        int begin = offsets[first];
        int end = first;
        while (end < squares && end - first < columnsPerBand && offsets[end + 1] - begin <= leaves)
            ++end;
        if (first == end)
            throw std::runtime_error("assembly square exceeds row band");
        require(cudaMemsetAsync(w.totals.data + 2, 0, 2 * sizeof(int), stream));
        int batchSize = fused ? leaves : launchSize;
        for (int start = begin; start < offsets[end]; start += batchSize) {
            int n = std::min(batchSize, offsets[end] - start);
            require(cudaMemsetAsync(w.totals.data, 0, 2 * sizeof(int), stream));
            if (paired) {
                // Each split consumes at least one candidate from this
                // square. A leaf exceeding 64 receivers already falls back.
                int levels = 64;
                if (bounded) {
                    levels = 0;
                    for (int k = first; k < end; ++k)
                        levels = std::max(levels, std::min(64, host.lists[k].count));
                    splitLaunches += w.scratchPairs.tailBlocks ? std::min(levels, 9) : levels;
                }
                w.scratchPairs.run(device->scene,v,start,n,begin,levels,groupBases.data,bases[first],w.groups.data,
                                   w.summaries.data,w.stripe,Pool{w.blocks.data,w.totals.data+3,leaves*termBudget},
                                   w.totals.data+1,stream,timing);
                require(cudaMemsetAsync(w.totals.data + 1,0,sizeof(int),stream));
            }
            timing.start(stream);
            if (fused) {
                if (tile)
                    land_rows<true, true, true><<<(n + 63) / 64, 64, 0, stream>>>(
                        device->scene, v, begin, start, n, nullptr, w.groups.data, nullptr, nullptr, w.totals.data,
                        w.stripe, Pool{w.blocks.data, w.totals.data + 3, leaves * termBudget}, w.summaries.data,
                        groupBases.data, wide ? bases[first] : 0, paired ? w.scratchPairs.a.sizes : nullptr);
                else if (packed)
                    land_rows<true, true><<<(n + 63) / 64, 64, 0, stream>>>(
                        device->scene, v, begin, start, n, nullptr, w.groups.data, nullptr, nullptr, w.totals.data,
                        w.stripe, Pool{w.blocks.data, w.totals.data + 3, leaves * termBudget}, w.summaries.data,
                        groupBases.data, wide ? bases[first] : 0);
                else
                    land_rows<true><<<(n + 63) / 64, 64, 0, stream>>>(
                        device->scene, v, begin, start, n, w.results.data, w.groups.data, nullptr, nullptr,
                        w.totals.data, w.stripe, Pool{w.blocks.data, w.totals.data + 3, leaves * termBudget}, nullptr,
                        nullptr, 0);
                require(cudaGetLastError());
                auto elapsed = timing.stop(stream);
                landing += elapsed;
                if (timing.on) {
                    int h[4];
                    require(cudaMemcpy(h, w.totals.data, sizeof(h), cudaMemcpyDeviceToHost));
                    blockCount += h[3];
                    if (paired) {
                        int retries=0;
                        require(cudaMemcpy(&retries,&w.scratchPairs.a.sizes->fallback,sizeof(int),cudaMemcpyDeviceToHost));
                        w.scratchPairs.fallback+=retries;
                        if (retries) std::fprintf(stderr,"ASSEMBLY_PAIR_RETRY first=%d leaves=%d\n",first,retries);
                    }
                    std::fprintf(stderr, "ASSEMBLY2_BAND first=%d n=%d ms=%.3f blocks=%d\n", first, n, elapsed, h[3]);
                }
                ++host.batches;
                continue;
            }
            land_rows<false><<<(n + 63) / 64, 64, 0, stream>>>(device->scene, v, begin, start, n, w.results.data,
                                                               w.groups.data, w.scratch.data, w.packed.data,
                                                               w.totals.data, {}, {}, nullptr, nullptr, 0);
            require(cudaGetLastError());
            landing += timing.stop(stream);
            timing.start(stream);
            project_rows<<<(n + 63) / 64, 64, 0, stream>>>(v, begin, start, n, w.results.data, w.packed.data,
                                                           Pool{w.blocks.data, w.totals.data + 3, maxLeaves * 8},
                                                           w.links.data);
            require(cudaGetLastError());
            projection += timing.stop(stream);
            ++host.batches;
        }
        require(cudaMemsetAsync(w.hash.data, 0xff, (end - first) * warpHash * sizeof(Line), stream));
        timing.start(stream);
        if (runs)
            finish_rows<true, true><<<(end - first + warps - 1) / warps, 32 * warps, 0, stream>>>(
                v, begin, first, end - first, w.results.data, w.summaries.data, w.groups.data, w.blocks.data,
                w.hash.data, ans, dst, total.data, capacity);
        else if (ordered)
            finish_rows<true><<<(end - first + warps - 1) / warps, 32 * warps, 0, stream>>>(
                v, begin, first, end - first, w.results.data, w.summaries.data, w.groups.data, w.blocks.data,
                w.hash.data, ans, dst, total.data, capacity);
        else
            finish_rows<false><<<(end - first + warps - 1) / warps, 32 * warps, 0, stream>>>(
                v, begin, first, end - first, w.results.data, w.summaries.data, w.groups.data, w.blocks.data,
                w.hash.data, ans, dst, total.data, capacity);
        require(cudaGetLastError());
        reduction += timing.stop(stream);
        first = end;
    }
    if (bounded)
        std::fprintf(stderr, "ASSEMBLY2_LEVELS bands=%d split_launches=%d\n", band, splitLaunches);
    if (fused)
        timing.describe("fused", tile ? land_rows<true, true, true> : packed ? land_rows<true, true> : land_rows<true>, 64, offsets.back(), landing);
    else {
        timing.describe("land", land_rows<false>, 64, offsets.back(), landing);
        timing.describe("project", project_rows, 64, offsets.back(), projection);
    }
    timing.describe("finish", runs ? finish_rows<true,true> : ordered ? finish_rows<true> : finish_rows<false>, warps * 32, squares, reduction);
    for (auto& w : workers) {
        w.scratchPairs.report(timing);
        require(cudaEventRecord(w.done, w.stream));
        require(cudaStreamWaitEvent(nullptr, w.done, 0));
    }
    if (detail)
        require(cudaStreamSynchronize(nullptr));
    double runMs = lap();
    total.read(count.data, 1, nullptr);
    if (!ordered)
        answers.read(columns.data, squares, nullptr);
    require(cudaStreamSynchronize(nullptr));
    int size = std::min(*count.data, capacity);
    if (ordered) {
        auto bytes = squares * sizeof(Answer) + size * sizeof(Line);
        Answer* pinned = nullptr;
        require(cudaMallocHost(&pinned, bytes));
        host.ordered =
            std::shared_ptr<Line>(reinterpret_cast<Line*>(pinned + squares), [pinned](Line*) { cudaFreeHost(pinned); });
        host.orderedCount = size;
        require(cudaMemcpy(pinned, payload.data, bytes, cudaMemcpyDeviceToHost));
        downloadedBytes += bytes;
        std::copy_n(pinned, squares, host.answers.data());
    } else {
        if (size) {
            lines.read(output.reserve(size), size, nullptr);
            host.lines.resize(size);
        }
        std::copy_n(columns.data, squares, host.answers.data());
        require(cudaStreamSynchronize(nullptr));
        if (size)
            std::copy_n(output.data, size, host.lines.data());
    }
#ifdef BOLT_ASSEMBLY_TELEMETRY
    measure.report();
#endif
    if (detail) {
        auto upload = senders.capacity * sizeof(Sender) + targets.capacity * sizeof(Target) +
                      frames.capacity * sizeof(Frame) + patterns.capacity * sizeof(Pattern) +
                      samples.capacity * sizeof(Sample) + lists.capacity * sizeof(Run) +
                      faces.capacity * sizeof(Candidate) + positions.capacity * sizeof(int);
        auto outputBytes = squares * sizeof(Answer) + size * sizeof(Line) + sizeof(int);
        std::fprintf(stderr,
                     "ASSEMBLY2_TRAFFIC upload_ms=%.3f alloc_ms=%.3f kernels_ms=%.3f download_ms=%.3f "
                     "h2d=%zu items=%zu summaries=%zu blocks=%zu hash_clear=%zu d2h=%zu\n",
                     uploadMs, allocMs, runMs, lap(), upload + groupBases.capacity * sizeof(unsigned),
                     offsets.back() * sizeof(Item), offsets.back() * (packed ? sizeof(Summary) : sizeof(LeafResult)),
                     size_t(blockCount) * sizeof(Block), size_t(squares) * warpHash * sizeof(Line), outputBytes);
    }
}
