// Included inside assembly2 after the owning Device and buffer types.
#include "wave_readback.cuh"
namespace {
    __global__ void probe_level(Decision policy, const Root* roots, const Patch* patches, int base, Item* items,
                                int size, int* used, Rays* stats) {
#ifdef BOLT_ASSEMBLY_TELEMETRY
        telemetry::Trace trace(0, base);
#endif
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= size || items[i].patch < 0)
            return;
#ifdef BOLT_ASSEMBLY_TELEMETRY
        telemetry::sample(0);
#endif
        auto& x = items[i];
        Rays r;
        x.patch = policy.choose(roots[x.square], patches[x.patch - base], x.patch, r);
        if (x.patch >= 0)
            atomicAdd(used + x.patch, 1);
        auto& n = stats[x.square];
        atomicAdd(&n.visits, r.visits);
        atomicAdd(&n.lines, r.lines);
        atomicAdd(&n.finds, r.finds);
    }
    __global__ void widths(const Item* items, int size, const Run* runs, int* counts) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size)
            counts[i] = items[i].patch < 0 ? 1 : runs[items[i].patch].count;
    }
    __global__ void scatter_level(const Item* items, int size, const Run* runs, const int* offsets, Item* next) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= size)
            return;
        Item x = items[i];
        int j = offsets[i];
        if (x.patch < 0)
            next[j] = x;
        else {
            Run run = runs[x.patch];
            for (int k = 0; k < run.count; ++k)
                next[j + k] = {x.square, run.first + k};
        }
    }
}  // namespace
void decide(Device* device, Wave& wave) {
    auto& roots = device->roots;
    Buffer<Zone> zones;
    Buffer<Wall> walls;
    Buffer<Real> units;
    Buffer<Item> queues[2];
    Buffer<Patch> patches;
    Buffer<Rays> stats;
    Buffer<int> used, offsets;
    const bool compactRead = gpu_default_on("BOLT_GPU_ASSEMBLY2_READBACK");
    Pinned<int> pinnedDemand;
    Buffer<Run> runs;
    Buffer<unsigned char> temp;
    Decision policy = wave.policy;
    policy.scene = device->scene;
    policy.zones = zones.copy(wave.zones.data(), wave.zones.size());
    policy.walls = walls.copy(wave.walls.data(), wave.walls.size());
    policy.units = units.copy(wave.units.data(), wave.units.size());
    roots.copy(wave.roots.data(), wave.roots.size());
    stats.copy(wave.stats.data(), wave.stats.size());
    if (wave.angles) {
        if (build_tree(device, wave, policy, stats.data))
            return;
        std::fprintf(stderr, "ASSEMBLY2_TREE fallback=budget\n");
    }
    int size = int(wave.frontier.size());
    if (gpu_default_on("BOLT_GPU_ASSEMBLY2_STAGING")) {
        // Two ping-pong queues and a reusable scan. Cap reservation by
        // available bytes, with ordinary Buffer growth on larger waves.
        size_t free, total;
        require(cudaMemGetInfo(&free, &total));
        size_t hint = std::min<size_t>({size_t(size) * 128, free / 256, 100000000});
        queues[0].reserve(hint);
        queues[1].reserve(hint);
        offsets.reserve(hint);
        patches.reserve(hint / 16);
        used.reserve(hint / 2);
        runs.reserve(hint / 2);
    }
#ifdef BOLT_ASSEMBLY_TELEMETRY
    Meter measure(0, 1, std::max<size_t>(65536, size_t(size) * 64));
#endif
    KernelTimes timing;
    timing.describe("probe", probe_level, 128);
    timing.describe("widths", widths, 128);
    timing.describe("scatter", scatter_level, 128);
    long long active = size;
    queues[0].copy(wave.frontier.data(), size);
    for (int depth = 0; depth <= 12; ++depth) {
        auto& cur = queues[depth % 2];
        auto& next = queues[1 - depth % 2];
        patches.copy(wave.patches.data() + wave.level, wave.patches.size() - wave.level);
        int slots = wave.slots;
        require(cudaMemset(used.reserve(slots), 0, sizeof(int) * slots));
        int blocks = (size + 127) / 128;
        timing.start();
        probe_level<<<blocks, 128>>>(policy, roots.data, patches.data, wave.level, cur.data, size, used.data,
                                     stats.data);
        require(cudaGetLastError());
        double probe = timing.stop();
        auto exchange = std::chrono::steady_clock::now();
        int templates = int(wave.patches.size()) - wave.level;
        auto report = [&](double host, double widths_ms, double scan, double scatter) {
            if (timing.on)
                std::fprintf(stderr,
                             "ASSEMBLY2_LEVEL level=%d items=%d active=%lld templates=%d probe=%.4f exchange=%.4f "
                             "widths=%.4f scan=%.4f scatter=%.4f\n",
                             depth, size, active, templates, probe, host, widths_ms, scan, scatter);
        };
        if (!compactRead)
            wave.demand.resize(slots);
        int* demand = compactRead ? pinnedDemand.reserve(slots) : wave.demand.data();
        used.read(demand, slots, nullptr);
        require(cudaStreamSynchronize(nullptr));
        if (std::none_of(demand, demand + slots, [](int n) { return n > 0; })) {
            report(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - exchange).count(), 0, 0,
                   0);
            if (compactRead)
                read_wave(wave, cur.data, size, stats.data, offsets);
            else {
                wave.frontier.resize(size);
                cur.read(wave.frontier.data(), size, nullptr);
                stats.read(wave.stats.data(), wave.stats.size(), nullptr);
            }
            // Preserve the working queue for the resident projection. The
            // host mirror is used for cap diagnostics and exceptional squares.
            std::swap(cur.data, device->terminal.data);
            std::swap(cur.capacity, device->terminal.capacity);
            if (!compactRead)
                require(cudaStreamSynchronize(nullptr));
#ifdef BOLT_ASSEMBLY_TELEMETRY
            measure.report();
#endif
            return;
        }
        wave.extend(demand);
        long long total = size;
        for (int i = 0; i < slots; ++i)
            total += 1LL * demand[i] * (wave.ranges[i].count - 1);
        if (total <= 0 || total > 100000000)
            throw std::runtime_error("assembly wave size out of range");
        runs.copy(wave.ranges.data(), slots);
        next.reserve(total);
        offsets.reserve(size);
        double host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - exchange).count();
        timing.start();
        widths<<<blocks, 128>>>(cur.data, size, runs.data, offsets.data);
        require(cudaGetLastError());
        double widths_ms = timing.stop();
        timing.start();
        std::size_t bytes = 0;
        require(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.data, offsets.data, size));
        require(cub::DeviceScan::ExclusiveSum(temp.reserve(bytes), bytes, offsets.data, offsets.data, size));
        // Terminal records keep width one so a shallow leaf never moves
        // ahead of a deeper left sibling.
        double scan = timing.stop();
        timing.start();
        scatter_level<<<blocks, 128>>>(cur.data, size, runs.data, offsets.data, next.data);
        require(cudaGetLastError());
        report(host, widths_ms, scan, timing.stop());
        if (timing.on) {
            active = total - size;
            for (int i = 0; i < slots; ++i)
                active += demand[i];
        }
        size = int(total);
    }
    throw std::runtime_error("assembly wave depth exceeded");
}
