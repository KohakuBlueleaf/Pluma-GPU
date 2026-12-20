// The host schedule is also a test of the device node arithmetic.
namespace read2 {
    Counts correct_host(const Observation* input, int n, Colour* correction) {
        struct Hash {
            size_t operator()(const NodeKey& k) const { return k.hash(); }
        };
        std::unordered_map<NodeKey, int, Hash> ids;
        std::vector<Moment> moments;
        std::vector<int> links(size_t(n) * 8, -1);
        Counts counts;
        for (int i = 0; i < n; ++i) {
            const auto& a = input[i];
            if (a.cell < 0)
                continue;
            for (int k = 0; k < 8; ++k) {
                const Real w = weight(a, k);
                if (!(w > 0))
                    continue;
                const auto [it, fresh] = ids.emplace(key(a, k), int(moments.size()));
                if (fresh)
                    moments.emplace_back();
                links[8 * i + k] = it->second;
                moments[it->second].deposit(a, w);
                ++counts.links;
            }
        }
        counts.nodes = int(moments.size());
        std::vector<Colour> values(counts.nodes);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < counts.nodes; ++i)
            values[i] = moments[i].response();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            Colour c{};
            for (int k = 0; k < 8; ++k) {
                int j = links[8 * i + k];
                if (j >= 0)
                    c = c + weight(input[i], k) * values[j];
            }
            correction[i] = c;
        }
        return counts;
    }

    void correct(const BroadLayout& layout, const CarryCamera& camera, std::span<SpatialSample> samples,
                 ReadStats& stats) {
        const auto front = normalize(camera.forward);
        if (std::none_of(samples.begin(), samples.end(), [](const auto& s) { return s.cell >= 0; }))
            return;
        const int n = int(samples.size());
        std::vector<Observation> input(n);
        std::vector<Colour> correction(n);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            auto& s = samples[i];
            if (s.cell < 0)
                continue;
            const Real m = area(s, camera.position, front), pitch = layout.pitch[s.cell];
            if (!(m > 0 && pitch > 0) || !nonnegative(s.continuation)) {
                s.cell = -1;
                continue;
            }
            const auto& maps = layout.barriers[s.cell];
            const auto it = maps.find(s.chart);
            const Vec3 x = it == maps.end() ? (Real(1) / pitch) * s.local : it->second.lattice(s.local, pitch);
            if (!(largest({std::abs(x.x), std::abs(x.y), std::abs(x.z)}) < std::numeric_limits<int>::max() / 2) ||
                !std::isfinite(x.x + x.y + x.z))
                continue;
            auto& a = input[i];
            a.cell = s.cell;
            a.chart = s.chart;
            for (int d = 0; d < 3; ++d)
                a.base[d] = int(std::floor(x[d]));
            a.fraction = {x.x - a.base[0], x.y - a.base[1], x.z - a.base[2]};
            a.area = m;
            a.continuation = s.continuation;
            a.field = s.field;
        }
        Counts counts;
#ifdef BOLT_READ2_CUDA
        if (!flag("BOLT_READ2_HOST")) {
            counts = correct_device(input.data(), n, correction.data());
            device_observations += std::count_if(input.begin(), input.end(), [](const auto& a) { return a.cell >= 0; });
        } else
#endif
            counts = correct_host(input.data(), n, correction.data());
        stats.spatial_nodes += counts.nodes;
        stats.spatial_links += counts.links;
        stats.spatial_operations += 37LL * counts.links;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            auto& s = samples[i];
            if (s.cell >= 0) {
                const Colour result = s.result + correction[i] * s.field;
                if (nonnegative(result))
                    s.result = result;
            }
        }
    }
}  // namespace read2
