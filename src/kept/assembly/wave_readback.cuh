// Pack the final CPU mirror without repeating each leaf's square ID.
// The original item queue remains on device for the row kernels.
namespace {
    __global__ void pack_wave(const Item* items, int size, const Rays* stats, int roots, int* words) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int* offsets = words + size;
        int* counts = offsets + roots + 1;
        int* invalid = counts + 3 * roots;
        if (i < size) {
            auto x = items[i];
            if (x.patch >= 0 || x.square < 0 || x.square >= roots || (i && items[i - 1].square > x.square))
                atomicExch(invalid, 1);
            words[i] = ~x.patch;
        }
        if (i < roots) {
            // Lower bounds handle squares with no terminal patches.
            int lo = 0, hi = size;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (items[mid].square < i)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            offsets[i] = lo;
            counts[3 * i] = stats[i].visits;
            counts[3 * i + 1] = stats[i].lines;
            counts[3 * i + 2] = stats[i].finds;
        }
        if (!i)
            offsets[roots] = size;
    }

    void read_wave(Wave& wave, const Item* items, int size, const Rays* stats, Buffer<int>& scratch) {
        int roots = int(wave.roots.size());
        size_t words = size_t(size) + 4 * roots + 2;
        auto data = scratch.reserve(words);
        require(cudaMemsetAsync(data + words - 1, 0, sizeof(int)));
        pack_wave<<<(std::max(size, roots) + 255) / 256, 256>>>(items, size, stats, roots, data);
        require(cudaGetLastError());
        int* host = nullptr;
        require(cudaMallocHost(&host, words * sizeof(int)));
        wave.codes = std::shared_ptr<int>(host, [](int* p) { cudaFreeHost(p); });
        scratch.read(host, words, nullptr);
        require(cudaStreamSynchronize(nullptr));
        if (host[words - 1])
            throw std::runtime_error("invalid packed terminal wave order");
        wave.terminals = size;
        auto counts = host + size + roots + 1;
        for (int i = 0; i < roots; ++i)
            wave.stats[i] = {counts[3 * i], counts[3 * i + 1], counts[3 * i + 2]};
        std::fprintf(stderr, "ASSEMBLY2_READBACK terminals=%d roots=%d pinned_bytes=%zu\n", size, roots,
                     words * sizeof(int));
    }
}  // namespace
