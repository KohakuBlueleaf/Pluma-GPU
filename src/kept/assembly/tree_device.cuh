namespace {
    struct TreeNode {
        int root, patch, split, children;
    };
    struct TreeState {
        int jobs[14], tiles, failed;
    };
    struct Tree {
        TreeState* state;
        TreeNode* jobs;
        Tile* tiles;
        int* keys;
        int* offsets;
        int mask, maxJobs, maxTiles;
        __device__ void fail() const { atomicExch(&state->failed, 1); }
    };
    // The first occurrence publishes a child range shared by all roots
    // asking for this subdivision. Children dereference it next launch.
    __global__ void propose_level(Tree tree, Decision policy, const Root* roots, int depth) {
        int begin = 0;
        for (int k = 0; k < depth; ++k)
            begin += tree.state->jobs[k];
        int n = tree.state->jobs[depth];
        if (begin + n > tree.maxJobs || tree.state->failed)
            return;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
            auto& job = tree.jobs[begin + i];
            int id = depth ? tree.offsets[job.patch >> 8] + (job.patch & 255) : job.patch;
            job.patch = id;
            auto t = tree.tiles[id];
            Polar polar(t);
            Vec2 lo, hi;
            bool radial;
            Patch p;
            if (!polar.patch(t, p, radial, lo, hi)) {
                job.split = -2;
                continue;
            }
            Rays r;
            int split = policy.choose(roots[job.root], p, id, r);
            if (split < 0) {
                job.split = -1;
                continue;
            }
            job.split = split;
            int tr = split / p.tangent + 1, tt = split % p.tangent + 1;
            int count = tr * tt;
            int key = id * 256 + split;
            int slot = (unsigned(key) * 2654435761u ^ unsigned(key >> 9)) & tree.mask;
            int old = 0;
            for (int k = 0; k < 256; ++k) {
                old = atomicCAS(tree.keys + slot, -1, key);
                if (old < 0 || old == key)
                    break;
                slot = (slot + 1) & tree.mask;
            }
            if (old >= 0 && old != key) {
                tree.fail();
                return;
            }
            if (old < 0) {
                int first = atomicAdd(&tree.state->tiles, count);
                if (first + count > tree.maxTiles) {
                    tree.fail();
                    return;
                }
                tree.offsets[slot] = first;
                for (int k = 0; k < count; ++k)
                    tree.tiles[first + k] = polar.child(t, radial, lo, hi, tr, tt, k);
            }
            int first = begin + n + atomicAdd(&tree.state->jobs[depth + 1], count);
            if (first + count > tree.maxJobs) {
                tree.fail();
                return;
            }
            job.children = first;
            for (int k = 0; k < count; ++k)
                tree.jobs[first + k] = {job.root, slot * 256 + k, 0, 0};
        }
    }
    // Recheck all probes concurrently, using the exact sampling angles
    // from the shared projection table. An altered split invalidates only
    // its root. Never use the proposed counters or cap flag.
    __global__ void certify(Decision policy, const Root* roots, const Patch* exact, TreeNode* jobs, int size,
                            Rays* stats, int* lengths, int* bad) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= size)
            return;
        auto& x = jobs[i];
        const auto& p = exact[x.patch];
        if (!p.radial) {
            if (x.split != -2)
                atomicExch(bad + x.root, 1);
            return;
        }
        Rays r;
        int key = policy.choose(roots[x.root], p, x.patch, r);
        if ((key < 0 ? -1 : key) != x.split) {
            atomicExch(bad + x.root, 1);
            return;
        }
        auto& n = stats[x.root];
        atomicAdd(&n.visits, 1);
        atomicAdd(&n.lines, r.lines);
        atomicAdd(&n.finds, r.finds);
        if (key < 0) {
            x.children = key;
            atomicAdd(lengths + x.root, 1);
        } else
            x.split = (key / p.tangent + 1) * (key % p.tangent + 1);
    }
    __global__ void discard_bad(int* bad, int* lengths, int roots) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < roots && bad[i])
            lengths[i] = 0;
    }
    // One ordered DFS per root after the final wave. No terminal moves
    // between levels and no intermediate wave needs a sort or scan.
    __global__ void flatten(const TreeNode* jobs, const int* offsets, const int* bad, Item* out, int roots) {
        int root = blockIdx.x * blockDim.x + threadIdx.x;
        if (root >= roots || bad[root])
            return;
        int pos = offsets[root], stack = 0;
        Run todo[13];
        todo[0] = {root, 1};
        while (stack >= 0) {
            auto& r = todo[stack];
            if (!r.count) {
                --stack;
                continue;
            }
            TreeNode x = jobs[r.first++];
            --r.count;
            if (x.split == -1)
                out[pos++] = {root, x.children};
            else if (x.split > 0)
                todo[++stack] = {x.children, x.split};
        }
    }

    bool build_tree(Device* device, Wave& wave, Decision policy, Rays* stats) {
        const int roots = int(wave.roots.size());
        if (!wave.angles || !roots)
            return false;
        std::size_t free, total;
        require(cudaMemGetInfo(&free, &total));
        // Bound speculation by a fraction of available memory and a
        // per-square work estimate. Overflow restarts the exact wave path.
        int maxJobs = int(std::min<std::size_t>({free / 128, std::size_t(roots) * 256, 1u << 26}));
        int maxTiles = std::min(1 << 22, maxJobs / 8);
        if (maxTiles < 16 || maxJobs < roots)
            return false;
        int slots = 1;
        while (slots < maxTiles && slots < (1 << 22))
            slots *= 2;
        Buffer<TreeState> control;
        Buffer<TreeNode> jobs;
        Buffer<Tile> tiles;
        Buffer<int> keys, bases;
        TreeState state{};
        state.jobs[0] = roots;
        state.tiles = 16;
        Tree tree{control.copy(&state, 1),
                  jobs.reserve(maxJobs),
                  tiles.reserve(maxTiles),
                  keys.reserve(slots),
                  bases.reserve(slots),
                  slots - 1,
                  maxJobs,
                  maxTiles};
        require(cudaMemset(tree.keys, 0xff, slots * sizeof(int)));
        std::vector<TreeNode> initial(roots);
        for (int i = 0; i < roots; ++i)
            initial[i] = {i, wave.frontier[i].patch, 0, 0};
        jobs.copy(initial.data(), roots);
        Tile rootTiles[16];
        for (int k = 0; k < 16; ++k)
            rootTiles[k] = {
                float(k % 4) / 4, float(k % 4 + 1) / 4, float(k / 4) / 4, float(k / 4 + 1) / 4, 0, 1, 1, 1, 1, k};
        tiles.copy(rootTiles, 16);
        int sm, blocks;
        require(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device->ordinal));
        require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, propose_level, 128, 0));
        KernelTimes timing;
        timing.describe("propose", propose_level, 128);
        double level_ms[13]{};
        auto tick = std::chrono::steady_clock::now();
        for (int d = 0; d <= 12; ++d) {
            timing.start();
            propose_level<<<sm * blocks * 4, 128>>>(tree, policy, device->roots.data, d);
            require(cudaGetLastError());
            level_ms[d] = timing.stop();
        }
        control.read(&state, 1, nullptr);
        require(cudaStreamSynchronize(nullptr));
        if (state.failed || state.jobs[13])
            return false;
        int size = 0;
        for (int d = 0; d <= 12; ++d) {
            size += state.jobs[d];
            if (timing.on)
                std::fprintf(stderr, "ASSEMBLY2_PROPOSE level=%d items=%d ms=%.4f\n", d, state.jobs[d], level_ms[d]);
        }
        auto built = std::chrono::steady_clock::now();
        std::vector<Tile> raw(state.tiles);
        tiles.read(raw.data(), raw.size(), nullptr);
        require(cudaStreamSynchronize(nullptr));
        wave.angles(raw);
        Buffer<Patch> exact;
        exact.copy(wave.patches.data(), wave.patches.size());
        Buffer<int> lengths, bad;
        require(cudaMemset(lengths.reserve(roots + 1), 0, (roots + 1) * sizeof(int)));
        require(cudaMemset(bad.reserve(roots), 0, roots * sizeof(int)));
        auto checked = std::chrono::steady_clock::now();
        certify<<<(size + 127) / 128, 128>>>(policy, device->roots.data, exact.data, tree.jobs, size, stats,
                                             lengths.data, bad.data);
        require(cudaGetLastError());
        discard_bad<<<(roots + 127) / 128, 128>>>(bad.data, lengths.data, roots);
        require(cudaGetLastError());
        Buffer<unsigned char> temp;
        std::size_t bytes = 0;
        require(cub::DeviceScan::ExclusiveSum(nullptr, bytes, lengths.data, lengths.data, roots + 1));
        require(cub::DeviceScan::ExclusiveSum(temp.reserve(bytes), bytes, lengths.data, lengths.data, roots + 1));
        int leaves = 0;
        require(cudaMemcpy(&leaves, lengths.data + roots, sizeof(int), cudaMemcpyDeviceToHost));
        wave.invalid.resize(roots);
        bad.read(wave.invalid.data(), roots, nullptr);
        wave.frontier.resize(leaves);
        flatten<<<(roots + 127) / 128, 128>>>(tree.jobs, lengths.data, bad.data, device->terminal.reserve(leaves),
                                              roots);
        require(cudaGetLastError());
        device->terminal.read(wave.frontier.data(), leaves, nullptr);
        require(cudaMemcpy(wave.stats.data(), stats, roots * sizeof(Rays), cudaMemcpyDeviceToHost));
        require(cudaStreamSynchronize(nullptr));
        auto finish = std::chrono::steady_clock::now();
        auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(stderr,
                     "ASSEMBLY2_TREE jobs=%d templates=%d replay=%zu propose_ms=%.3f angles_ms=%.3f verify_ms=%.3f\n",
                     size, state.tiles, std::size_t(std::count(wave.invalid.begin(), wave.invalid.end(), 1)),
                     ms(tick, built), ms(built, checked), ms(checked, finish));
        return true;
    }
}  // namespace
