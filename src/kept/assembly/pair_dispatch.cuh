namespace pairs {
    struct Scratch {
        static constexpr int fragmentsPerLeaf = 24, pairsPerLeaf = 288;
        static constexpr size_t cost =
            sizeof(Leaf) + 64 * sizeof(Shadow) + fragmentsPerLeaf * (sizeof(Node) + sizeof(Pending) + 2 * sizeof(int)) +
            pairsPerLeaf * (2 * sizeof(Pair) + sizeof(Contact)) + pairsPerLeaf / 32 * sizeof(Masks);
        Buffer<Leaf> leaves;
        Buffer<Shadow> shadows;
        Buffer<Node> nodes;
        Buffer<int> queues[2];
        Buffer<Pending> fragments;
        Buffer<Pair> tasks, dense;
        Buffer<Contact> contacts;
        Buffer<Masks> masks;
        Buffer<Counts> counts;
        Arena a{};
        int grid = 0, threads = 0;
        bool fold = false, runs = false;
        int tailBlocks = 0, splitCalls = 0;
        double tailMs = 0;
        long long np = 0, nf = 0, fallback = 0;
        double seedMs = 0, splitMs = 0, expandMs = 0, clipMs = 0, gatherMs = 0;
        void init(int n, int ordinal) {
            fold = gpu_default_on("BOLT_GPU_ASSEMBLY2_FOLD");
            runs = fold && gpu_default_on("BOLT_GPU_ASSEMBLY2_RUNS");
            int f = n * fragmentsPerLeaf, p = n * pairsPerLeaf;
            a = {leaves.reserve(n),
                 shadows.reserve(n * 64),
                 nodes.reserve(f),
                 {queues[0].reserve(f), queues[1].reserve(f)},
                 fragments.reserve(f),
                 tasks.reserve(p),
                 dense.reserve(p),
                 contacts.reserve(p),
                 masks.reserve((p + 31) / 32),
                 counts.reserve(1),
                 f,
                 p};
            int sm, shared, blocks;
            require(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, ordinal));
            require(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlock, ordinal));
            // Two or four whole warps with an odd-pitched per-lane scratch.
            threads = shared >= 128 * 33 * int(sizeof(Point)) ? 128 : 64;
            require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, advance<64>, 64, 0));
            grid = sm * std::max(1, blocks) * 2;
            if (gpu_default_on("BOLT_GPU_ASSEMBLY2_TAIL")) {
                int cooperative = 0;
                require(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ordinal));
                if (cooperative) {
                    require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, advance_tail<64>, 64, 0));
                    tailBlocks = sm * std::min(2, blocks);
                }
            }
        }
        void run(Scene s, View v, int start, int n, int begin, int levels, const unsigned* bases, unsigned origin, Group* groups,
                 Summary* results, Stripes stripe, Pool pool, int* used, cudaStream_t stream, KernelTimes& t) {
            require(cudaMemsetAsync(a.sizes, 0, sizeof(Counts), stream));
            t.start(stream);
            seed<64><<<(n + 63) / 64, 64, 0, stream>>>(s, v, start, n, bases, origin, a);
            seedMs += t.stop(stream);
            t.start(stream);
            int first = tailBlocks ? std::min(8, levels) : levels;
            splitCalls += first + (first < levels);
            for (int depth = 0; depth < first; ++depth)
                advance<64><<<grid, 64, 0, stream>>>(s, v, a, depth);
            splitMs += t.stop(stream);
            if (first < levels) {
                void* args[] = {&s, &v, &a, &first, &levels};
                t.start(stream);
                require(cudaLaunchCooperativeKernel((const void*)advance_tail<64>, dim3(tailBlocks), dim3(64),
                                                    args, 0, stream));
                double ms = t.stop(stream);
                tailMs += ms;
                splitMs += ms;
            }
            t.start(stream);
            expand<64><<<grid, 64, 0, stream>>>(s, v, a);
            expandMs += t.stop(stream);
            t.start(stream);
            select_pairs<256><<<grid, 256, 0, stream>>>(s, a);
            scatter_pairs<<<grid, 256, 0, stream>>>(a);
            if (threads == 128)
                clip_pairs<128><<<grid, 128, 128 * 33 * sizeof(Point), stream>>>(s, a);
            else
                clip_pairs<64><<<grid, 64, 64 * 33 * sizeof(Point), stream>>>(s, a);
            clipMs += t.stop(stream);
            t.start(stream);
            if (fold) {
                auto* output = results + (start - begin);
                fold_fragments<<<grid,128,0,stream>>>(v,a);
                fold_offsets<128><<<(n+127)/128,128,0,stream>>>(n,a,groups,output,std::min(stripe.slots,a.pairLimit));
                fold_fill<<<grid,128,0,stream>>>(a,output);
                if (runs)
                    fold_project<true><<<(n+63)/64,64,0,stream>>>(v,start,n,a,output,stripe.links,pool);
                else
                    fold_project<false><<<(n+63)/64,64,0,stream>>>(v,start,n,a,output,stripe.links,pool);
            } else {
                gather_pairs<<<(n + 63) / 64, 64, 0, stream>>>(v, start, n, begin, a, groups, results, stripe, pool, used);
            }
            gatherMs += t.stop(stream);
            require(cudaGetLastError());
            if (t.on) {
                Counts c{};
                require(cudaMemcpy(&c, a.sizes, sizeof(c), cudaMemcpyDeviceToHost));
                np += std::min(c.pairs, a.pairLimit);
                nf += std::min(c.nodes, a.nodeLimit);
                std::fprintf(
                    stderr,
                    "ASSEMBLY_PAIR_DEMAND nodes=%d limit=%d raw=%d capacity=%d dense=%d overflow=%d split_fail=%d\n",
                    c.nodes, a.nodeLimit, c.pairs, a.pairLimit, c.dense, c.overflow, c.splitFail);
            }
        }
        void report(KernelTimes& t) {
            if (!grid || !t.on)
                return;
            if (tailBlocks)
                std::fprintf(stderr, "ASSEMBLY_TAIL blocks=%d split_calls=%d tail_ms=%.3f\n", tailBlocks, splitCalls,
                             tailMs);
            std::fprintf(stderr,
                         "ASSEMBLY_PAIRS nodes=%lld pairs=%lld fallback=%lld grid=%d threads=%d shared=%zu seed=%.3f "
                         "split=%.3f expand=%.3f clip=%.3f gather=%.3f\n",
                         nf, np, fallback, grid, threads, threads * 33 * sizeof(Point), seedMs, splitMs, expandMs,
                         clipMs, gatherMs);
        }
    };
}  // namespace pairs
