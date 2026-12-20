// Included inside bolt::resident after the allocation owner State.
namespace {
    // Sorted row entries precede auxiliary groups. Only a stopped origin
    // or one with missing-channel patches can need its row on the host.
    // Offsets may vary with scheduling, order within each slice never does.
    __device__ int group_end(const Entry* rows, int first, int end, unsigned bound) {
        while (first < end) {
            const int m = first + (end-first)/2;
            if (rows[m].tag < bound) first = m+1;
            else end = m;
        }
        return first;
    }
    // Only exception headers cross to the CPU. Successful unpatched
    // origins contribute their work counters once and stay on device.
    __global__ void deliver_exceptions(const Result* results, int n, const Origin* origins, const int* active,
                                       const Entry* rows, Entry* host, Delivery* delivery, DeliveryCounts* counts,
                                       bool host_additive) {
        const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        if (i >= n)
            return;
        const auto& r = results[i];
        const int lane = threadIdx.x % 32;
        int base = 0;
        if (!lane) {
            const auto& o = origins[active[i]];
            const bool missing = !r.reason && o.face != -2 &&
                                 ((o.mass.x > 0 && !(r.sample.x > 0)) || (o.mass.y > 0 && !(r.sample.y > 0)) ||
                                  (o.mass.z > 0 && !(r.sample.z > 0)));
            if (r.reason || r.stopped || (host_additive && missing)) {
                if (!r.reason && r.stopped)
                    base = atomicAdd(&counts->rows, r.count);
                delivery[atomicAdd(&counts->exceptions, 1)] = {i, base, r};
            } else {
                const int seeds = o.end - o.begin;
                atomicAdd(&counts->completed, 1);
                atomicAdd(&counts->seeds, seeds);
                if (o.face != -2)
                    atomicAdd(&counts->lines, seeds);
                atomicAdd(&counts->answers, static_cast<unsigned long long>(r.steps));
                atomicAdd(&counts->dispatches, static_cast<unsigned long long>(r.dispatched));
            }
        }
        if (!r.reason && r.stopped) {
            base = __shfl_sync(0xffffffffu, base, 0);
            for (int j = lane; j < r.count; j += 32)
                host[base + j] = rows[r.first + j];
        }
    }

    __global__ void host_slices(const Result* results, int n, const Origin* origins, const int* active,
                                const Entry* rows, Entry* host, HostSlice* slices, int* count, int entries,
                                int* exceptions) {
        const int i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
        if (i >= n) return;
        const auto& r = results[i];
        const int lane = threadIdx.x % warpSize;
        if (exceptions && !lane) {
            const auto& o = origins[active[i]];
            const bool missing = r.reason == Done && o.face != -2 &&
                                 ((o.mass.x > 0 && !(r.sample.x > 0)) || (o.mass.y > 0 && !(r.sample.y > 0)) ||
                                  (o.mass.z > 0 && !(r.sample.z > 0)));
            if (r.reason != Done || r.stopped || missing)
                exceptions[atomicAdd(count + 1, 1)] = i;
        }
        if (r.reason != Done)
            return;
        int first = 0, base = 0;
        if (!lane) {
            const auto& m = origins[active[i]].mass;
            // A channel with no patch mass needs no missing-channel row.
            if (!r.stopped && (entries == -2 || origins[active[i]].face == -2 ||
                ((!(m.x > 0) || r.sample.x > 0) && (!(m.y > 0) || r.sample.y > 0) &&
                 (!(m.z > 0) || r.sample.z > 0)))) {
                if (entries == -2) {
                    first = r.count;
                    slices[i] = {0, first, 0, 0, 0};
                } else {
                    const auto* src = rows + r.first;
                    const int nr = group_end(src, 0, r.count, unsigned(Crossing)<<30);
                    first = nr;
                    int nc = 0, ni = 0;
                    if (entries >= 0) {
                        const int cross = group_end(src, nr, r.count, unsigned(Incident)<<30);
                        const int private_begin = group_end(src, cross, r.count, (unsigned(Incident)<<30) + unsigned(entries));
                        first = group_end(src, private_begin, r.count, unsigned(Straight)<<30);
                        nc = cross - nr;
                        ni = first - private_begin;
                    }
                    if (r.count > first) base = atomicAdd(count, r.count-first);
                    slices[i] = {base,first,nr,nc,ni};
                }
            } else {
                if (r.count) base = atomicAdd(count, r.count);
                slices[i] = {base,0};
            }
        }
        first = __shfl_sync(0xffffffffu, first, 0);
        base = __shfl_sync(0xffffffffu, base, 0);
        for (int j = lane; j < r.count-first; j += warpSize)
            host[base+j] = rows[r.first+first+j];
    }

    struct PublishedG : DeviceRelation {
        State storage;
    };

    // Source order is global unknown order. A warp cooperates on one segment.
    __global__ void pack_g(int n, const SegmentView* segments, const Entry* patches, const int* start,
                           int* target, Colour* weight, int* source, int* ordinal) {
        const int g = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
        if (g >= n || start[g] == start[g + 1])
            return;
        auto view = segments[g];
        const Entry* entries = view.data ? view.data : patches + view.count;
        for (int i = start[g] + threadIdx.x % warpSize; i < start[g + 1]; i += warpSize) {
            Entry e = entries[i - start[g]];
            target[i] = e.key();
            weight[i] = e.weight;
            source[i] = g;
            ordinal[i] = i;
        }
    }

    // One thread per source maintains the exact two independent ordered sums.
    // Empty rows also get their loss initialized without touching any entries.
    __global__ void account_g(int n, const int* start, const int* target, const Colour* weight,
                              const char* incoming, const Colour* kept, Colour* lost, Colour* landed) {
        const int g = blockIdx.x * blockDim.x + threadIdx.x;
        if (g >= n) return;
        Colour a{}, b{};
        for (int i = start[g]; i < start[g+1]; ++i) {
            if (incoming[target[i]]) b = b + weight[i];
            else a = a + weight[i];
        }
        lost[g] = kept[g] - (a+b);
        if (landed) landed[g] = a;
    }

    struct MaxOffset {
        __host__ __device__ int operator()(int a, int b) const { return a > b ? a : b; }
    };

    template <bool scan> __global__ void transpose_g(int n, int count, const int* sorted, const int* order,
                               const int* source, const Colour* weight, int* start, int* index, Colour* rgb) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) {
            index[i] = source[order[i]];
            rgb[i] = weight[order[i]];
            if constexpr (scan) {
                // Exactly one writer per nonempty target. A prefix maximum
                // propagates the preceding end across empty targets.
                if (i + 1 == count || sorted[i + 1] != sorted[i])
                    start[sorted[i] + 1] = i + 1;
            }
        }
        if (!scan && i <= n) {
            int a = 0, b = count;
            while (a < b) {
                int mid = a + (b - a) / 2;
                if (sorted[mid] < i)
                    a = mid + 1;
                else
                    b = mid;
            }
            start[i] = a;
        }
    }
}

void scan_offsets(std::vector<int>& rows, std::vector<int>& crossings, std::vector<int>& incidents) {
    State tmp;
    int n = int(rows.size());
    auto* data = tmp.allocate<int>(3*size_t(n));
    size_t bytes = 0;
    check(cub::DeviceScan::InclusiveSum(nullptr,bytes,data,data,n));
    auto* scratch = tmp.allocate<char>(bytes);
    std::vector<int>* groups[] = {&rows, &crossings, &incidents};
    for (int k = 0; k < 3; ++k)
        check(kept_copy_async(data + k * n, groups[k]->data(), sizeof(int) * n, cudaMemcpyHostToDevice));
    for (int k = 0; k < 3; ++k)
        check(cub::DeviceScan::InclusiveSum(scratch,bytes,data+k*n,data+k*n,n));
    for (int k = 0; k < 3; ++k)
        check(kept_copy_async(groups[k]->data(), data + k * n, sizeof(int) * n, cudaMemcpyDeviceToHost));
    check(cudaStreamSynchronize(nullptr));
}

std::shared_ptr<const DeviceRelation> publish_g(
    const std::vector<SegmentView>& segments, const std::vector<Entry>& patches, const std::vector<int>& start,
    int* row_out, Colour* row_weight, int* col_start, int* col_in, Colour* col_weight,
        const std::vector<char>& incoming, const std::vector<Colour>& kept, Colour* lost, Colour* landed) {
    static_assert(sizeof(Colour) == 3 * sizeof(float));
    auto g = std::make_shared<PublishedG>();
    check(cudaGetDevice(&g->device));
    const int n = g->unknowns = int(segments.size()), count = g->nnz = start.back();
    g->download = [](DeviceRelation::Csr v, int size, int* index, float* rgb) {
        if (size) {
            check(kept_copy(index, v.index, size * sizeof(int), cudaMemcpyDeviceToHost));
            check(kept_copy(rgb, v.rgb, size * sizeof(Colour), cudaMemcpyDeviceToHost));
        }
    };
    auto& dst = g->storage;
    auto* rows = dst.copy(start);
    auto* target = dst.allocate<int>(count);
    auto* weight = dst.allocate<Colour>(count);
    auto* cols = dst.allocate<int>(size_t(n) + 1);
    auto* index = dst.allocate<int>(count);
    auto* rgb = dst.allocate<Colour>(count);
    g->by_source = {rows, target, reinterpret_cast<float*>(weight)};
    g->by_target = {cols, index, reinterpret_cast<float*>(rgb)};
    State tmp;
    if (count) {
        auto* source = tmp.allocate<int>(count);
        auto* ordinal = tmp.allocate<int>(count);
        auto* sorted = tmp.allocate<int>(count);
        auto* order = tmp.allocate<int>(count);
        auto* input = tmp.copy(incoming);
        auto* flux = input ? tmp.copy(kept) : nullptr;
        auto* delta = input ? tmp.allocate<Colour>(n) : nullptr;
        auto* received = input && landed ? tmp.allocate<Colour>(n) : nullptr;
        auto* views = tmp.copy(segments);
        auto* extra = tmp.copy(patches);
        int warp;
        check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, g->device));
        constexpr int warps = 4;
        pack_g<<<(n + warps - 1) / warps, warps * warp>>>(n, views, extra, rows, target, weight, source, ordinal);
        check(cudaGetLastError());
        if (!col_start) {
            if (row_out)
                check(kept_copy(row_out, target, count * sizeof(int), cudaMemcpyDeviceToHost));
            if (row_weight)
                check(kept_copy(row_weight, weight, count * sizeof(Colour), cudaMemcpyDeviceToHost));
            g->by_target = {};
            return g;
        }
        // A stable target sort keeps ascending source order, including equal keys.
        size_t bytes = 0;
        const int bits = std::max(1, int(std::bit_width(unsigned(n - 1))));
        auto sort = [&](void* scratch) {
            check(cub::DeviceRadixSort::SortPairs(scratch, bytes, target, sorted, ordinal, order, count, 0, bits));
        };
        const char* mode = std::getenv("BOLT_KEPT4_G_SCAN");
        const bool scan = mode && *mode == '1';
        size_t scan_bytes = 0;
        auto prefix = [&](void* scratch) {
            check(cub::DeviceScan::InclusiveScan(scratch, scan_bytes, cols, cols, MaxOffset{}, n + 1));
        };
        sort(nullptr);
        if (scan)
            prefix(nullptr);
        auto* scratch = tmp.allocate<char>(std::max(bytes, scan_bytes));
        sort(scratch);
        if (scan)
            check(cudaMemset(cols, 0, (size_t(n) + 1) * sizeof(int)));
        auto transpose = scan ? transpose_g<true> : transpose_g<false>;
        transpose<<<(std::max(n + 1, count) - 1) / 256 + 1, 256>>>(
            n, count, sorted, order, source, weight, cols, index, rgb);
        check(cudaGetLastError());
        if (scan)
            prefix(scratch);
        if (input) {
            account_g<<<(n + 255) / 256, 256>>>(n, rows, target, weight, input, flux, delta, received);
            check(cudaGetLastError());
            check(kept_copy(lost, delta, n * sizeof(Colour), cudaMemcpyDeviceToHost));
            if (landed)
                check(kept_copy(landed, received, n * sizeof(Colour), cudaMemcpyDeviceToHost));
        }
        // Current CPU dark, coarse and validation consumers require both mirrors.
        if (row_out)
            check(kept_copy(row_out, target, count * sizeof(int), cudaMemcpyDeviceToHost));
        if (row_weight)
            check(kept_copy(row_weight, weight, count * sizeof(Colour), cudaMemcpyDeviceToHost));
        if (col_in)
            check(kept_copy(col_in, index, count * sizeof(int), cudaMemcpyDeviceToHost));
        if (col_weight)
            check(kept_copy(col_weight, rgb, count * sizeof(Colour), cudaMemcpyDeviceToHost));
    } else {
        check(cudaMemset(cols, 0, (size_t(n) + 1) * sizeof(int)));
    }
    if (col_start)
        check(kept_copy(col_start, cols, (size_t(n) + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    std::printf("KEPT_DEVICE_G n=%d nnz=%d patch_entries=%zu\n", n, count, patches.size());
    return g;
}
