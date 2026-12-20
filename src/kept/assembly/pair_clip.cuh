// Each terminal fragment owns a contiguous range of the row-major grid.
// Projection and grouping happen once, before the pair kernel.
struct Projected {
    Pending* dst;
    BOLT_HOST_DEVICE bool push(int, Hit) { return false; }
    BOLT_HOST_DEVICE bool queue(Scene s, const Face& to, const Projection& q, Vec2 moment) {
        dst->q = q;
        dst->moment = moment;
        int a = interval(q.lo.x, to.nu), b = interval(q.hi.x, to.nu);
        for (int y = interval(q.lo.y, to.nv); y <= interval(q.hi.y, to.nv); ++y) {
            int row = to.grid + y * to.nu;
            int n = s.offsets[row + b + 1] - s.offsets[row + a];
            if (n > 65535 - dst->count)
                return false;
            dst->count += n;
        }
        return true;
    }
};
template <int B> __global__ void expand(Scene s, View v, Arena a) {
    int size = min(a.sizes->nodes, a.nodeLimit);
    for (int base = blockIdx.x * B; base < size; base += gridDim.x * B) {
        int i = base + threadIdx.x, count = 0, leaf = -1;
        if (i < size && (leaf = a.nodes[i].leaf) >= 0) {
            const Node& x = a.nodes[i];
            if (x.f.poly.n) {
                auto& p = a.pending[i];
                p.count = 0;
                p.q.size = 0;
                const Leaf& l = a.leaves[leaf];
                auto src = v.senders[l.piece];
                auto area = s.geo.pieces[l.piece].area;
                Result delta{};
                Projected output{&p};
                if (!quarters(x.f, src.median, s.merge, area, delta, &p.quarter) ||
                    !distribute<true, true>(s, s.faces[src.face], l.at, src.centre, l.d, area, x.f, delta, output)) {
                    atomicExch(&a.leaves[leaf].failed, 1);
                } else {
                    p.mass = delta.mass;
                    p.depth = delta.depth;
                    p.lost = !p.count && p.q.size ? delta.mass : delta.lost;
                    p.sink = delta.sink;
                    p.lostPos = !p.count && p.q.size ? p.moment : delta.lost_pos;
                    p.sinkPos = delta.sink_pos;
                    count = p.count;
                }
            }
        }
        int start = reserve<B>(count, &a.sizes->pairs);
        if (count) {
            auto& p = a.pending[i];
            p.first = start;
            const auto& to = s.faces[a.nodes[i].f.face];
            int left = interval(p.q.lo.x, to.nu), right = interval(p.q.hi.x, to.nu);
            for (int y = interval(p.q.lo.y, to.nv); y <= interval(p.q.hi.y, to.nv); ++y) {
                int row = to.grid + y * to.nu;
                for (int j = s.offsets[row + left]; j < s.offsets[row + right + 1] && start < a.pairLimit; ++j)
                    a.pairs[start++] = {i, s.ids[j]};
            }
            if (p.first + count > a.pairLimit) {
                atomicAdd(&a.sizes->overflow, 1);
                atomicExch(&a.leaves[leaf].failed, 1);
            }
        }
    }
}
// Remove bounds misses and shared pieces before entering divergent polygon
// arithmetic. A warp descriptor maps original offsets to compact contacts.
template <int B> __global__ void select_pairs(Scene s, Arena a) {
    __shared__ int offset[64];
    int size = min(a.sizes->pairs, a.pairLimit);
    int lane = threadIdx.x % 32;
    for (int base = blockIdx.x * B; base < size; base += gridDim.x * B) {
        int i = base + threadIdx.x;
        if (threadIdx.x < 64)
            offset[threadIdx.x] = 0;
        __syncthreads();
        int key = -1, rank = 0;
        Pair p{};
        bool tested = false, take = false;
        if (i < size) {
            p = a.pairs[i];
            const auto& r = s.geo.pieces[p.piece];
            const auto& q = a.pending[p.fragment].q;
            tested = !(r.lo.x > q.hi.x || q.lo.x > r.hi.x || r.lo.y > q.hi.y || q.lo.y > r.hi.y);
            take = tested && !r.shared;
            if (take) {
                int n = int(r.end - r.begin);
                if (n == 1 && s.geo.polygons[r.end] - s.geo.polygons[r.begin] == 4) {
                    int edges = int(q.lo.x < r.lo.x) | (int(q.hi.x > r.hi.x) << 1) | (int(q.lo.y < r.lo.y) << 2) |
                                (int(q.hi.y > r.hi.y) << 3);
                    key = edges + (q.size == 4 ? 0 : q.size == 3 ? 16 : 32);
                } else {
                    int kind = n == 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
                    key = 48 + kind * 4 + min(3, max(0, q.size - 3));
                }
                rank = atomicAdd(offset + key, 1);
            }
        }
        unsigned tests = __ballot_sync(0xffffffff, tested);
        unsigned mask = __ballot_sync(0xffffffff, take);
        int pos = reserve<B>(int(take), &a.sizes->dense);
        if (!lane && i < size)
            a.masks[i / 32] = {tests, mask, pos};
        // reserve synchronizes the block after the shared histogram.
        if (threadIdx.x < 64) {
            int count = offset[threadIdx.x];
            if (count)
                offset[threadIdx.x] = atomicAdd(a.sizes->bins + threadIdx.x, count);
        }
        __syncthreads();
        if (take) {
            a.dense[pos] = p;
            // Reuse the contact slots before clipping. Store integer ranks
            // separately so large bins retain all index bits.
            a.contacts[pos].piece = offset[key] + rank;
            a.contacts[pos].area = float(key);
        }
        __syncthreads();
    }
}
__global__ void scatter_pairs(Arena a) {
    __shared__ int start[64];
    if (threadIdx.x < 32) {
        int k = threadIdx.x * 2;
        int first = a.sizes->bins[k], second = a.sizes->bins[k + 1];
        int total = first + second;
        for (int step = 1; step < 32; step *= 2) {
            int prev = __shfl_up_sync(0xffffffff, total, step);
            if (threadIdx.x >= step)
                total += prev;
        }
        start[k] = total - first - second;
        start[k + 1] = total - second;
    }
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.sizes->dense; i += blockDim.x * gridDim.x) {
        int pos = start[int(a.contacts[i].area)] + a.contacts[i].piece;
        a.pairs[pos] = {i, a.dense[i].fragment};
    }
}
// A lane owns both 16-point buffers. Odd pitch rotates bank assignments.
template <int B> __global__ void clip_pairs(Scene s, Arena a) {
    extern __shared__ Point points[];
    // Each warp owns four adjacent stripes per tile. Refill idle lanes
    // between polygon intersections. No lane leaves the warp while another
    // lane still has polygons, and no global cursor or atomic is required.
    int lane = threadIdx.x % 32;
    int tile = 4 * (blockIdx.x * B + threadIdx.x - lane);
    int size = a.sizes->dense;
    int cursor = 0, id = -1;
    Pair p{};
    size_t next = 0, stop = 0;
    assembly_gpu::Result h{};
    for (;;) {
        unsigned free = __ballot_sync(0xffffffff, id < 0);
        if (id < 0) {
            int slot = cursor + __popc(free & ((1u << lane) - 1));
            size_t i = tile + size_t(slot / 128) * (4 * B * gridDim.x) + slot % 128;
            if (i < size_t(size)) {
                auto entry = a.pairs[i];
                id = entry.fragment;
                p = {entry.piece, a.dense[id].piece};
                const auto& r = s.geo.pieces[p.piece];
                next = r.begin;
                stop = r.end;
                h = {};
            }
        }
        cursor += __popc(free);
        if (!__any_sync(0xffffffff, id >= 0))
            break;
        if (id >= 0) {
            const auto& q = a.pending[p.fragment].q;
            bool ok = true;
            if (next < stop) {
                auto start = s.geo.polygons[next];
                auto end = s.geo.polygons[++next];
                ok = assembly_gpu::clip<16, true, true>(q, s.geo.vertices + start, end - start, h,
                                                        points + threadIdx.x * 33);
            }
            if (!ok || next == stop) {
                float limit = s.touch * fminf(s.geo.pieces[p.piece].area, q.area);
                int piece = !ok ? -2 : h.area > limit ? p.piece : -1;
                a.contacts[id] = {piece, h.area, h.moment};
                id = -1;
            }
        }
    }
}
template<class Output>
__device__ bool fold_contacts(Arena a, const Pending& p, Vec2 centre, Result& out, Output& hitsOut) {
    if (!p.count) {
        out.lost += p.lost;
        out.lost_pos = out.lost_pos + p.lostPos;
        return true;
    }
    float landed = 0;
    Vec2 moved{};
    int end = p.first + p.count;
    for (int j = p.first; j < end; j = (j | 31) + 1) {
        Masks m = a.masks[j / 32];
        unsigned range = (0xffffffffu << (j % 32)) & (0xffffffffu >> max(0, (j | 31) + 1 - end));
        out.tests += __popc(m.test & range);
        unsigned active = m.hit & range;
        int pos = m.first + __popc(m.hit & ((1u << (j % 32)) - 1));
        for (; active; active &= active - 1) {
            auto h = a.contacts[pos++];
            if (h.piece == -2)
                return false;
            if (h.piece < 0)
                continue;
            landed += h.area;
            float share = p.mass * (h.area / p.q.area);
            Vec2 offset = (1.f / h.area) * vec(h.moment) - centre;
            moved = moved + share * offset;
            if (!hitsOut.push(out.count++, {h.piece, share, offset}))
                return false;
        }
    }
    out.lost += p.mass * (1.f - landed / p.q.area);
    out.lost_pos = out.lost_pos + (p.moment - moved);
    return true;
}
__device__ bool integrate(Arena a, int i, Vec2 centre, Result& out, Group* groups, Stripe& hitsOut) {
    const auto& p = a.pending[i];
    int g = 0;
    while (g < out.groups && groups[g].face != p.quarter.face)
        ++g;
    if (g == classes)
        return false;
    if (g == out.groups)
        groups[out.groups++] = {p.quarter.face, {}};
    for (int k = 0; k < 4; ++k)
        groups[g].quarter[k] += p.quarter.quarter[k];
    out.mass += p.mass;
    out.depth += p.depth;
    out.sink += p.sink;
    out.sink_pos = out.sink_pos + p.sinkPos;
    return fold_contacts(a, p, centre, out, hitsOut);
}
__global__ void gather_pairs(View v, int start, int n, int begin, Arena a, Group* groups, Summary* results,
                             Stripes stripe, Pool pool, int* used) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto& summary = results[start + i - begin];
    summary.valid = 0;
    auto& l = a.leaves[i];
    if (l.failed)
        return;
    LeafResult output{};
    auto& r = output.r;
    r.groupStart = l.shadows;
    r.receivers = l.receivers;
    r.tested = l.tested;
    auto src = v.senders[l.piece];
    Stripe list{stripe, i, n, used, {}};
    unsigned long long took = 0;
    for (int node = l.first; node >= 0; node = a.nodes[node].next) {
        const Node& x = a.nodes[node];
        r.splits += x.splits;
        r.empty += x.empty;
        if (!x.f.poly.n)
            continue;
        if (x.f.owner >= 0)
            took |= 1ull << x.f.owner;
        if (!integrate(a, node, src.centre, r, groups + r.groupStart, list))
            return;
    }
    r.idle = l.receivers - __popcll(took);
    auto x = v.items[start + i];
    auto frame = v.roots[x.square].frame;
    auto& pattern = v.patterns[(~x.patch) / 2];
    if (!combine_terms(v, pattern, frame, rotate(frame, pattern.local), list, output, pool))
        return;
    summary.save(output);
}
}  // namespace pairs
