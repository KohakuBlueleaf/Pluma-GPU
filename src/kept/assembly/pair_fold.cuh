// Clip is complete. Reuse its two 8-byte work arrays as a staging area
// for compact hits, one disjoint interval per fragment. Preserve the order
// of all additions, including the independent per-fragment loss calculation.
namespace pairs {
    struct Segment {
        Pair* first;
        Pair* second;
        __device__ bool push(int j, Hit h) {
            if (j >= hits)
                return false;
            first[j] = {h.piece, __float_as_int(h.mass)};
            second[j] = {__float_as_int(h.offset.x), __float_as_int(h.offset.y)};
            return true;
        }
    };

    __global__ void fold_fragments(View v, Arena a) {
        int size = min(a.nodeLimit, a.sizes->nodes);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
            const Node& node = a.nodes[i];
            if (node.leaf < 0 || !node.f.poly.n)
                continue;
            auto& p = a.pending[i];
            a.queue[1][i] = 0;
            if (!p.count || atomicAdd(&a.leaves[node.leaf].failed, 0))
                continue;
            auto centre = v.senders[a.leaves[node.leaf].piece].centre;
            Segment dst{a.pairs + p.first, a.dense + p.first};
            Result delta{};
            if (!fold_contacts(a, p, centre, delta, dst)) {
                atomicExch(&a.leaves[node.leaf].failed, 1);
                continue;
            }
            a.queue[1][i] = delta.tests;
            p.count = delta.count;
            p.lost = delta.lost;
            p.lostPos = delta.lost_pos;
        }
    }

    // One ordered walk computes all per-fragment offsets and all leaf
    // statistics. The now unused split counter 65 is zero on every band.
    template <int B> __global__ void fold_offsets(int n, Arena a, Group* groups, Summary* results, int capacity) {
        int i = blockIdx.x * B + threadIdx.x;
        LeafResult result{};
        auto& r = result.r;
        bool valid = i < n && !a.leaves[i].failed;
        if (valid) {
            const auto& l = a.leaves[i];
            r.groupStart = l.shadows;
            r.receivers = l.receivers;
            r.tested = l.tested;
            unsigned long long took = 0;
            auto dst = groups + l.shadows;
            for (int k = l.first; k >= 0; k = a.nodes[k].next) {
                const auto& x = a.nodes[k];
                r.splits += x.splits;
                r.empty += x.empty;
                if (!x.f.poly.n)
                    continue;
                if (x.f.owner >= 0)
                    took |= 1ull << x.f.owner;
                auto& p = a.pending[k];
                int g = 0;
                while (g < r.groups && dst[g].face != p.quarter.face)
                    ++g;
                if (g == classes || p.count > hits - r.count) {
                    valid = false;
                    break;
                }
                if (g == r.groups)
                    dst[r.groups++] = {p.quarter.face, {}};
                for (int t = 0; t < 4; ++t)
                    dst[g].quarter[t] += p.quarter.quarter[t];
                r.mass += p.mass;
                r.depth += p.depth;
                r.sink += p.sink;
                r.sink_pos = r.sink_pos + p.sinkPos;
                r.lost += p.lost;
                r.lost_pos = r.lost_pos + p.lostPos;
                r.tests += a.queue[1][k];
                a.queue[0][k] = r.count;
                r.count += p.count;
            }
            r.idle = l.receivers - __popcll(took);
        }
        int base = reserve<B>(valid ? r.count : 0, &a.sizes->frontier[65]);
        if (i >= n)
            return;
        results[i].valid = 0;
        if (valid && base + r.count <= capacity) {
            results[i].save(result);
            // The two fields are free after saving the leaf summary.
            a.leaves[i].first = base;
            a.leaves[i].receivers = r.count;
        }
    }

    // Each group of eight lanes moves fixed-width segments. A fragment's
    // prefix comes from the linked order, independent of scheduling.
    __global__ void fold_fill(Arena a, const Summary* results) {
        int size = min(a.nodeLimit, a.sizes->nodes);
        int lane = threadIdx.x % 8;
        for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 8; i < size; i += blockDim.x * gridDim.x / 8) {
            const auto& x = a.nodes[i];
            if (x.leaf < 0 || !x.f.poly.n || !results[x.leaf].valid)
                continue;
            const auto& p = a.pending[i];
            int start = a.leaves[x.leaf].first + a.queue[0][i];
            for (int j = lane; j < p.count; j += 8) {
                Pair left = a.pairs[p.first + j], right = a.dense[p.first + j];
                a.contacts[start + j] = {left.fragment,
                                         __int_as_float(left.piece),
                                         {__int_as_float(right.fragment), __int_as_float(right.piece)}};
            }
        }
    }
    struct SpanHits {
        Contact* contacts;
        int* links;
        __device__ Hit load(int j) const {
            const auto h = contacts[j];
            return {h.piece, h.area, vec(h.moment)};
        }
        __device__ void store(int j, Hit h) { contacts[j] = {h.piece, h.mass, {h.offset.x, h.offset.y}}; }
        __device__ int& link(int j) const { return links[j]; }
    };
    template<bool runs> __global__ void fold_project(View v, int start, int n, Arena a, Summary* results, int* links, Pool pool) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n || !results[i].valid)
            return;
        const auto& leaf = a.leaves[i];
        LeafResult out{};
        results[i].restore(out);
        out.r.count = leaf.receivers;
        SpanHits list{a.contacts + leaf.first, links + leaf.first};
        auto x = v.items[start + i];
        auto frame = v.roots[x.square].frame;
        const auto& pattern = v.patterns[(~x.patch) / 2];
        int prefix = 0;
        if (!combine_terms<SpanHits, runs>(v, pattern, frame, rotate(frame, pattern.local), list, out, pool, &prefix)) {
            results[i].valid = 0;
            return;
        }
        results[i].save(out);
        // Zero remains invalid. Ordinary fallback leaves store one and
        // have no contiguous prefix. At most hits / 8 blocks are tagged.
        if constexpr (runs)
            if (results[i].valid)
                results[i].valid = 1 + prefix;
    }
}  // namespace pairs
