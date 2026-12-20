// Stable per-leaf lists. The physical order of the frontier is immaterial.
// Every live fragment intersects at most one projected receiver per wave.
namespace pairs {
    using Projection = assembly_gpu::Projection;
    struct Leaf {
        Vec3 d;
        Vec2 at;
        int piece, first, shadows, receivers, tested, failed;
    };
    struct Shadow {
        Bounds b;
        int face;
    };
    struct Node {
        int next, leaf, cursor, splits, empty;
        Fragment f;
    };
    struct Pending {
        int first, count;
        Group quarter;
        Real mass, depth, sink, lost;
        Vec2 sinkPos, lostPos, moment;
        Projection q;
    };
    struct Pair {
        int fragment, piece;
    };
    struct Contact {
        int piece;
        float area;
        Point moment;
    };
    struct Masks {
        unsigned test, hit;
        int first;
    };
    struct Counts {
        int bins[64], frontier[66], nodes, pairs, fallback, dense, overflow, splitFail;
    };
    struct Arena {
        Leaf* leaves;
        Shadow* shadows;
        Node* nodes;
        int* queue[2];
        Pending* pending;
        Pair* pairs;
        Pair* dense;
        Contact* contacts;
        Masks* masks;
        Counts* sizes;
        int nodeLimit, pairLimit;
    };
    // Warp totals are scanned in shared memory. Only the block leader reserves
    // the contiguous output range, and all threads receive exclusive offsets.
    template <int B> __device__ int reserve(int width, int* total) {
        __shared__ int sums[B / 32], base;
        int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
        int n = width;
        for (int step = 1; step < 32; step *= 2) {
            int prev = __shfl_up_sync(0xffffffff, n, step);
            if (lane >= step)
                n += prev;
        }
        if (lane == 31)
            sums[warp] = n;
        __syncthreads();
        if (!threadIdx.x) {
            int size = 0;
            for (int w = 0; w < B / 32; ++w) {
                int count = sums[w];
                sums[w] = size;
                size += count;
            }
            // Saturate reservations far beyond the arena. Large rejected
            // waves must not wrap the signed counter and alias a valid range.
            int old = size ? atomicAdd(total, 0) : 0;
            while (size && old < INT_MAX / 2) {
                int observed = atomicCAS(total, old, old + size);
                if (observed == old)
                    break;
                old = observed;
            }
            base = old;
        }
        __syncthreads();
        int start = base + sums[warp] + n - width;
        __syncthreads();
        return start;
    }
    template <int B>
    __global__ void seed(Scene s, View v, int start, int n, const unsigned* bases, unsigned origin, Arena a) {
        int i = blockIdx.x * B + threadIdx.x;
        Leaf l{};
        int count = 0;
        if (i < n) {
            auto x = v.items[start + i];
            auto range = v.lists[x.square];
            l.piece = v.roots[x.square].piece;
            Sender src = v.senders[l.piece];
            l.d = rotate(src.frame, v.patterns[(~x.patch) / 2].local);
            l.shadows =
                int(bases[x.square] - origin) + min(classes, range.count + 1) * (start + i - v.offsets[x.square]);
            const auto& p = s.geo.pieces[l.piece];
            auto from = s.faces[src.face];
            float dne = dot(l.d, from.n);
            if (!dne || p.begin == p.end || s.geo.polygons[p.begin] == s.geo.polygons[p.begin + 1])
                l.failed = 1;
            else {
                l.at = vec(s.geo.vertices[s.geo.polygons[p.begin]]);
                Vec3 at = from.point(l.at);
                Cone cone(src.frame, l.d, src.pad);
                for (int j = 0; j < range.count; ++j) {
                    auto c = v.faces[range.first + j];
                    if (!cone.keeps(c))
                        continue;
                    ++l.tested;
                    Fragment r;
                    r.face = c.face;
                    int code = project(s, from, l.d, at, dne, r);
                    if (code < 0) {
                        l.failed = 1;
                        break;
                    }
                    if (!code)
                        continue;
                    Bounds box = r.poly.bounds();
                    if (box.misses(vec(p.lo), vec(p.hi)))
                        continue;
                    if (l.receivers == 64) {
                        l.failed = 1;
                        break;
                    }
                    a.shadows[i * 64 + l.receivers++] = {box, c.face};
                }
                if (!l.failed)
                    count = int(p.end - p.begin);
            }
        }
        int first = reserve<B>(count, &a.sizes->nodes);
        int q = reserve<B>(count, &a.sizes->frontier[0]);
        if (i >= n)
            return;
        if (first + count > a.nodeLimit || q + count > a.nodeLimit)
            l.failed = 1;
        l.first = first;
        for (int k = 0; k < count; ++k) {
            if (first + k < a.nodeLimit)
                a.nodes[first + k].leaf = -1;
            if (q + k < a.nodeLimit)
                a.queue[0][q + k] = -1;
            if (l.failed)
                continue;
            auto poly = s.geo.pieces[l.piece].begin + k;
            Fragment f;
            for (auto j = s.geo.polygons[poly]; j < s.geo.polygons[poly + 1]; ++j)
                if (!f.poly.push(vec(s.geo.vertices[j]))) {
                    l.failed = 1;
                    break;
                }
            if (f.poly.n < 3)
                l.failed = 1;
            if (l.failed)
                continue;
            a.nodes[first + k] = {k + 1 == count ? -1 : first + k + 1, i, 0, 0, 0, f};
            a.queue[0][q + k] = first + k;
        }
        a.leaves[i] = l;
    }
    struct Children {
        Fragment items[12];
        int n = 0;
        BOLT_HOST_DEVICE bool add(const Poly& p, const Fragment& owner) {
            if (n == 12)
                return false;
            items[n++] = {p, owner.face, owner.owner, owner.depth};
            return true;
        }
    };
    template <int B> __device__ __forceinline__ void split_level(Scene s, View v, Arena a, int level) {
        int size = min(a.nodeLimit, a.sizes->frontier[level]);
        for (int base = blockIdx.x * B; base < size; base += gridDim.x * B) {
            int i = base + threadIdx.x;
            int id = i < size ? a.queue[level & 1][i] : -1;
            Children children;
            int cursor = 0, count = 0, old = -1, leaf = -1, remain = 0;
            if (id >= 0) {
                Node& node = a.nodes[id];
                leaf = node.leaf;
                const Leaf& l = a.leaves[leaf];
                Bounds b = node.f.poly.bounds();
                cursor = node.cursor;
                while (cursor < l.receivers) {
                    auto r = a.shadows[leaf * 64 + cursor].b;
                    if (!b.misses(r.lo, r.hi))
                        break;
                    ++cursor;
                }
                if (cursor < l.receivers) {
                    Fragment r;
                    r.face = a.shadows[leaf * 64 + cursor].face;
                    r.owner = cursor++;
                    auto from = s.faces[v.senders[l.piece].face];
                    Result delta{};
                    if (project(s, from, l.d, from.point(l.at), dot(l.d, from.n), r) != 1 ||
                        !split(node.f, r, l.at, s.merge, children, delta)) {
                        atomicAdd(&a.sizes->splitFail, 1);
                        atomicExch(&a.leaves[leaf].failed, 1);
                    } else {
                        count = children.n;
                        old = node.next;
                        node.splits += delta.splits;
                        node.empty += delta.empty;
                        if (!count)
                            node.f.poly.n = 0;
                        remain = cursor < l.receivers ? count : 0;
                    }
                }
            }
            int extra = reserve<B>(max(0, count - 1), &a.sizes->nodes);
            int pos = reserve<B>(remain, &a.sizes->frontier[level + 1]);
            bool bad = (count > 1 && extra + count - 1 > a.nodeLimit) || (remain && pos + remain > a.nodeLimit);
            if (bad)
                atomicExch(&a.leaves[leaf].failed, 1);
            for (int k = 0; k < count; ++k) {
                int dest = k ? extra + k - 1 : id;
                if (k < remain && pos + k < a.nodeLimit)
                    a.queue[(level + 1) & 1][pos + k] = bad ? -1 : dest;
                if (bad) {
                    if (k && dest < a.nodeLimit)
                        a.nodes[dest].leaf = -1;
                    continue;
                }
                int next = k + 1 < count ? extra + k : old;
                if (k)
                    a.nodes[dest] = {next, leaf, cursor, 0, 0, children.items[k]};
                else {
                    Node& parent = a.nodes[id];
                    parent.f = children.items[0];
                    parent.next = next;
                    parent.cursor = cursor;
                }
            }
        }
    }

    template <int B> __global__ void advance(Scene s, View v, Arena a, int level) {
        split_level<B>(s, v, a, level);
    }

    // All blocks are resident for this cooperative launch. The barrier
    // publishes the next frontier before any lane tests its count.
    template <int B> __global__ void advance_tail(Scene s, View v, Arena a, int first, int levels) {
        auto grid = cooperative_groups::this_grid();
        for (int level = first; level < levels; ++level) {
            if (!a.sizes->frontier[level])
                break;
            split_level<B>(s, v, a, level);
            grid.sync();
        }
    }
