#pragma once
#include "answer_cache.cuh"
#include "wave_stats.cuh"
#include <cub/block/block_scan.cuh>

namespace bolt::resident::wave {
    // Packet fields are indexed by the dense wave offset. No lane retains
    // ownership after a kernel returns. A negative expected value means
    // that a crossing does not need a private departure check.
    struct Packets {
        Vec3 *d, *point, *weight;
        Vec2* st;
        std::uint64_t *key, *handle;
        Real* cut;
        int *cell, *face, *steps, *events, *shared, *in_face, *expected;
        unsigned char* flags;
        __device__ void put(int i, const Packet& p, int check = -1) const {
            d[i] = p.d;
            point[i] = p.point;
            weight[i] = p.w;
            st[i] = p.st;
            key[i] = p.key;
            handle[i] = p.handle;
            cut[i] = p.cut;
            cell[i] = p.cell;
            face[i] = p.face;
            steps[i] = p.steps;
            events[i] = p.events;
            shared[i] = p.shared;
            in_face[i] = p.in_face;
            expected[i] = check;
            flags[i] = int(p.leave) | (int(p.turned) << 1) | (int(p.one) << 2) | (int(p.mixed) << 3);
        }
        __device__ Packet get(int i) const {
            auto f = flags[i];
            return {d[i],        point[i],    weight[i],   st[i],     key[i],    handle[i],
                    cut[i],      cell[i],     face[i],     steps[i],  events[i], bool(f & 1),
                    bool(f & 2), bool(f & 4), bool(f & 8), shared[i], in_face[i]};
        }
    };
    // Each cell visit has at most one stop and one pilot event. Unusually
    // wide receiver lists roll back their entire origin to the host.
    struct Scratch {
        // Two crossings and up to three copies (deposit, withdrawal,
        // restore) of each answer, including its straight correction.
        static constexpr int row_limit = 2 + 3 * (width + 1);
        AnswerSlot a;
        Entry rows[row_limit];
        Packet stack[law::max_lobes * law::draws + law::max_lobes + 1], home[1];
        Event events[1];
        Stop stops[1];
    };
    struct Node {
        Result r;
        int child, escape;
    };
    struct Totals {
        int next, rows, events, stops, hits, truncated;
    };
    enum Kind { ChannelStep, Direct, Glass, Surface, Pass, Deposit, Shade, Kinds };
    struct Queue {
        Packets in, out;
        Node* nodes;
        int *roots, *ids, *counts, *children;
        Totals* totals;
        Scratch* scratch;
        Entry* rows;
        Event* events;
        Stop* stops;
        int capacity, node_limit, row_limit, event_limit, stop_limit, slots;
        int base, target, offset;
        AnswerCache cache;
        bool compact, cooperative, truncate;
        float relative_cut;
        __device__ bool truncate_branch(Result& r, Colour weight) const {
            if (!truncate || !(r.reason == HostPiece || r.reason == Channel || r.reason == GlassSplit ||
                               r.reason == Wide || r.reason == Lattice))
                return false;
            r = {};
            r.unresolved = weight;
            atomicAdd(&totals->truncated, 1);
            return true;
        }
#ifdef BOLT_KEPT4_COUNTERS
        Stat* stats;
#endif
        static constexpr int bins = 256;
        int *histogram, *sorted;
        __device__ static int bin(int cell, bool leave, bool glass) {
            return int(glass) * bins + ((cell * 2 + int(leave)) & (bins - 1));
        }
        __device__ void push(Kind kind, int i) const {
#if __CUDA_ARCH__ >= 700
            if (compact) {
                const unsigned lanes = __match_any_sync(__activemask(), int(kind));
                const int leader = __ffs(lanes) - 1;
                int offset = 0;
                if ((threadIdx.x & 31) == leader)
                    offset = atomicAdd(counts + kind, __popc(lanes));
                offset = __shfl_sync(lanes, offset, leader);
                ids[kind * slots + offset + __popc(lanes & ((1u << (threadIdx.x & 31)) - 1))] = i;
                return;
            }
#endif
            ids[kind * slots + atomicAdd(counts + kind, 1)] = i;
        }
        __device__ int item(Kind kind, int j) const { return ids[kind * slots + j]; }
    };
    // Normalize home samples in their original order before releasing the
    // independent roots. Each private departure has an expected crossing.
    template <bool Extended> __global__ void roots(View v, Lane* lanes, const int* active, int n, Queue q, Result* results) {
        KEPT4_WATCH(Source);
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        for (int i = tid; i < n; i += gridDim.x * blockDim.x) {
            KEPT4_SAMPLE();
            Walker w{v, lanes[tid]};
            const Origin& o = v.origins[active[i]];
            int previous = -1;
            q.roots[i] = -1;
            for (;;) {
                Packet p{};
                bool home = false;
                int expected = -1;
                int reason = w.packet(o, p, home, &expected);
                if (reason >= 0) {
                    w.r.reason = reason;
                    break;
                }
                if (home) {
                    if ((w.r.reason = w.trace<Extended>(p, true)))
                        break;
                    continue;
                }
                int slot = atomicAdd(&q.totals->next, 1);
                if (slot >= q.capacity || slot >= q.node_limit) {
                    w.r.reason = Space;
                    break;
                }
                // Scale the cutoff to each normalized departure, including
                // private roots whose initial weights vary by source.
                if (q.relative_cut > 0)
                    p.cut = fmaxf(p.cut, peak(p.w) * q.relative_cut);
                q.in.put(slot, p, expected);
                if (previous < 0)
                    q.roots[i] = slot;
                else
                    q.nodes[previous].escape = slot;
                q.nodes[slot].escape = -1;
                previous = slot;
            }
            results[i] = w.r;
        }
    }
    // Keep departures from a common face together through the channel search.
    // A collision changes scheduling only. The full packet identifies the face.
    __device__ inline unsigned departure_bin(Queue q, int k) {
        return (unsigned(q.in.cell[k]) * 31u + unsigned(q.in.face[k])) & (Queue::bins - 1);
    }
    template <bool grouped> __global__ void classify(Queue q, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        q.children[i] = 0;
        q.nodes[q.base + q.offset + i].r = {};
        bool direct = q.in.flags[q.offset + i] & 1;
        if constexpr (grouped)
            if (!direct)
                atomicAdd(q.histogram + departure_bin(q, q.offset + i), 1);
        q.push(direct ? Direct : ChannelStep, i);
    }
    __global__ void group_departures(Queue q) {
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[ChannelStep])
            return;
        int i = q.item(ChannelStep, j);
        q.sorted[atomicAdd(q.histogram + departure_bin(q, q.offset + i), 1)] = i;
    }
    template <bool crossing, bool grouped = false> __global__ void prepare(View v, Queue q) {
        KEPT4_WATCH(crossing ? Cross : Continue);
        constexpr Kind kind = crossing ? ChannelStep : Direct;
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < q.counts[kind]; j += gridDim.x * blockDim.x) {
            KEPT4_SAMPLE();
            int i = grouped ? q.sorted[j] : q.item(kind, j), k = q.offset + i;
            auto& r = q.nodes[q.base + k].r;
            Packet p = q.in.get(k);
            WalkerImpl<Scratch> w{v, q.scratch[i]};
            if constexpr (crossing) {
                int reason = w.cross(p, q.in.expected[k]);
                r = w.r;
                if (reason) {
                    r.reason = reason;
                    continue;
                }
            }
            if (p.cell < 0 || !(peak(p.w) > 0))
                continue;
            if (peak(p.w) <= p.cut || p.steps >= v.cfg.max_steps || p.events >= v.cfg.max_events) {
                r.cut = p.w;
                continue;
            }
            const auto& m = v.cells[p.cell];
            if (!m.traceable) {
                r.reason = Unsupported;
                continue;
            }
            if constexpr (crossing) {
                bool out = false;
                int b = answer_kernel::locate(m.answer, p.face, p.st, kept_gpu::local(v.geo.cells[p.cell], p.d), &out);
                if (out) {
                    r.reason = Channel;
                    continue;
                }
                p.in_face = b >= 0 ? p.face : m.answer.face_count;
                if (b >= 0 && !w.add(Crossing, v.map[m.in + b], p.w)) {
                    r.reason = Space;
                    continue;
                }
                r = w.r;
                q.in.put(k, p);
            }
            if (q.cache.size && v.shares && q.cache.lookup(p, w.lane.a)) {
                atomicAdd(&q.totals->hits, 1);
                q.push(w.lane.a.kind == int(Answer::Kind::EVENT) ? Deposit : Pass, i);
                continue;
            }
            bool glass = m.glass.ior > 0;
            if (q.histogram)
                atomicAdd(q.histogram + Queue::bin(p.cell, p.leave, glass), 1);
            q.push(glass ? Glass : Surface, i);
        }
    }
    // Group the remaining misses by cell and start type. Aliases only
    // affect locality, as the packet still carries the full cell index.
    __global__ void prefixes(Queue q) {
        using Scan = cub::BlockScan<int, Queue::bins>;
        __shared__ typename Scan::TempStorage temp;
        int i = blockIdx.x * Queue::bins + threadIdx.x;
        int offset, total;
        Scan(temp).ExclusiveSum(q.histogram[i], offset, total);
        q.histogram[i] = offset;
    }
    __global__ void regroup(Queue q) {
        bool glass = blockIdx.y;
        Kind kind = glass ? Glass : Surface;
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[kind])
            return;
        int i = q.item(kind, j), k = q.offset + i;
        int bin = Queue::bin(q.in.cell[k], q.in.flags[k] & 1, glass);
        q.sorted[int(glass) * q.slots + atomicAdd(q.histogram + bin, 1)] = i;
    }
    __global__ void remember(View v, Queue q) {
        bool glass = blockIdx.y;
        Kind kind = glass ? Glass : Surface;
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[kind])
            return;
        int i = q.item(kind, j);
        Packet p = q.in.get(q.offset + i);
        // Alpha-tested holes have a separate, reduced answer layout.
        if (!(v.cells[p.cell].mask.factor > 0))
            q.cache.store(p, q.scratch[i].a);
    }
    constexpr int threads = 128;
    template <bool glass> __device__ __forceinline__ void answer_range(View v, Queue q) {
        KEPT4_WATCH(glass ? GlassQuery : Ordinary);
        constexpr Kind kind = glass ? Glass : Surface;
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < q.counts[kind]; j += gridDim.x * blockDim.x) {
            KEPT4_SAMPLE();
            int i = q.sorted ? q.sorted[int(glass) * q.slots + j] : q.item(kind, j);
            Packet p = q.in.get(q.offset + i);
            const auto& m = v.cells[p.cell];
            const auto& c = v.geo.cells[p.cell];
            const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
            auto& a = q.scratch[i].a;
            auto d = kept_gpu::local(c, p.d), from = kept_gpu::local(c, p.point - c.origin);
            if constexpr (glass) {
                auto base = m.answer;
                base.formula = false;
                a.query(base, p, d, from, key);
            } else
                a.query(m.answer, p, d, from, key, m.mask);
            q.push(!a.status && a.kind == int(Answer::Kind::EVENT) ? Deposit : Pass, i);
        }
    }
    template <bool glass> __global__ void answer(View v, Queue q) {
        answer_range<glass>(v, q);
    }
    // Keep ordinary passage and traversal free of the material-law
    // temporary arrays. Only surface hits and masked cells need shading.
    __global__ void intersect_ordinary(View v, Queue q) {
        const int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[Surface])
            return;
        const int i = q.sorted ? q.sorted[j] : q.item(Surface, j);
        const Packet p = q.in.get(q.offset + i);
        const auto& m = v.cells[p.cell];
        if (m.mask.factor > 0) {
            q.push(Shade, i);
            return;
        }
        const auto& c = v.geo.cells[p.cell];
        auto& a = q.scratch[i].a;
        a.query<true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), 0);
        q.push(!a.status && a.kind == int(Answer::Kind::EVENT) ? Shade : Pass, i);
    }
    __global__ void shade_ordinary(View v, Queue q) {
        const int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[Shade])
            return;
        const int i = q.item(Shade, j);
        const Packet p = q.in.get(q.offset + i);
        const auto& m = v.cells[p.cell];
        const auto& c = v.geo.cells[p.cell];
        auto& a = q.scratch[i].a;
        const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
        a.query<false, true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), key, m.mask);
        q.push(!a.status && a.kind == int(Answer::Kind::EVENT) ? Deposit : Pass, i);
    }
    // One warp owns one event. Prefix the per-receiver output counts
    // (one row plus a possible straight-flight correction) in lane order.
    // The shared segment is flushed in contiguous transactions, preserving
    // the two crossing slots already reserved by prepare.
    __global__ void pairs(View v, Queue q) {
        constexpr unsigned full = 0xffffffffu;
        constexpr int warps = threads / 32;
        __shared__ uint4 segment[warps][64];
        int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
        int event = blockIdx.x * warps + warp;
        if (event >= q.counts[Deposit])
            return;
        int i = q.item(Deposit, event), k = q.offset + i;
        auto& s = q.scratch[i];
        auto& a = s.a;
        auto& r = q.nodes[q.base + k].r;
        int out = r.count;
        int base = v.cells[q.in.cell[k]].base;
        bool flight = v.cfg.flight && !(q.in.flags[k] & 2);
        for (int first = 0; first < a.items; first += 32) {
            int j = first + lane;
            bool active = j < a.items;
            bool row = active && a.calls[j] == int(AnswerItem::ADD);
            int key = active ? base + a.index[j] : 0;
            bool bad = active && (a.group[j] || a.sets[j] != int(SetKind::PRIVATE) || base < 0);
            unsigned extra = __ballot_sync(full, active && !row && flight);
            int size = min(32, int(a.items) - first) + __popc(extra);
            bool unsupported = __any_sync(full, bad);
            if (unsupported || __any_sync(full, unsigned(key) >= 1u << 30) || out + size > Scratch::row_limit) {
                if (!lane)
                    r.reason = unsupported ? Unsupported : Space;
                return;
            }
            if (active) {
                int p = lane + __popc(extra & ((1u << lane) - 1));
                uint4 value = make_uint4(unsigned(key) | (unsigned(row ? Row : Incident) << 30),
                                         __float_as_uint(a.x[j]), __float_as_uint(a.y[j]), __float_as_uint(a.z[j]));
                segment[warp][p] = value;
                if (!row && flight) {
                    value.x = unsigned(key) | (unsigned(Straight) << 30);
                    segment[warp][p + 1] = value;
                }
            }
            __syncwarp();
            for (int p = lane; p < size; p += 32) {
                uint4 value = segment[warp][p];
                s.rows[out + p] = {value.x, {__uint_as_float(value.y), __uint_as_float(value.z), __uint_as_float(value.w)}};
            }
            __syncwarp();
            out += size;
        }
        if (!lane)
            r.count = out;
    }
    template <Kind kind, bool Extended = false, bool flat = false> __device__ __forceinline__ void finish_range(View v, Queue q) {
        KEPT4_WATCH(kind == Deposit ? EventRows : Passing);
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < q.counts[kind]; j += gridDim.x * blockDim.x) {
            KEPT4_SAMPLE();
            int i = q.item(kind, j), k = q.offset + i;
            auto& r = q.nodes[q.base + k].r;
            WalkerImpl<Scratch> w{v, q.scratch[i]};
            w.r = r;
            if constexpr (flat)
                if (r.reason)
                    continue;
            w.r.reason = w.trace<Extended, true, kind == Pass, flat>(q.in.get(k), false);
            r = w.r;
            if (!r.reason)
                q.children[i] = w.top;
        }
    }
    __global__ void __launch_bounds__(threads, 3) flat_deposit(View v, Queue q) {
        finish_range<Deposit, false, true>(v, q);
    }
    template <Kind kind, bool Extended = false> __global__ void finish(View v, Queue q) {
        finish_range<kind, Extended>(v, q);
    }
#ifdef BOLT_KEPT4_BOUNDS
    // Ask the compiler for another residency option. Select it only
    // when the device occupancy query predicts more resident blocks.
    __global__ void __launch_bounds__(threads, 3) bounded_answer(View v, Queue q) {
        answer_range<false>(v, q);
    }
    __global__ void __launch_bounds__(threads, 3) bounded_deposit(View v, Queue q) {
        finish_range<Deposit>(v, q);
    }
#endif
    // Assign contiguous child ranges in a block scan. The block allocation
    // order does not affect the parent-local ordinal or the reduction.
    __global__ void emit(Queue q, int n) {
        KEPT4_WATCH(Scatter);
        // The low half holds child offsets, the high half raw row
        // offsets. Both block totals are bounded far below 2^32.
        using Scan = cub::BlockScan<unsigned long long, threads>;
        __shared__ typename Scan::TempStorage temp;
        __shared__ int begin, row_base;
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int count = i < n ? q.children[i] : 0;
        int writes = 0;
        if (i < n && q.cooperative) {
            const auto& r = q.nodes[q.base + q.offset + i].r;
            if (!r.reason)
                writes = r.count;
        }
        unsigned long long prefix, total;
        Scan(temp).ExclusiveSum((static_cast<unsigned long long>(writes) << 32) | count, prefix, total);
        if (!threadIdx.x) {
            begin = atomicAdd(&q.totals->next, int(unsigned(total)));
            if (q.cooperative)
                row_base = atomicAdd(&q.totals->rows, int(total >> 32));
        }
        __syncthreads();
        if (q.cooperative) {
            // Flush long lists in unit-stride warp transactions. A warp
            // iterates only its wide writers. Short lists stay lane-local.
            int first = row_base + int(prefix >> 32);
            if (writes)
                q.nodes[q.base + q.offset + i].r.first = first;
            unsigned mask = __ballot_sync(0xffffffffu, writes >= warpSize / 2 && first + writes <= q.row_limit);
            while (mask) {
                int leader = __ffs(mask) - 1;
                int source = __shfl_sync(0xffffffffu, i, leader);
                int dest = __shfl_sync(0xffffffffu, first, leader);
                int length = __shfl_sync(0xffffffffu, writes, leader);
                for (int j = threadIdx.x % warpSize; j < length; j += warpSize)
                    q.rows[dest + j] = q.scratch[source].rows[j];
                mask &= mask - 1;
            }
        }
        if (i >= n)
            return;
        KEPT4_SAMPLE();
        auto& node = q.nodes[q.base + q.offset + i];
        auto& r = node.r;
        node.child = -1;
        if (r.reason) {
            if (q.truncate)
                q.truncate_branch(r, q.in.weight[q.offset + i]);
            return;
        }
        auto& s = q.scratch[i];
        if (count) {
            const int first = begin + int(unsigned(prefix));
            if (first + count > q.capacity || q.target + first + count > q.node_limit) {
                r.reason = Space;
                return;
            }
            node.child = q.target + first;
            // Host children are pushed in draw order and popped in reverse.
            for (int j = 0; j < count; ++j) {
                q.out.put(first + j, s.stack[count - 1 - j]);
                q.nodes[node.child + j].escape = j + 1 < count ? node.child + j + 1 : node.escape;
            }
        }
        if (r.count) {
            if (!q.cooperative)
                r.first = atomicAdd(&q.totals->rows, r.count);
            if (r.first + r.count > q.row_limit) {
                r.reason = Space;
                return;
            }
            if (!q.cooperative || r.count < warpSize / 2)
                for (int j = 0; j < r.count; ++j)
                    q.rows[r.first + j] = s.rows[j];
        }
        if (r.events) {
            r.start = atomicAdd(&q.totals->events, 1);
            if (r.start >= q.event_limit) {
                r.reason = Space;
                return;
            }
            q.events[r.start] = s.events[0];
        }
        if (r.stopped) {
            r.stop = atomicAdd(&q.totals->stops, 1);
            if (r.stop >= q.stop_limit) {
                r.reason = Space;
                return;
            }
            q.stops[r.stop] = s.stops[0];
        }
    }
#ifdef BOLT_KEPT4_COUNTERS
    struct Distribution {
        unsigned long long items[6], receivers, warp_slots, masked, narrow, no_draw, rejected, many, children, mixed;
    };
    __global__ void histogram(View v, Queue q, Distribution* h) {
        const int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= q.counts[Deposit])
            return;
        const int i = q.item(Deposit, j);
        auto& a = q.scratch[i].a;
        int items = a.items;
        unsigned mask = __activemask();
        int peak = items;
        for (int offset = 16; offset; offset /= 2) {
            int value = __shfl_down_sync(mask, peak, offset);
            if ((threadIdx.x & 31) + offset < __popc(mask))
                peak = max(peak, value);
        }
        if (!(threadIdx.x & 31))
            atomicAdd(&h->warp_slots, 32ull * peak);
        int bin = items == 0 ? 0 : items <= 2 ? 1 : items <= 8 ? 2 : items <= 32 ? 3 : items <= 64 ? 4 : 5;
        atomicAdd(&h->items[bin], 1ull);
        atomicAdd(&h->receivers, (unsigned long long)items);
        if (a.narrow)
            atomicAdd(&h->narrow, 1ull);
        if (v.cells[q.in.cell[q.offset + i]].mask.factor > 0)
            atomicAdd(&h->masked, 1ull);
        if (q.in.flags[q.offset + i] & 8)
            atomicAdd(&h->mixed, 1ull);
        if (q.nodes[q.base + q.offset + i].r.reason)
            atomicAdd(&h->rejected, 1ull);
        if (!q.children[i])
            atomicAdd(&h->no_draw, 1ull);
        if (q.children[i] > 1)
            atomicAdd(&h->many, 1ull);
        atomicAdd(&h->children, (unsigned long long)q.children[i]);
    }
#endif
    // Once the frontier has less than one warp of work per SM, a lane
    // can consume an entire subtree. The output packet pool holds pending
    // siblings, with escape links in exactly the same order as emit().
    template <bool Extended> __global__ void tail(View v, Queue q, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        auto& s = q.scratch[i];
        int node = q.base + i;
        const int end = q.nodes[node].escape;
        Packet p = q.in.get(i);
        int expected = q.in.expected[i];
        while (node != end) {
            auto& a = q.nodes[node];
            a.child = -1;
            WalkerImpl<Scratch> w{v, s};
            if (!p.leave)
                w.r.reason = w.cross(p, expected);
            if (!w.r.reason)
                w.r.reason = w.trace<Extended, false, false, false, true>(p, false);
            auto& r = w.r;
            if (r.reason && q.truncate_branch(r, p.w))
                w.top = 0;
            if (!r.reason && r.count) {
                r.first = atomicAdd(&q.totals->rows, r.count);
                if (r.first + r.count > q.row_limit)
                    r.reason = Space;
                else
                    for (int j = 0; j < r.count; ++j)
                        q.rows[r.first + j] = s.rows[j];
            }
            if (!r.reason && r.events) {
                r.start = atomicAdd(&q.totals->events, 1);
                if (r.start >= q.event_limit)
                    r.reason = Space;
                else
                    q.events[r.start] = s.events[0];
            }
            if (!r.reason && r.stopped) {
                r.stop = atomicAdd(&q.totals->stops, 1);
                if (r.stop >= q.stop_limit)
                    r.reason = Space;
                else
                    q.stops[r.stop] = s.stops[0];
            }
            if (!r.reason && w.top) {
                int first = atomicAdd(&q.totals->next, w.top);
                if (first + w.top > q.capacity || first + w.top > q.node_limit - q.target)
                    r.reason = Space;
                else {
                    a.child = q.target + first;
                    for (int j = 0; j < w.top; ++j) {
                        q.out.put(first + j, s.stack[w.top - 1 - j]);
                        q.nodes[a.child + j].escape = j + 1 < w.top ? a.child + j + 1 : a.escape;
                    }
                }
            }
            a.r = r;
            if (r.reason)
                return; // gather will roll this origin back before following any sibling
            node = a.child >= 0 ? a.child : a.escape;
            if (node != end) {
                p = q.out.get(node - q.target);
                expected = -1;
            }
        }
    }
    // A root and the sequence of child ordinals identify one exact DFS
    // position. Escape links skip completed subtrees in constant time.
    __device__ inline void gather(Walker& w, Queue q, int node) {
        auto& r = w.r;
        while (node >= 0) {
#ifdef BOLT_KEPT4_COUNTERS
            if (q.stats) {
                unsigned m = __activemask();
                if ((threadIdx.x & 31) == __ffs(m) - 1) {
                    atomicAdd(&q.stats[Fold].groups, 1ull);
                    atomicAdd(&q.stats[Fold].live, (unsigned long long)__popc(m));
                }
            }
#endif
            const auto& a = q.nodes[node];
            const auto& x = a.r;
            if (x.reason) {
                r.reason = x.reason;
                r.first = x.first;
                return;
            }
            r.dispatched += x.dispatched;
            r.steps += x.steps;
            r.cut = r.cut + x.cut;
            r.absorbed = r.absorbed + x.absorbed;
            r.sink = r.sink + x.sink;
            r.unresolved = r.unresolved + x.unresolved;
            if (x.events) {
                if (r.events == max_events) {
                    r.reason = EventLimit;
                    return;
                }
                w.lane.events[r.events++] = q.events[x.start];
            }
            if (x.stopped) {
                if (r.stopped == 16) {
                    r.reason = Space;
                    return;
                }
                w.lane.stops[r.stopped++] = q.stops[x.stop];
            }
            for (int j = 0; j < x.count; ++j) {
                auto e = q.rows[x.first + j];
                if (!w.add(e.group(), e.key(), e.weight)) {
                    r.reason = Space;
                    return;
                }
            }
            node = a.child >= 0 ? a.child : a.escape;
        }
    }
}  // namespace bolt::resident::wave
