#include "bolt/unified/scope_budget.hpp"
#include "kept_wave_fast.hpp"
#include "bolt/core/gpu_fast.hpp"
#include "continuation.cuh"
#include "kept_shade_hw.cuh"
#include "answer_cache.cuh"
#include "segment_sort.cuh"
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace bolt::kept_wave_fast {
    using namespace bolt::resident;

    bool requested() {
        const char* s = std::getenv("BOLT_KEPT_WAVE_FAST");
        return s && std::strcmp(s, "1") == 0;
    }

    namespace {
        constexpr int kThreads = 128;
        constexpr int kBins = 256;

        void check(cudaError_t err) {
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("KEPT_WAVE_FAST ") + cudaGetErrorString(err));
        }

        struct Counters {
            int next, rows, events, stops, live;
        };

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

        // Full per-slot scratch (used only by fast_tail and legacy fog/non-direct fallback).
        static constexpr int kMaxStack = law::max_lobes * law::draws + law::max_lobes + 1;
        static constexpr int kCrossLimit = 4;
        struct Scratch {
            static constexpr int row_limit = 2 + 3 * (width + 1);
            AnswerSlot a;
            Entry rows[row_limit];
            Packet stack[kMaxStack], home[1];
            Event events[1];
            Stop stops[1];
        };

        // Lightweight SoA proxies for WalkerImpl in the flat direct_rows wave loop:
        // completely eliminates the 18 KB/slot Scratch AoS stride from every wave kernel.
        struct CrossProxy {
            static constexpr int row_limit = kCrossLimit;
            Entry* rows;
        };
        struct RecordProxy {
            static constexpr int row_limit = 0;
            AnswerSlot& a;
            Event* events;
            Stop* stops;
            Entry* rows = nullptr;
        };
        struct DrawProxy {
            static constexpr int row_limit = Scratch::row_limit;
            AnswerSlot& a;
            Packet (&stack)[kMaxStack];
            Packet home[1];
            Entry* rows;
        };
        struct PassProxy {
            static constexpr int row_limit = kCrossLimit;
            AnswerSlot& a;
            Entry* rows;
            Packet (&stack)[kMaxStack];
            Packet home[1];
            Event* events;
            Stop* stops;
        };

        // Lean warp-fold scratch (no Packet stack[192], no AnswerSlot a: ~34 KB smaller than Lane).
        struct FoldScratch {
            Entry rows[max_rows];
            short link[max_rows];
            Event events[max_events];
            Stop stops[16];
        };

        struct Node {
            Result r;
            int child, escape;
        };

        struct Totals {
            int next, rows, events, stops, hits, queries;
            unsigned long long wf2_hits[5];
        };

        enum Kind {
            ChannelStep,
            Direct,
            Glass,
            Surface,
            PassRay,
            Deposit,
            Shade,
            ShadeMask,
            DepositDraw,
            ShadeUniform,
            ShadeLawLambert,
            ShadeLawMirror,
            ShadeLawRough,
            ShadeOther,
            Kinds
        };

        struct DepState {
            Colour sum;
            Real share;
            unsigned char row;
        };

        static constexpr int kTileZeroInts = 32 + 5 * kBins;  // counts(32) + hist(2*256) + hist_cross + hist_shade + hist_dep

        struct Queue {
            Packets in, out;
            Node* nodes;
            int *roots, *ids, *counts, *children;
            Totals* totals;
            AnswerSlot* answers;
            Entry* cross_rows;
            Packet* slot_stacks;
            Event* slot_events;
            Stop* slot_stops;
            Scratch* scratch;
            int scratch_cap;
            DepState* dep_state;
            int* hit_patch;
            unsigned char* direct_written;
            Entry* rows;
            Event* events;
            Stop* stops;
            int capacity, node_limit, row_limit, event_limit, stop_limit, slots;
            int base, target, offset;
            int *tile_zero, *hist, *sorted;
            int *hist_cross, *hist_shade, *hist_dep;
            int *hist2, *sorted2;
            bolt::resident::wave::AnswerCache cache;
            unsigned *cub_keys_in, *cub_keys_out;
            int *cub_vals_in, *cub_vals_out;
            unsigned char* cub_temp;
            size_t cub_temp_bytes;

            __device__ static int surface_bin(int cell, bool leave, bool glass) {
                return int(glass) * kBins + ((cell * 2 + int(leave)) & (kBins - 1));
            }
            __device__ void push(Kind kind, int i) const {
#if __CUDA_ARCH__ >= 700
                const unsigned lanes = __match_any_sync(__activemask(), int(kind));
                const int leader = __ffs(lanes) - 1;
                int off = 0;
                if ((threadIdx.x & 31) == leader)
                    off = atomicAdd(counts + kind, __popc(lanes));
                off = __shfl_sync(lanes, off, leader);
                ids[kind * slots + off + __popc(lanes & ((1u << (threadIdx.x & 31)) - 1))] = i;
#else
                ids[kind * slots + atomicAdd(counts + kind, 1)] = i;
#endif
            }
            __device__ int item(Kind kind, int j) const { return ids[kind * slots + j]; }
        };

        // Exact 24-bit keys for CUB DeviceRadixSort::SortPairs (zero hash aliasing, zero atomics).
        enum CubMode { CubCross = 0, CubSurface = 1, CubShade = 2, CubDeposit = 3 };

        template <CubMode Mode, Kind K>
        __global__ void build_cub_keys(View v, Queue q) {
            const int n = q.counts[K];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(K, j);
                const int k = q.offset + i;
                const unsigned cell = static_cast<unsigned>(q.in.cell[k]) & 0x3fffu;
                unsigned key = 0;
                if constexpr (Mode == CubCross) {
                    const unsigned face = static_cast<unsigned>(q.in.face[k]) & 0x3fu;
                    key = (cell << 6) | face;
                } else if constexpr (Mode == CubSurface) {
                    const unsigned leave = (q.in.flags[k] & 1u);
                    const Vec3 d = q.in.d[k];
                    const unsigned oct = (d.x < 0 ? 4u : 0u) | (d.y < 0 ? 2u : 0u) | (d.z < 0 ? 1u : 0u);
                    key = (cell << 4) | (leave << 3) | oct;
                } else if constexpr (Mode == CubShade) {
                    const unsigned piece = static_cast<unsigned>(q.answers[i].piece) & 0x3ffu;
                    key = (cell << 10) | piece;
                } else {
                    const auto& a = q.answers[i];
                    const unsigned lines = a.lines > 0 ? 1u : 0u;
                    const unsigned piece = static_cast<unsigned>(a.piece) & 0x1ffu;
                    key = (lines << 23) | (cell << 9) | piece;
                }
                q.cub_keys_in[j] = key;
                q.cub_vals_in[j] = i;
            }
        }

        template <CubMode Mode, Kind K>
        void cub_sort_kind(View v, Queue& q, int count, int bin_blocks, int end_bit) {
            if (count <= 0) return;
            const int g = std::min(bin_blocks, (count + kThreads - 1) / kThreads);
            build_cub_keys<Mode, K><<<g, kThreads>>>(v, q);
            size_t tmp = q.cub_temp_bytes;
            check(cub::DeviceRadixSort::SortPairs(q.cub_temp, tmp, q.cub_keys_in, q.cub_keys_out, q.cub_vals_in,
                                                  q.cub_vals_out, count, 0, end_bit));
        }

        // 256-bin counting sort helpers for ChannelStep, Shade, and Deposit.
        enum SortMode { SortCross = 0, SortShade = 1, SortDeposit = 2 };

        template <SortMode Mode>
        __device__ __forceinline__ int sort_bin(const View& v, const Queue& q, int i) {
            const int k = q.offset + i;
            const int cell = q.in.cell[k];
            if constexpr (Mode == SortCross) {
                const int face = q.in.face[k];
                return (cell * 7 + face) & (kBins - 1);
            } else if constexpr (Mode == SortShade) {
                const int piece = q.answers[i].piece;
                return ((cell * 31) ^ (piece * 13)) & (kBins - 1);
            } else {
                const auto& a = q.answers[i];
                const int has_lines = a.lines > 0 ? 128 : 0;
                const int wide = a.items > 8 ? 64 : 0;
                return has_lines | wide | (((cell * 13) ^ (a.piece & 63)) & 63);
            }
        }

        template <SortMode Mode, Kind K>
        __global__ void bin_histogram(View v, Queue q) {
            const int n = q.counts[K];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(K, j);
                atomicAdd(q.hist2 + sort_bin<Mode>(v, q, i), 1);
            }
        }

        __global__ void prefix_256(int* hist) {
            using Scan = cub::BlockScan<int, kBins>;
            __shared__ typename Scan::TempStorage temp;
            int i = threadIdx.x;
            int off, tot;
            Scan(temp).ExclusiveSum(hist[i], off, tot);
            hist[i] = off;
        }

        template <SortMode Mode, Kind K>
        __global__ void bin_scatter(View v, Queue q, int* hist) {
            const int n = q.counts[K];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(K, j);
                const int dst = atomicAdd(hist + sort_bin<Mode>(v, q, i), 1);
                q.sorted2[dst] = i;
            }
        }

        template <bool Extended, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_roots(View v, Lane* lanes, const int* active, int n, Queue q, Result* results) {
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            for (int i = tid; i < n; i += gridDim.x * blockDim.x) {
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

        __global__ void fast_classify(Queue q, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            q.children[i] = 0;
            q.direct_written[i] = 0;
            const int k = q.offset + i;
            q.nodes[q.base + k].r = {};
            const bool direct = (q.in.flags[k] & 1) != 0;
            if (!direct) {
                const int b = (q.in.cell[k] * 7 + q.in.face[k]) & (kBins - 1);
                atomicAdd(q.hist_cross + b, 1);
            }
            q.push(direct ? Direct : ChannelStep, i);
        }

        // Split prepare<true> into two low-register kernels: cross_only + locate_route.
        template <bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_cross_only(View v, Queue q) {
            const int n = q.counts[ChannelStep];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = sorted_in ? q.sorted2[j] : q.item(ChannelStep, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                Packet p = q.in.get(k);
                CrossProxy cp{q.cross_rows + size_t(i) * kCrossLimit};
                WalkerImpl<CrossProxy> w{v, cp};
                int reason = w.cross(p, q.in.expected[k]);
                r = w.r;
                if (reason) {
                    r.reason = reason;
                } else {
                    q.in.put(k, p);
                }
            }
        }

        template <bool sorted_in>
        __global__ void __launch_bounds__(kThreads, 8)
        fast_locate_route(View v, Queue q) {
            const int n = q.counts[ChannelStep];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = sorted_in ? q.sorted2[j] : q.item(ChannelStep, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                if (r.reason) continue;
                Packet p = q.in.get(k);
                if (p.cell < 0 || !(peak(p.w) > 0)) continue;
                if (peak(p.w) <= p.cut || p.steps >= v.cfg.max_steps || p.events >= v.cfg.max_events) {
                    r.cut = p.w;
                    continue;
                }
                const auto& m = v.cells[p.cell];
                if (!m.traceable) {
                    r.reason = Unsupported;
                    continue;
                }
                bool out = false;
                int b = answer_kernel::locate(m.answer, p.face, p.st, kept_gpu::local(v.geo.cells[p.cell], p.d), &out);
                if (out) {
                    r.reason = Channel;
                    continue;
                }
                p.in_face = b >= 0 ? p.face : m.answer.face_count;
                if (b >= 0) {
                    CrossProxy cp{q.cross_rows + size_t(i) * kCrossLimit};
                    WalkerImpl<CrossProxy> w{v, cp};
                    w.r = r;
                    if (!w.add(Crossing, v.map[m.in + b], p.w)) {
                        r.reason = Space;
                        continue;
                    }
                    r = w.r;
                }
                q.in.put(k, p);
                if (q.cache.size && v.shares) {
                    atomicAdd(&q.totals->queries, 1);
                    if (q.cache.lookup(p, q.answers[i])) {
                        atomicAdd(&q.totals->hits, 1);
                        q.push(q.answers[i].kind == int(Answer::Kind::EVENT) ? Deposit : PassRay, i);
                        continue;
                    }
                }
                bool glass = m.glass.ior > 0;
                atomicAdd(q.hist + Queue::surface_bin(p.cell, p.leave, glass), 1);
                q.push(glass ? Glass : Surface, i);
            }
        }

        __global__ void fast_remember(Queue q) {
            const Kind kind = blockIdx.y ? Deposit : PassRay;
            const int n = q.counts[kind];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(kind, j);
                q.cache.store(q.in.get(q.offset + i), q.answers[i]);
            }
        }

        // Dedicated lightweight two-stage flat_deposit (no WalkerImpl::trace bloat):
        // Stage 1: fast_deposit_record (low-reg, finishes all no-child events immediately).
        template <bool sorted_in, bool direct_rows>
        __global__ void __launch_bounds__(kThreads, 8)
        fast_deposit_record(View v, Queue q) {
            const int n = q.counts[Deposit];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = sorted_in ? q.sorted2[j] : q.item(Deposit, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                if (r.reason) continue;
                Packet p = q.in.get(k);
                if (p.cell < 0 || !(peak(p.w) > 0)) continue;
                const auto& m = v.cells[p.cell];
                if (!m.traceable) {
                    r.reason = Unsupported;
                    continue;
                }
                const auto& c = v.geo.cells[p.cell];
                const Vec3 d = kept_gpu::local(c, p.d);
                ++p.steps;
                ++r.steps;
                if (p.leave) ++r.dispatched;
                auto& a = q.answers[i];
                if (m.glass.ior > 0) {
                    if (!a.status && a.kind == int(Answer::Kind::EVENT)) {
                        const int chain = p.leave ? int(p.handle >> 40) : 0;
                        if (chain >= v.cfg.glass_limit) {
                            r.unresolved = r.unresolved + p.w;
                            continue;
                        }
                        a.word[0] |= std::uint64_t(chain + 1) << 40;
                    }
                }
                if (a.status) {
                    r.first = p.cell;
                    r.reason = a.kind == int(AnswerHost::LAW) ? HostLaw : HostPiece;
                    continue;
                }
                Colour sum{};
                bool row = false;
                const Entry* row_src = direct_rows ? (q.rows + r.first) : q.scratch[i].rows;
                for (int t = 0; t < r.count; ++t) {
                    const auto& entry = row_src[t];
                    if (entry.group() == Row) {
                        sum = sum + entry.weight;
                        row = true;
                    }
                }
                Real share = 0;
                RecordProxy rp{a, q.slot_events + i, q.slot_stops + i};
                WalkerImpl<RecordProxy> w{v, rp};
                w.r = r;
                if (row && m.draws && !p.mixed && p.shared < v.cfg.depth) {
                    if (int reason = w.record(p, d, share)) {
                        w.r.reason = reason;
                        r = w.r;
                        continue;
                    }
                }
                if (!(share > 0) && (!m.draws || (!a.lines && row))) {
                    w.r.absorbed = w.r.absorbed + (p.w - sum);
                    r = w.r;
                    q.children[i] = 0;
                    continue;
                }
                r = w.r;
                q.in.put(k, p);
                q.dep_state[i] = {sum, share, static_cast<unsigned char>(row ? 1 : 0)};
                q.push(DepositDraw, i);
            }
        }

        // Stage 2: fast_deposit_draw (runs only on events with share > 0 or child rays, sorted by cell+piece).
        template <bool sorted_in, bool direct_rows, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_deposit_draw(View v, Queue q) {
            const int n = q.counts[DepositDraw];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = sorted_in ? q.sorted2[j] : q.item(DepositDraw, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                Packet p = q.in.get(k);
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                const Vec3 d = kept_gpu::local(c, p.d);
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                auto& a = q.answers[i];
                const auto st = q.dep_state[i];
                Colour sum = st.sum, carried{}, taken{};
                const Real share = st.share;
                const bool row = st.row != 0;
                if constexpr (direct_rows) {
                    if (share > 0) {
                        int body = 0;
                        for (int t = 0; t < a.items; ++t)
                            body += (a.calls[t] != int(AnswerItem::ADD) && v.cfg.flight && !p.turned) ? 2 : 1;
                        const int need = r.count + 2 * body;
                        const int new_base = atomicAdd(&q.totals->rows, need);
                        if (new_base + need > q.row_limit) {
                            r.reason = Space;
                            continue;
                        }
                        const Entry* old_src = q.rows + r.first;
                        Entry* dst = q.rows + new_base;
                        for (int t = 0; t < r.count; ++t) dst[t] = old_src[t];
                        r.first = new_base;
                    }
                    DrawProxy dp{a, *reinterpret_cast<Packet (*)[kMaxStack]>(q.slot_stacks + size_t(i) * kMaxStack),
                                 {}, q.rows + r.first};
                    WalkerImpl<DrawProxy> w{v, dp};
                    w.r = r;
                    if (share > 0) {
                        int out = w.r.count;
                        Entry* dst = q.rows + w.r.first;
                        for (int t = 0; t < a.items; ++t) {
                            const int g = m.base + a.index[t];
                            const Colour cw = share * Colour{a.x[t], a.y[t], a.z[t]};
                            if (a.calls[t] == int(AnswerItem::ADD)) {
                                dst[out++] = {unsigned(g) | (unsigned(Row) << 30), -cw};
                                taken = taken + cw;
                            } else {
                                dst[out++] = {unsigned(g) | (unsigned(Incident) << 30), -cw};
                                if (v.cfg.flight && !p.turned)
                                    dst[out++] = {unsigned(g) | (unsigned(Straight) << 30), -cw};
                            }
                        }
                        w.r.count = out;
                        sum = sum - taken;
                    }
                    if (int reason = w.children(p, d, key, false, row, carried, share, taken, sum, Real(1))) {
                        w.r.reason = reason;
                        r = w.r;
                        continue;
                    }
                    w.r.absorbed = w.r.absorbed + (p.w - sum - carried);
                    r = w.r;
                    q.children[i] = w.top;
                } else {
                    auto& s = q.scratch[i];
                    s.a = a;
                    WalkerImpl<Scratch> w{v, s};
                    w.r = r;
                    if (share > 0) {
                        for (int t = 0; t < a.items; ++t) {
                            const int g = m.base + a.index[t];
                            const Colour cw = share * Colour{a.x[t], a.y[t], a.z[t]};
                            if (a.calls[t] == int(AnswerItem::ADD)) {
                                if (!w.add(Row, g, -cw)) {
                                    w.r.reason = Space;
                                    break;
                                }
                                taken = taken + cw;
                            } else {
                                if (!w.add(Incident, g, -cw) ||
                                    (v.cfg.flight && !p.turned && !w.add(Straight, g, -cw))) {
                                    w.r.reason = Space;
                                    break;
                                }
                            }
                        }
                        if (w.r.reason) {
                            r = w.r;
                            continue;
                        }
                        sum = sum - taken;
                    }
                    if (int reason = w.children(p, d, key, false, row, carried, share, taken, sum, Real(1))) {
                        w.r.reason = reason;
                        r = w.r;
                        continue;
                    }
                    w.r.absorbed = w.r.absorbed + (p.w - sum - carried);
                    r = w.r;
                    q.children[i] = w.top;
                }
            }
        }

        template <bool crossing, bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_prepare(View v, Queue q) {
            constexpr Kind kind = crossing ? ChannelStep : Direct;
            const int n = q.counts[kind];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = (crossing && sorted_in) ? q.sorted2[j] : q.item(kind, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                Packet p = q.in.get(k);
                CrossProxy cp{q.cross_rows + size_t(i) * kCrossLimit};
                WalkerImpl<CrossProxy> w{v, cp};
                if constexpr (crossing) {
                    int reason = w.cross(p, q.in.expected[k]);
                    r = w.r;
                    if (reason) {
                        r.reason = reason;
                        continue;
                    }
                }
                if (p.cell < 0 || !(peak(p.w) > 0)) continue;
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
                if (q.cache.size && v.shares) {
                    atomicAdd(&q.totals->queries, 1);
                    if (q.cache.lookup(p, q.answers[i])) {
                        atomicAdd(&q.totals->hits, 1);
                        q.push(q.answers[i].kind == int(Answer::Kind::EVENT) ? Deposit : PassRay, i);
                        continue;
                    }
                }
                bool glass = m.glass.ior > 0;
                atomicAdd(q.hist + Queue::surface_bin(p.cell, p.leave, glass), 1);
                q.push(glass ? Glass : Surface, i);
            }
        }

        __global__ void fast_prefixes2(Queue q) {
            using Scan = cub::BlockScan<int, kBins>;
            __shared__ typename Scan::TempStorage temp;
            int i = blockIdx.x * kBins + threadIdx.x;
            int off, tot;
            Scan(temp).ExclusiveSum(q.hist[i], off, tot);
            q.hist[i] = off;
        }

        __global__ void fast_regroup(Queue q) {
            bool glass = blockIdx.y != 0;
            Kind kind = glass ? Glass : Surface;
            int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= q.counts[kind]) return;
            int i = q.item(kind, j), k = q.offset + i;
            int bin = Queue::surface_bin(q.in.cell[k], (q.in.flags[k] & 1) != 0, glass);
            q.sorted[int(glass) * q.slots + atomicAdd(q.hist + bin, 1)] = i;
        }

        __global__ void fast_answer_glass(View v, Queue q) {
            const int n = q.counts[Glass];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                int i = q.sorted[q.slots + j];
                Packet p = q.in.get(q.offset + i);
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                auto& a = q.answers[i];
                auto base = m.answer;
                base.formula = false;
                a.query(base, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), key);
                const bool dep = !a.status && a.kind == int(Answer::Kind::EVENT);
                if (dep) atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
                q.push(dep ? Deposit : PassRay, i);
            }
        }

        __global__ void fast_intersect_ordinary(View v, Queue q) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= q.counts[Surface]) return;
            const int i = q.sorted[j];
            const Packet p = q.in.get(q.offset + i);
            const auto& m = v.cells[p.cell];
            if (m.mask.factor > 0) {
                q.answers[i].piece = 0;
                q.push(ShadeMask, i);
                return;
            }
            const auto& c = v.geo.cells[p.cell];
            auto& a = q.answers[i];
            a.query<true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), 0);
            const bool sh = !a.status && a.kind == int(Answer::Kind::EVENT);
            if (sh) atomicAdd(q.hist_shade + sort_bin<SortShade>(v, q, i), 1);
            q.push(sh ? Shade : PassRay, i);
        }

        // Ultra-lean uniform-patch shading kernel: zero answer_law, zero rough_prepare,
        // zero split_law (~32-48 regs, >= 67% occupancy, 32/32 active lanes!).
        __global__ void __launch_bounds__(256, 4)
        wf2_shade_uniform(View v, Queue q) {
            const int n = q.counts[ShadeUniform];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(ShadeUniform, j);
                const int k = q.offset + i;
                const Packet p = q.in.get(k);
                const auto& m = v.cells[p.cell];
                const auto& av = m.answer;
                const auto& c = v.geo.cells[p.cell];
                auto& a = q.answers[i];
                const auto& pc = av.pieces[a.piece];
                const Vec3 d = kept_gpu::local(c, p.d);
                const bool back = a.side < 0;
                const int side = back ? -1 : 1;
                const Vec3 side_m = back ? (-1.0f * pc.frame.m) : pc.frame.m;
                answer_kernel::pack_surface(pc, a.piece, back, a.point, d, false, a.distance, a.word);
                const auto& patch = av.patches[q.hit_patch[i]];
                const Colour rho = answer_kernel::surface_colour(av, a.piece, a.point);
                const Colour carried = p.w;
                a.narrow = 0;
                a.lattice = 0;
                a.status = 0;
                a.kind = static_cast<std::uint8_t>(Answer::Kind::EVENT);
                a.handle = pc.lines;
                a.lines = 0;
                a.normal = side_m;
                a.side = side;
                a.items = 2;
                a.calls[0] = static_cast<std::uint8_t>(AnswerItem::ADD);
                a.sets[0] = 2;  // PRIVATE
                a.group[0] = 0;
                a.index[0] = patch.leaving_first;
                a.x[0] = rho.x * carried.x;
                a.y[0] = rho.y * carried.y;
                a.z[0] = rho.z * carried.z;
                a.calls[1] = static_cast<std::uint8_t>(AnswerItem::INCIDENT);
                a.sets[1] = 2;  // PRIVATE
                a.group[1] = 0;
                a.index[1] = patch.leaving_first;
                a.x[1] = carried.x;
                a.y[1] = carried.y;
                a.z[1] = carried.z;
                atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
                q.push(Deposit, i);
            }
        }

        // Per-class sorted shading kernel for non-uniform material classes (Lambert, Mirror, Rough, Other).
        template <Kind K, bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        wf2_shade_class(View v, Queue q) {
            const int n = q.counts[K];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = sorted_in ? q.sorted2[j] : q.item(K, j);
                const Packet p = q.in.get(q.offset + i);
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                auto& a = q.answers[i];
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                a.query<false, true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), key,
                                     answer_detail::Mask{});
                const bool dep = !a.status && a.kind == int(Answer::Kind::EVENT);
                if (dep) atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
                q.push(dep ? Deposit : PassRay, i);
            }
        }

        // Material-agnostic answer-kind classification for half-warp shading (BOLT_KEPT_WF_HW_SHADE=1):
        // Dispatches purely on field-table patch kind (Uniform vs Law vs Fallback), never on material name.
        __global__ void __launch_bounds__(256, 4)
        hw_classify_answer(View v, Queue q) {
            const int n = q.counts[Shade];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(Shade, j);
                const int k = q.offset + i;
                const Packet p = q.in.get(k);
                const auto& av = v.cells[p.cell].answer;
                const auto& a = q.answers[i];
                const auto& pc = av.pieces[a.piece];
                int patch_idx = -1;
                Kind dst = ShadeOther;
                if (av.formula && !(pc.flags & AnswerTables::HOST_MEETING)) {
                    const Vec3 d = kept_gpu::local(v.geo.cells[p.cell], p.d);
                    int entry_piece = -1;
                    if (pc.face >= 0) {
                        bool leaves = false;
                        const int e = answer_kernel::locate(
                            av, pc.face, answer_kernel::face_coords(av.faces[pc.face], a.point), d, &leaves);
                        entry_piece = e < 0 ? -1 : (leaves ? av.out_ref_piece[e] : av.in_ref_piece[e]);
                    }
                    const int side = a.side < 0 ? -1 : 1;
                    patch_idx = answer_kernel::find_patch(av, a.piece, side, a.point, entry_piece);
                    if (patch_idx >= 0) {
                        const auto& patch = av.patches[patch_idx];
                        if (patch.uniform && !patch.box)
                            dst = ShadeUniform;
                        else if (!patch.uniform && !patch.box && av.laws.numbers)
                            dst = ShadeLawLambert;  // generic non-uniform Law queue (all materials!)
                    }
                }
                q.hit_patch[i] = patch_idx;
                q.push(dst, i);
            }
        }

        // 16-lane half-warp-per-event generic Law shading (eliminates Draw d[16] = 448 B of regs
        // and computes event/rough/budget/lobe setup ONCE in lane16==0 via shared memory broadcast!).
        template <bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(256, MinBlocks)
        hw_shade_law(View v, Queue q) {
            __shared__ kept_shade_hw::HalfWarpShared hw_sh[16];
            const int n = q.counts[ShadeLawLambert];
            const int half_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
            const int stride = (gridDim.x * blockDim.x) >> 4;
            const int lane16 = threadIdx.x & 15;
            const int hw_local = threadIdx.x >> 4;
            const unsigned mask16 = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
            for (int j = half_id; j < n; j += stride) {
                const int i = sorted_in ? q.sorted2[j] : q.item(ShadeLawLambert, j);
                const int k = q.offset + i;
                const Packet p = q.in.get(k);
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                auto& a = q.answers[i];
                const Vec3 local_d = kept_gpu::local(c, p.d);
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                const bool ok = kept_shade_hw::shade_law_halfwarp(m.answer, p, local_d, key, q.hit_patch[i], a,
                                                                  hw_sh[hw_local], mask16, lane16);
                if (lane16 == 0) {
                    if (ok) atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
                    q.push(ok ? Deposit : ShadeOther, i);
                }
            }
        }

        // Unmasked ordinary shading: compile-time empty Mask{} lets NVCC dead-code-eliminate
        // mask_query (mask.cuh), slashing register count from 209 without spilling.
        template <bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_shade_unmasked(View v, Queue q) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= q.counts[Shade]) return;
            const int i = sorted_in ? q.sorted2[j] : q.item(Shade, j);
            const Packet p = q.in.get(q.offset + i);
            const auto& m = v.cells[p.cell];
            const auto& c = v.geo.cells[p.cell];
            auto& a = q.answers[i];
            const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
            a.query<false, true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), key,
                                 answer_detail::Mask{});
            const bool dep = !a.status && a.kind == int(Answer::Kind::EVENT);
            if (dep) atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
            q.push(dep ? Deposit : PassRay, i);
        }

        __global__ void __launch_bounds__(kThreads, 4)
        fast_shade_masked(View v, Queue q) {
            const int n = q.counts[ShadeMask];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = q.item(ShadeMask, j);
                const Packet p = q.in.get(q.offset + i);
                const auto& m = v.cells[p.cell];
                const auto& c = v.geo.cells[p.cell];
                auto& a = q.answers[i];
                const auto key = mix64(p.key ^ 0x51ed2701f3a5c2b7ULL ^ mix64(std::uint64_t(p.cell) + 1));
                a.query<false, true>(m.answer, p, kept_gpu::local(c, p.d), kept_gpu::local(c, p.point - c.origin), key,
                                     m.mask);
                const bool dep = !a.status && a.kind == int(Answer::Kind::EVENT);
                if (dep) atomicAdd(q.hist_dep + sort_bin<SortDeposit>(v, q, i), 1);
                q.push(dep ? Deposit : PassRay, i);
            }
        }

        // Direct-to-q.rows fast_pairs: writes crossing + receiver rows directly into shared q.rows,
        // eliminating the 205 MB s.rows -> q.rows copy in fast_emit.
        __global__ void fast_pairs_direct(View v, Queue q) {
            constexpr unsigned full = 0xffffffffu;
            constexpr int warps = kThreads / 32;
            __shared__ uint4 segment[warps][64];
            int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
            int event = blockIdx.x * warps + warp;
            if (event >= q.counts[Deposit]) return;
            int i = q.item(Deposit, event), k = q.offset + i;
            auto& a = q.answers[i];
            const Entry* cross_src = q.cross_rows + size_t(i) * kCrossLimit;
            auto& r = q.nodes[q.base + k].r;
            int cross_cnt = r.count;
            int base = v.cells[q.in.cell[k]].base;
            bool flight = v.cfg.flight && !(q.in.flags[k] & 2);
            // Count exact entries needed for initial deposit (share > 0 events reallocate on demand in deposit_draw,
            // saving 3x q.rows memory on final pass!).
            int body = 0;
            for (int first = 0; first < a.items; first += 32) {
                int j = first + lane;
                bool active = j < a.items;
                bool row = active && a.calls[j] == int(AnswerItem::ADD);
                unsigned extra = __ballot_sync(full, active && !row && flight);
                body += min(32, int(a.items) - first) + __popc(extra);
            }
            const int reserve = cross_cnt + body;
            int dst_base = -1;
            if (!lane) dst_base = atomicAdd(&q.totals->rows, reserve);
            dst_base = __shfl_sync(full, dst_base, 0);
            if (dst_base + reserve > q.row_limit) {
                if (!lane) r.reason = Space;
                return;
            }
            if (lane < cross_cnt) q.rows[dst_base + lane] = cross_src[lane];
            int out = cross_cnt;
            for (int first = 0; first < a.items; first += 32) {
                int j = first + lane;
                bool active = j < a.items;
                bool row = active && a.calls[j] == int(AnswerItem::ADD);
                int key = active ? base + a.index[j] : 0;
                bool bad = active && (a.group[j] || a.sets[j] != int(SetKind::PRIVATE) || base < 0);
                unsigned extra = __ballot_sync(full, active && !row && flight);
                int size = min(32, int(a.items) - first) + __popc(extra);
                bool unsupported = __any_sync(full, bad);
                if (unsupported || __any_sync(full, unsigned(key) >= 1u << 30)) {
                    if (!lane) r.reason = unsupported ? Unsupported : Space;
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
                    q.rows[dst_base + out + p] = {value.x,
                                                  {__uint_as_float(value.y), __uint_as_float(value.z), __uint_as_float(value.w)}};
                }
                __syncwarp();
                out += size;
            }
            if (!lane) {
                r.first = dst_base;
                r.count = out;
                q.direct_written[i] = 1;
            }
        }

        __global__ void fast_pairs(View v, Queue q) {
            constexpr unsigned full = 0xffffffffu;
            constexpr int warps = kThreads / 32;
            __shared__ uint4 segment[warps][64];
            int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
            int event = blockIdx.x * warps + warp;
            if (event >= q.counts[Deposit]) return;
            int i = q.item(Deposit, event), k = q.offset + i;
            auto& s = q.scratch[i];
            auto& a = q.answers[i];
            auto& r = q.nodes[q.base + k].r;
            int out = r.count;
            if (lane < out) s.rows[lane] = q.cross_rows[size_t(i) * kCrossLimit + lane];
            __syncwarp();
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
                    if (!lane) r.reason = unsupported ? Unsupported : Space;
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
            if (!lane) r.count = out;
        }

        template <Kind kind, bool Extended, bool flat, bool sorted_in, int MinBlocks>
        __global__ void __launch_bounds__(kThreads, MinBlocks)
        fast_finish(View v, Queue q) {
            const int n = q.counts[kind];
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
                const int i = (kind == Deposit && sorted_in) ? q.sorted2[j] : q.item(kind, j);
                const int k = q.offset + i;
                auto& r = q.nodes[q.base + k].r;
                if constexpr (kind == PassRay && !Extended) {
                    PassProxy pp{q.answers[i], q.cross_rows + size_t(i) * kCrossLimit,
                                 *reinterpret_cast<Packet (*)[kMaxStack]>(q.slot_stacks + size_t(i) * kMaxStack), {},
                                 q.slot_events + i, q.slot_stops + i};
                    WalkerImpl<PassProxy> w{v, pp};
                    w.r = r;
                    w.r.reason = w.trace<false, true, true, false>(q.in.get(k), false);
                    r = w.r;
                    if (!r.reason) q.children[i] = w.top;
                } else {
                    auto& s = q.scratch[i];
                    s.a = q.answers[i];
                    if (kind == PassRay || !flat)
                        for (int t = 0; t < r.count && t < kCrossLimit; ++t)
                            s.rows[t] = q.cross_rows[size_t(i) * kCrossLimit + t];
                    WalkerImpl<Scratch> w{v, s};
                    w.r = r;
                    if constexpr (flat)
                        if (r.reason) continue;
                    w.r.reason = w.trace<Extended, true, kind == PassRay, flat>(q.in.get(k), false);
                    r = w.r;
                    if (!r.reason) q.children[i] = w.top;
                }
            }
        }

        template <bool split_soa>
        __global__ void fast_emit(Queue q, int n) {
            using Scan = cub::BlockScan<unsigned long long, kThreads>;
            __shared__ typename Scan::TempStorage temp;
            __shared__ int begin, row_base;
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            int count = i < n ? q.children[i] : 0;
            int writes = 0;
            if (i < n) {
                const auto& r = q.nodes[q.base + q.offset + i].r;
                if (!r.reason && !q.direct_written[i]) writes = r.count;
            }
            unsigned long long prefix, total;
            Scan(temp).ExclusiveSum((static_cast<unsigned long long>(writes) << 32) | count, prefix, total);
            if (!threadIdx.x) {
                begin = atomicAdd(&q.totals->next, int(unsigned(total)));
                row_base = atomicAdd(&q.totals->rows, int(total >> 32));
            }
            __syncthreads();
            int first_row = row_base + int(prefix >> 32);
            if (writes) q.nodes[q.base + q.offset + i].r.first = first_row;
            if constexpr (!split_soa) {
                unsigned mask = __ballot_sync(0xffffffffu, writes >= warpSize / 2 && first_row + writes <= q.row_limit);
                while (mask) {
                    int leader = __ffs(mask) - 1;
                    int source = __shfl_sync(0xffffffffu, i, leader);
                    int dest = __shfl_sync(0xffffffffu, first_row, leader);
                    int length = __shfl_sync(0xffffffffu, writes, leader);
                    for (int j = threadIdx.x % warpSize; j < length; j += warpSize)
                        q.rows[dest + j] = q.scratch[source].rows[j];
                    mask &= mask - 1;
                }
            }
            if (i >= n) return;
            auto& node = q.nodes[q.base + q.offset + i];
            auto& r = node.r;
            node.child = -1;
            if (r.reason) return;
            if (count) {
                const int first = begin + int(unsigned(prefix));
                if (first + count > q.capacity || q.target + first + count > q.node_limit) {
                    r.reason = Space;
                    return;
                }
                node.child = q.target + first;
                const Packet* stk = split_soa ? (q.slot_stacks + size_t(i) * kMaxStack) : q.scratch[i].stack;
                for (int j = 0; j < count; ++j) {
                    q.out.put(first + j, stk[count - 1 - j]);
                    q.nodes[node.child + j].escape = j + 1 < count ? node.child + j + 1 : node.escape;
                }
            }
            if (writes) {
                if (first_row + writes > q.row_limit) {
                    r.reason = Space;
                    return;
                }
                if constexpr (split_soa) {
                    const Entry* src = q.cross_rows + size_t(i) * kCrossLimit;
                    for (int j = 0; j < writes; ++j) q.rows[first_row + j] = src[j];
                } else if (writes < warpSize / 2) {
                    for (int j = 0; j < writes; ++j) q.rows[first_row + j] = q.scratch[i].rows[j];
                }
            }
            if (r.events) {
                r.start = atomicAdd(&q.totals->events, 1);
                if (r.start >= q.event_limit) {
                    r.reason = Space;
                    return;
                }
                q.events[r.start] = split_soa ? q.slot_events[i] : q.scratch[i].events[0];
            }
            if (r.stopped) {
                r.stop = atomicAdd(&q.totals->stops, 1);
                if (r.stop >= q.stop_limit) {
                    r.reason = Space;
                    return;
                }
                q.stops[r.stop] = split_soa ? q.slot_stops[i] : q.scratch[i].stops[0];
            }
        }

        template <bool Extended, bool sorted_in>
        __global__ void fast_tail(View v, Queue q, int n) {
            int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= n) return;
            int i = sorted_in ? q.sorted2[j] : j;
            auto& s = q.scratch[i];
            int node = q.base + i;
            const int end = q.nodes[node].escape;
            Packet p = q.in.get(i);
            int expected = q.in.expected[i];
            while (node != end) {
                auto& a = q.nodes[node];
                a.child = -1;
                WalkerImpl<Scratch> w{v, s};
                if (!p.leave) w.r.reason = w.cross(p, expected);
                if (!w.r.reason) w.r.reason = w.trace<Extended, false, false, false, true>(p, false);
                auto& r = w.r;
                if (!r.reason && r.count) {
                    r.first = atomicAdd(&q.totals->rows, r.count);
                    if (r.first + r.count > q.row_limit)
                        r.reason = Space;
                    else
                        for (int j = 0; j < r.count; ++j) q.rows[r.first + j] = s.rows[j];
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
                if (r.reason) return;
                node = a.child >= 0 ? a.child : a.escape;
                if (node != end) {
                    p = q.out.get(node - q.target);
                    expected = -1;
                }
            }
        }

        __global__ void tail_bin_hist(Queue q, int n) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                const int b = (q.in.cell[i] * 7 + q.in.face[i]) & (kBins - 1);
                atomicAdd(q.hist2 + b, 1);
            }
        }
        __global__ void tail_bin_scatter(Queue q, int n) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
                const int b = (q.in.cell[i] * 7 + q.in.face[i]) & (kBins - 1);
                q.sorted2[atomicAdd(q.hist2 + b, 1)] = i;
            }
        }

        // Warp-per-origin fold (exact match to wave::fold_segments).
        __device__ inline unsigned peers_for(unsigned tag) {
#if __CUDA_ARCH__ >= 700
            return __match_any_sync(~0u, tag);
#else
            unsigned left = ~0u, peers = 0;
            while (left) {
                unsigned key = __shfl_sync(~0u, tag, __ffs(left) - 1);
                unsigned group = __ballot_sync(~0u, key == tag);
                if (tag == key) peers = group;
                left &= ~group;
            }
            return peers;
#endif
        }

        template <class FScratch>
        __device__ inline bool fold_seg(FScratch& scratch, int* head, int& count, const Entry* src, int length, int lane) {
            const unsigned bit = 1u << lane;
            Entry e = lane < length ? src[lane] : Entry{};
            const bool merge = lane < length && e.group() != Straight;
            const unsigned valid = __ballot_sync(~0u, merge);
            const unsigned peers = peers_for(e.tag) & valid;
            const bool owner = lane < length && (!merge || lane == __ffs(peers) - 1);
            const unsigned bin = (e.tag * 0x9e3779b9u) >> 23;
            int pos = -1;
            if (owner && merge)
                for (pos = head[bin]; pos >= 0 && scratch.rows[pos].tag != e.tag; pos = scratch.link[pos]) {}
            const bool fresh = owner && pos < 0;
            const unsigned added = __ballot_sync(~0u, fresh);
            if (count + __popc(added) > max_rows) return false;
            if (fresh) {
                pos = count + __popc(added & (bit - 1));
                if (merge) scratch.link[pos] = atomicExch(head + bin, pos);
            }
            count += __popc(added);
            Colour sum = e.weight;
            if (owner && !fresh) sum = scratch.rows[pos].weight + e.weight;
            if (merge && (peers & (peers - 1))) {
                for (unsigned rest = peers & (peers - 1); rest; rest &= rest - 1) {
                    const int i = __ffs(rest) - 1;
                    Colour w{__shfl_sync(peers, e.weight.x, i), __shfl_sync(peers, e.weight.y, i),
                             __shfl_sync(peers, e.weight.z, i)};
                    if (owner) sum = sum + w;
                }
            }
            if (owner) scratch.rows[pos] = {e.tag, sum};
            __syncwarp();
            return true;
        }

        __global__ void fast_fold_segments(FoldScratch* lanes, int n, Queue q, Counters* counts, Result* results, Entry* rows,
                                           int nr, Event* events, int ne, Stop* stops, int cap) {
            constexpr int warps = 4;
            __shared__ int heads[warps][512];
            const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
            int* head = heads[warp];
            FoldScratch& scratch = lanes[blockIdx.x * warps + warp];
            for (;;) {
                int index = lane ? 0 : atomicAdd(&counts->next, 1);
                index = __shfl_sync(~0u, index, 0);
                if (index >= n) return;
                Result r = results[index];
                for (int i = lane; i < 512; i += 32) head[i] = -1;
                __syncwarp();
                for (int node = q.roots[index]; node >= 0 && !r.reason;) {
                    const auto& a = q.nodes[node];
                    const auto& x = a.r;
                    if (x.reason) {
                        r.reason = x.reason;
                        r.first = x.first;
                        break;
                    }
                    if (!lane) {
                        r.dispatched += x.dispatched;
                        r.steps += x.steps;
                        r.cut = r.cut + x.cut;
                        r.absorbed = r.absorbed + x.absorbed;
                        r.sink = r.sink + x.sink;
                        r.unresolved = r.unresolved + x.unresolved;
                    }
                    if (x.events) {
                        if (r.events == max_events) {
                            r.reason = EventLimit;
                            break;
                        }
                        if (!lane) scratch.events[r.events] = q.events[x.start];
                        ++r.events;
                    }
                    if (x.stopped) {
                        if (r.stopped == 16) {
                            r.reason = Space;
                            break;
                        }
                        if (!lane) scratch.stops[r.stopped] = q.stops[x.stop];
                        ++r.stopped;
                    }
                    for (int j = 0; j < x.count; j += 32)
                        if (!fold_seg(scratch, head, r.count, q.rows + x.first + j, min(32, x.count - j), lane)) {
                            r.reason = Space;
                            break;
                        }
                    node = a.child >= 0 ? a.child : a.escape;
                }
                if (!r.reason) {
                    if (!lane) {
                        r.first = atomicAdd(&counts->rows, r.count);
                        r.start = atomicAdd(&counts->events, r.events);
                        r.stop = atomicAdd(&counts->stops, r.stopped);
                    }
                    r.first = __shfl_sync(~0u, r.first, 0);
                    r.start = __shfl_sync(~0u, r.start, 0);
                    r.stop = __shfl_sync(~0u, r.stop, 0);
                    __syncwarp();
                    if (r.first + r.count > nr || r.start + r.events > ne || r.stop + r.stopped > cap)
                        r.reason = Space;
                    else {
                        for (int j = lane; j < r.count; j += 32) rows[r.first + j] = scratch.rows[j];
                        for (int j = lane; j < r.events; j += 32) events[r.start + j] = scratch.events[j];
                        if (lane < r.stopped) stops[r.stop + lane] = scratch.stops[lane];
                    }
                }
                if (!lane) results[index] = r;
                __syncwarp();
            }
        }

        // Device-segment compaction matching resident::host_slices (publish.cuh:14-47).
        __device__ int wf_group_end(const Entry* rows, int first, int end, unsigned bound) {
            while (first < end) {
                const int m = first + (end - first) / 2;
                if (rows[m].tag < bound) first = m + 1;
                else end = m;
            }
            return first;
        }
        __global__ void fast_host_slices(const Result* results, int n, const Origin* origins, const int* active,
                                         const Entry* rows, Entry* host, HostSlice* slices, int* count, int entries) {
            const int i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
            if (i >= n) return;
            const auto& r = results[i];
            if (r.reason != Done) return;
            const int lane = threadIdx.x % warpSize;
            int first = 0, base = 0;
            if (!lane) {
                const auto& o = origins[active[i]];
                const bool no_missing = (o.face == -2) ||
                                        ((!(o.mass.x > 0) || r.sample.x > 0) &&
                                         (!(o.mass.y > 0) || r.sample.y > 0) &&
                                         (!(o.mass.z > 0) || r.sample.z > 0));
                if (!r.stopped && no_missing) {
                    const auto* src = rows + r.first;
                    const int nr = wf_group_end(src, 0, r.count, unsigned(Crossing) << 30);
                    first = nr;
                    int nc = 0, ni = 0;
                    if (entries >= 0) {
                        const int cross = wf_group_end(src, nr, r.count, unsigned(Incident) << 30);
                        const int private_begin =
                            wf_group_end(src, cross, r.count, (unsigned(Incident) << 30) + unsigned(entries));
                        first = wf_group_end(src, private_begin, r.count, unsigned(Straight) << 30);
                        nc = cross - nr;
                        ni = first - private_begin;
                    }
                    if (r.count > first) base = atomicAdd(count, r.count - first);
                    slices[i] = {base, first, nr, nc, ni};
                } else {
                    if (r.count) base = atomicAdd(count, r.count);
                    slices[i] = {base, 0};
                }
            }
            first = __shfl_sync(0xffffffffu, first, 0);
            base = __shfl_sync(0xffffffffu, base, 0);
            for (int j = lane; j < r.count - first; j += warpSize)
                host[base + j] = rows[r.first + first + j];
        }

        // Single-allocation 256-byte-aligned device arena: 1 cudaMalloc + 1 cudaFree for the entire wave pool.
        struct Arena {
            unsigned char* base = nullptr;
            size_t cap = 0;
            size_t off = 0;
            static constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }
            template <class T> void reserve(size_t n) {
                if (n) cap = align256(cap) + align256(n * sizeof(T));
            }
            void commit() {
                if (cap) check(cudaMalloc(&base, cap));
                off = 0;
            }
            template <class T> T* take(size_t n) {
                if (!n) return nullptr;
                off = align256(off);
                T* p = reinterpret_cast<T*>(base + off);
                off += align256(n * sizeof(T));
                return p;
            }
            ~Arena() {
                if (base) cudaFree(base);
            }
        };

        void reserve_packets(Arena& a, int n) {
            a.reserve<Vec3>(n); a.reserve<Vec3>(n); a.reserve<Vec3>(n); a.reserve<Vec2>(n);
            a.reserve<std::uint64_t>(n); a.reserve<std::uint64_t>(n); a.reserve<Real>(n);
            a.reserve<int>(n); a.reserve<int>(n); a.reserve<int>(n); a.reserve<int>(n);
            a.reserve<int>(n); a.reserve<int>(n); a.reserve<int>(n); a.reserve<unsigned char>(n);
        }

        Packets take_packets(Arena& a, int n) {
            return {a.take<Vec3>(n), a.take<Vec3>(n), a.take<Vec3>(n), a.take<Vec2>(n),
                    a.take<std::uint64_t>(n), a.take<std::uint64_t>(n), a.take<Real>(n),
                    a.take<int>(n), a.take<int>(n), a.take<int>(n), a.take<int>(n),
                    a.take<int>(n), a.take<int>(n), a.take<int>(n), a.take<unsigned char>(n)};
        }

        struct Alloc {
            std::vector<void*> bufs;
            template <class T> T* alloc(size_t n) {
                if (!n) return nullptr;
                bufs.push_back(nullptr);
                check(cudaMalloc(&bufs.back(), n * sizeof(T)));
                return static_cast<T*>(bufs.back());
            }
            template <class T> T* copy(const std::vector<T>& v) {
                T* p = alloc<T>(v.size());
                if (p) check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
                return p;
            }
            ~Alloc() {
                for (void* p : bufs) cudaFree(p);
            }
        };

        template <class T> void receive(std::vector<T>& out, const T* src, int n) {
            out.resize(n);
            if (n) check(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
        }

        bool env_on(const char* name, bool def) {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            return v[0] != '0';
        }
        int env_int(const char* name, int def) {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            return std::atoi(v);
        }
    }  // namespace

    struct State {
        Alloc mem;
        int device = 0;
        int entry_count = 0;
        View v{};
        Lane* lanes = nullptr;
        int lane_count = 0;
        FoldScratch* fold_lanes = nullptr;
        int fold_warps = 0;
        std::unique_ptr<Arena> wave_mem;
        Totals* h_totals = nullptr;
        int* h_host_count = nullptr;
        bolt::resident::wave::AnswerCache cache;
        Queue saved_q{};
        int saved_n = 0;
        int saved_nr = 0;
        int saved_ne = 0;
        int saved_cap = 0;
        Result* saved_result = nullptr;
        Entry* saved_rows = nullptr;
        Event* saved_events = nullptr;
        Stop* saved_stops = nullptr;
        Counters* saved_counts = nullptr;
        int* saved_indices = nullptr;
        HostSlice* saved_slices = nullptr;
        int* saved_host_count = nullptr;
        bool saved_cub = false;
        ~State() {
            if (h_totals) cudaFreeHost(h_totals);
            if (h_host_count) cudaFreeHost(h_host_count);
        }
    };

    void preload() {
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, fast_roots<false, 4>));
        check(cudaFuncGetAttributes(&attr, fast_classify));
        check(cudaFuncGetAttributes(&attr, fast_cross_only<true, 6>));
        check(cudaFuncGetAttributes(&attr, fast_locate_route<true>));
        check(cudaFuncGetAttributes(&attr, fast_prepare<false, false, 4>));
        check(cudaFuncGetAttributes(&attr, fast_intersect_ordinary));
        check(cudaFuncGetAttributes(&attr, fast_shade_unmasked<true, 4>));
        check(cudaFuncGetAttributes(&attr, fast_pairs_direct));
        check(cudaFuncGetAttributes(&attr, fast_deposit_record<true, true>));
        check(cudaFuncGetAttributes(&attr, fast_deposit_draw<false, true, 4>));
        check(cudaFuncGetAttributes(&attr, fast_emit<true>));
        check(cudaFuncGetAttributes(&attr, fast_tail<false, true>));
        check(cudaFuncGetAttributes(&attr, fast_fold_segments));
    }

    std::shared_ptr<State> upload(const Input& in) {
        auto s = std::make_shared<State>();
        check(cudaGetDevice(&s->device));
        s->entry_count = in.entry_count;
        s->v = {in.cfg, in.geometry, s->mem.copy(in.cells), s->mem.copy(in.map), s->mem.copy(in.seeds),
                s->mem.copy(in.origins), s->mem.copy(in.fan), s->mem.copy(in.departures)};
        s->v.fogs = s->mem.copy(in.fogs);
        s->v.boxes = s->mem.copy(in.boxes);
        return s;
    }

    Output run(State& s, const std::vector<int>& active, const std::vector<Real>& shares, const Ready& notify) {
        const int n = int(active.size());
        Output out;
        if (!n) {
            notify(out.results);
            return out;
        }
        check(cudaSetDevice(s.device));
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
        const auto start = Clock::now();

        const bool sort_cross = env_on("BOLT_KEPT_WF_SORT_CROSS", true);
        const bool sort_shade = env_on("BOLT_KEPT_WF_SORT_SHADE", true);
        const bool sort_deposit = env_on("BOLT_KEPT_WF_SORT_DEPOSIT", true);
        const bool sort_draw = env_on("BOLT_KEPT_WF_SORT_DRAW", false);
        const bool split_cross = env_on("BOLT_KEPT_WF_SPLIT_CROSS", true);
        const bool light_deposit = env_on("BOLT_KEPT_WF_LIGHT_DEPOSIT", true);
        const bool direct_rows = env_on("BOLT_KEPT_WF_DIRECT_ROWS", true);
        const bool hw_shade = env_on("BOLT_KEPT_WF_HW_SHADE", false);
        const bool cub_sort = env_on("BOLT_KEPT_WF_CUB_SORT", false);
        const bool ncu_mark = env_on("BOLT_KEPT4_NCU", false);
        const bool wf_reuse = env_on("BOLT_KEPT_WF_REUSE", false);
        const int tail_scale = env_int("BOLT_KEPT_WF_TAIL_SCALE", 16);

        Alloc work;
        View v = s.v;
        v.shares = work.copy(shares);

        int sm = 0, warp = 32;
        check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, s.device));
        check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, s.device));

        const int per_origin = shares.empty() ? 96 : 448;
        const int nr = n * per_origin;
        const int ne = shares.empty() ? n * 24 : 0;
        const int cap = n * 2;

        size_t free_bytes = 0, total_bytes = 0;
        if (!s.lanes) {
            check(cudaMemGetInfo(&free_bytes, &total_bytes));
            free_bytes = std::min(free_bytes, bolt::lane_budget_bytes());
            int want = std::min(sm * 4 * kThreads, std::max(kThreads, ((n + kThreads - 1) / kThreads) * kThreads));
            int max_fit = std::max(kThreads, int(free_bytes / (4 * sizeof(Lane))));
            max_fit = (max_fit / kThreads) * kThreads;
            s.lane_count = std::min(want, std::max(kThreads, max_fit));
            s.lanes = s.mem.alloc<Lane>(s.lane_count);
            // Lean FoldScratch pool (~34 KB smaller than Lane): 4 warps/block * sm * 4 blocks.
            s.fold_warps = std::min(sm * 16, std::max(4, ((n + 3) / 4) * 4));
            s.fold_lanes = s.mem.alloc<FoldScratch>(s.fold_warps);
        }

        // Reuse single-arena wave & output device pool across pilot and final (1 cudaMalloc + 1 cudaFree!).
        if (!s.h_totals) check(cudaHostAlloc(&s.h_totals, sizeof(Totals), cudaHostAllocDefault));
        if (!s.h_host_count) check(cudaHostAlloc(&s.h_host_count, sizeof(int), cudaHostAllocDefault));
        const bool want_split = !v.fogs && light_deposit && direct_rows;
        const int want_tail = tail_scale > 0 ? sm * warp * tail_scale : 0;
        const bool reuse = s.wave_mem && n <= s.saved_n && nr <= s.saved_nr && ne <= s.saved_ne && cap <= s.saved_cap &&
                           (!cub_sort || s.saved_cub) &&
                           (want_split ? s.saved_q.scratch_cap >= want_tail : s.saved_q.scratch_cap >= s.saved_q.slots);
        if (!reuse) {
            s.wave_mem.reset();
            s.wave_mem = std::make_unique<Arena>();
            auto& wm = *s.wave_mem;
            s.saved_n = n;
            s.saved_nr = std::max(nr, n * 448);  // size once so final (448/origin) reuses pilot's pool!
            s.saved_ne = std::max(ne, n * 24);
            s.saved_cap = cap;

            check(cudaMemGetInfo(&free_bytes, &total_bytes));
            free_bytes = std::min(free_bytes, bolt::arena_budget_bytes());
            const size_t out_bytes = size_t(s.saved_nr) * sizeof(Entry) + size_t(s.saved_ne) * sizeof(Event) +
                                     size_t(s.saved_cap) * sizeof(Stop) + size_t(n) * (sizeof(Result) + sizeof(HostSlice) + sizeof(int));
            const size_t avail = free_bytes > out_bytes ? (free_bytes - out_bytes) : (free_bytes / 2);
            Queue q{};
            q.capacity = int(std::min(size_t(n) * 24, avail / (16 * 2 * sizeof(Packet))));
            q.node_limit = int(std::min(size_t(n) * 384, avail / (5 * sizeof(Node))));
            q.row_limit = int(std::min(size_t(n) * 4096, avail / (4 * sizeof(Entry))));
            q.event_limit = s.saved_ne;
            q.stop_limit = s.saved_cap;
            const size_t tail_bytes = want_split ? size_t(want_tail) * sizeof(Scratch) : 0;
            const size_t reserved = 2 * size_t(q.capacity) * sizeof(Packet) + size_t(q.node_limit) * sizeof(Node) +
                                    size_t(q.row_limit) * sizeof(Entry) + size_t(s.saved_ne) * sizeof(Event) +
                                    size_t(s.saved_cap) * sizeof(Stop) + n * sizeof(int) + tail_bytes;
            const size_t stride = sizeof(AnswerSlot) + kCrossLimit * sizeof(Entry) + kMaxStack * sizeof(Packet) +
                                  sizeof(Event) + sizeof(Stop) + sizeof(DepState) + (Kinds + 5) * sizeof(int) +
                                  (want_split ? 0 : sizeof(Scratch));
            q.slots = avail > reserved ? int(std::min(size_t(q.capacity), (avail - reserved) / 3 * 2 / stride))
                                       : int(std::min(size_t(q.capacity), avail / (6 * stride)));
            q.scratch_cap = want_split ? std::min(q.slots, want_tail) : q.slots;

            wm.reserve<int>(n);
            wm.reserve<Result>(n);
            wm.reserve<Entry>(s.saved_nr);
            wm.reserve<Event>(s.saved_ne);
            wm.reserve<Stop>(s.saved_cap);
            wm.reserve<Counters>(1);
            wm.reserve<HostSlice>(n);
            wm.reserve<int>(1);
            reserve_packets(wm, q.capacity);
            reserve_packets(wm, q.capacity);
            wm.reserve<Node>(q.node_limit);
            wm.reserve<int>(n);
            wm.reserve<int>(size_t(Kinds) * q.slots);
            wm.reserve<int>(kTileZeroInts);
            wm.reserve<int>(q.slots);
            wm.reserve<Totals>(1);
            wm.reserve<AnswerSlot>(q.slots);
            wm.reserve<Entry>(size_t(q.slots) * kCrossLimit);
            wm.reserve<Packet>(size_t(q.slots) * kMaxStack);
            wm.reserve<Event>(q.slots);
            wm.reserve<Stop>(q.slots);
            wm.reserve<Scratch>(q.scratch_cap);
            wm.reserve<DepState>(q.slots);
            wm.reserve<int>(q.slots);
            wm.reserve<unsigned char>(q.slots);
            wm.reserve<Entry>(q.row_limit);
            wm.reserve<Event>(s.saved_ne);
            wm.reserve<Stop>(s.saved_cap);
            wm.reserve<int>(size_t(2) * q.slots);
            wm.reserve<int>(kBins);
            wm.reserve<int>(q.slots);
            if (cub_sort) {
                wm.reserve<unsigned>(q.slots);
                wm.reserve<unsigned>(q.slots);
                wm.reserve<int>(q.slots);
                size_t tmp = 0;
                check(cub::DeviceRadixSort::SortPairs(nullptr, tmp, (unsigned*)nullptr, (unsigned*)nullptr,
                                                      (int*)nullptr, (int*)nullptr, q.slots, 0, 24));
                q.cub_temp_bytes = std::max<size_t>(1, tmp);
                wm.reserve<unsigned char>(q.cub_temp_bytes);
            }
            wm.commit();

            s.saved_indices = wm.take<int>(n);
            s.saved_result = wm.take<Result>(n);
            s.saved_rows = wm.take<Entry>(s.saved_nr);
            s.saved_events = wm.take<Event>(s.saved_ne);
            s.saved_stops = wm.take<Stop>(s.saved_cap);
            s.saved_counts = wm.take<Counters>(1);
            s.saved_slices = wm.take<HostSlice>(n);
            s.saved_host_count = wm.take<int>(1);
            q.in = take_packets(wm, q.capacity);
            q.out = take_packets(wm, q.capacity);
            q.nodes = wm.take<Node>(q.node_limit);
            q.roots = wm.take<int>(n);
            q.ids = wm.take<int>(size_t(Kinds) * q.slots);
            q.tile_zero = wm.take<int>(kTileZeroInts);
            q.counts = q.tile_zero;
            q.hist = q.tile_zero + 32;
            q.hist_cross = q.tile_zero + 32 + 2 * kBins;
            q.hist_shade = q.tile_zero + 32 + 3 * kBins;
            q.hist_dep = q.tile_zero + 32 + 4 * kBins;
            q.children = wm.take<int>(q.slots);
            q.totals = wm.take<Totals>(1);
            q.answers = wm.take<AnswerSlot>(q.slots);
            q.cross_rows = wm.take<Entry>(size_t(q.slots) * kCrossLimit);
            q.slot_stacks = wm.take<Packet>(size_t(q.slots) * kMaxStack);
            q.slot_events = wm.take<Event>(q.slots);
            q.slot_stops = wm.take<Stop>(q.slots);
            q.scratch = wm.take<Scratch>(q.scratch_cap);
            q.dep_state = wm.take<DepState>(q.slots);
            q.hit_patch = wm.take<int>(q.slots);
            q.direct_written = wm.take<unsigned char>(q.slots);
            q.rows = wm.take<Entry>(q.row_limit);
            q.events = wm.take<Event>(s.saved_ne);
            q.stops = wm.take<Stop>(s.saved_cap);
            q.sorted = wm.take<int>(size_t(2) * q.slots);
            q.hist2 = wm.take<int>(kBins);
            q.sorted2 = wm.take<int>(q.slots);
            if (cub_sort) {
                q.cub_keys_in = wm.take<unsigned>(q.slots);
                q.cub_keys_out = wm.take<unsigned>(q.slots);
                q.cub_vals_in = wm.take<int>(q.slots);
                q.cub_vals_out = q.sorted2;
                q.cub_temp = wm.take<unsigned char>(q.cub_temp_bytes);
            }
            s.saved_q = q;
            s.saved_cub = cub_sort;
        }
        int* indices = s.saved_indices;
        check(cudaMemcpyAsync(indices, active.data(), active.size() * sizeof(int), cudaMemcpyHostToDevice));
        Result* result = s.saved_result;
        const char* pub_env = std::getenv("BOLT_KEPT4_DEVICE_G");
        const bool publish_dev = pub_env && *pub_env == '1';
        Entry* rows = nullptr;
        if (publish_dev) {
            check(cudaMalloc(&rows, size_t(nr) * sizeof(Entry)));
            out.device_rows.reset(rows, [](Entry* ptr) { cudaFree(ptr); });
        } else {
            rows = s.saved_rows;
        }
        const char* trim_env = std::getenv("BOLT_KEPT4_COMPACT");
        const char* aux_env = std::getenv("BOLT_KEPT4_AUX");
        const bool keep_aux = aux_env && *aux_env == '1';
        const bool compact = out.device_rows && (keep_aux || (trim_env && *trim_env == '1'));
        Entry* host_rows = compact ? s.saved_rows : nullptr;
        HostSlice* slices = compact ? s.saved_slices : nullptr;
        int* host_count = compact ? s.saved_host_count : nullptr;
        if (compact) check(cudaMemsetAsync(host_count, 0, sizeof(int)));
        const char* raw_env = std::getenv("BOLT_KEPT4_EVENT_VIEW");
        const char* surv_env = std::getenv("BOLT_KEPT4_SURVEY");
        const bool retain_events = ne && raw_env && *raw_env == '1' && surv_env && *surv_env == '1';
        Event* events = retain_events ? s.mem.alloc<Event>(ne) : s.saved_events;
        if (retain_events) out.event_view = events;
        Stop* stops = s.saved_stops;
        Counters* counts = s.saved_counts;
        check(cudaMemset(counts, 0, sizeof(Counters)));
        if (wf_reuse && ne && !s.cache.size) {
            check(cudaMemGetInfo(&free_bytes, &total_bytes));
            free_bytes = std::min(free_bytes, bolt::arena_budget_bytes());
            s.cache.size = unsigned(std::min(size_t(n) * 64,
                                             free_bytes / (10 * (sizeof(bolt::resident::wave::Memo) + sizeof(int)))));
            if (s.cache.size) {
                s.cache.entries = s.mem.alloc<bolt::resident::wave::Memo>(s.cache.size);
                s.cache.occupied = s.mem.alloc<int>(s.cache.size);
                check(cudaMemset(s.cache.occupied, 0, sizeof(int) * s.cache.size));
            }
        }
        Queue q = s.saved_q;
        q.cache = s.cache;
        q.base = q.target = q.offset = 0;
        q.event_limit = ne;
        q.stop_limit = cap;
        check(cudaMemset(q.totals, 0, sizeof(Totals)));

        // Overlap host page-faulting of out.rows/out.slices/out.events with GPU execution.
        std::future<void> touch;
        if (compact) {
            const int pre_rows = shares.empty() ? n * 8 : n * 36;
            touch = std::async(std::launch::async, [&out, n, pre_rows, ne, retain_events] {
                out.slices.resize(n);
                out.rows.resize(pre_rows);
                if (!retain_events) out.events.resize(ne);
            });
        } else {
            const int pre_entries = int(std::min(size_t(nr) * 5 / 8, size_t(q.row_limit) / 8));
            touch = std::async(std::launch::async, [&out, pre_entries, ne, retain_events] {
                out.rows.resize(pre_entries);
                if (!retain_events) out.events.resize(ne);
            });
        }

        const auto ready = Clock::now();
        if (ncu_mark) cudaProfilerStart();
        const int root_blocks = std::min(s.lane_count / kThreads, (n + kThreads - 1) / kThreads);
        if (v.fogs) fast_roots<true, 4><<<root_blocks, kThreads>>>(v, s.lanes, indices, n, q, result);
        else fast_roots<false, 4><<<root_blocks, kThreads>>>(v, s.lanes, indices, n, q, result);
        check(cudaGetLastError());

        auto read_totals = [&]() -> Totals {
            check(cudaMemcpyAsync(s.h_totals, q.totals, sizeof(Totals), cudaMemcpyDeviceToHost));
            check(cudaStreamSynchronize(nullptr));
            return *s.h_totals;
        };
        Totals used = read_totals();
        const int tail_limit = tail_scale > 0 ? std::min(q.slots, sm * warp * tail_scale) : 0;
        const int bin_blocks = sm * 8;

        while (used.next) {
            const int size = used.next;
            q.target = q.base + size;
            check(cudaMemsetAsync(&q.totals->next, 0, sizeof(int)));
            if (size <= tail_limit) {
                check(cudaMemsetAsync(q.hist2, 0, kBins * sizeof(int)));
                const int tg = std::min(bin_blocks, (size + kThreads - 1) / kThreads);
                tail_bin_hist<<<tg, kThreads>>>(q, size);
                prefix_256<<<1, kBins>>>(q.hist2);
                tail_bin_scatter<<<tg, kThreads>>>(q, size);
                if (v.fogs) fast_tail<true, true><<<(size + warp - 1) / warp, warp>>>(v, q, size);
                else fast_tail<false, true><<<(size + warp - 1) / warp, warp>>>(v, q, size);
                check(cudaGetLastError());
                used = read_totals();
                q.base = q.target + used.next;
                break;
            }
            for (q.offset = 0; q.offset < size; q.offset += q.slots) {
                const int tile = std::min(size - q.offset, q.slots);
                const int grid = (tile + kThreads - 1) / kThreads;
                const int cap_grid = std::min(grid, bin_blocks);
                check(cudaMemsetAsync(q.tile_zero, 0, kTileZeroInts * sizeof(int)));
                fast_classify<<<grid, kThreads>>>(q, tile);

                if (sort_cross) {
                    if (cub_sort) {
                        int ch_n = 0;
                        check(cudaMemcpy(&ch_n, q.counts + ChannelStep, sizeof(int), cudaMemcpyDeviceToHost));
                        cub_sort_kind<CubCross, ChannelStep>(v, q, ch_n, bin_blocks, 20);
                    } else {
                        prefix_256<<<1, kBins>>>(q.hist_cross);
                        bin_scatter<SortCross, ChannelStep><<<cap_grid, kThreads>>>(v, q, q.hist_cross);
                    }
                    if (split_cross) {
                        fast_cross_only<true, 6><<<grid, kThreads>>>(v, q);
                        fast_locate_route<true><<<grid, kThreads>>>(v, q);
                    } else {
                        fast_prepare<true, true, 4><<<grid, kThreads>>>(v, q);
                    }
                } else {
                    if (split_cross) {
                        fast_cross_only<false, 6><<<grid, kThreads>>>(v, q);
                        fast_locate_route<false><<<grid, kThreads>>>(v, q);
                    } else {
                        fast_prepare<true, false, 4><<<grid, kThreads>>>(v, q);
                    }
                }
                fast_prepare<false, false, 4><<<cap_grid, kThreads>>>(v, q);

                fast_prefixes2<<<2, kBins>>>(q);
                fast_regroup<<<dim3(grid, 2), kThreads>>>(q);
                fast_answer_glass<<<cap_grid, kThreads>>>(v, q);
                fast_intersect_ordinary<<<grid, kThreads>>>(v, q);

                if (hw_shade) {
                    const int g256 = (tile + 255) / 256;
                    hw_classify_answer<<<g256, 256>>>(v, q);
                    wf2_shade_uniform<<<g256, 256>>>(v, q);
                    if (sort_shade) {
                        check(cudaMemsetAsync(q.hist2, 0, kBins * sizeof(int)));
                        bin_histogram<SortShade, ShadeLawLambert><<<cap_grid, kThreads>>>(v, q);
                        prefix_256<<<1, kBins>>>(q.hist2);
                        bin_scatter<SortShade, ShadeLawLambert><<<cap_grid, kThreads>>>(v, q, q.hist2);
                    }
                    const int hw_grid = std::min(sm * 16, (tile + 15) / 16);
                    if (sort_shade) hw_shade_law<true, 3><<<hw_grid, 256>>>(v, q);
                    else hw_shade_law<false, 3><<<hw_grid, 256>>>(v, q);
                    wf2_shade_class<ShadeOther, false, 4><<<cap_grid, kThreads>>>(v, q);
                } else if (sort_shade) {
                    if (cub_sort) {
                        int sh_n = 0;
                        check(cudaMemcpy(&sh_n, q.counts + Shade, sizeof(int), cudaMemcpyDeviceToHost));
                        cub_sort_kind<CubShade, Shade>(v, q, sh_n, bin_blocks, 24);
                    } else {
                        prefix_256<<<1, kBins>>>(q.hist_shade);
                        bin_scatter<SortShade, Shade><<<cap_grid, kThreads>>>(v, q, q.hist_shade);
                    }
                    fast_shade_unmasked<true, 4><<<grid, kThreads>>>(v, q);
                } else {
                    fast_shade_unmasked<false, 4><<<grid, kThreads>>>(v, q);
                }
                fast_shade_masked<<<cap_grid, kThreads>>>(v, q);
                if (q.cache.size && !v.shares)
                    fast_remember<<<dim3(grid, 2), kThreads>>>(q);

                if (v.fogs) fast_finish<Kind::PassRay, true, false, false, 4><<<cap_grid, kThreads>>>(v, q);
                else fast_finish<Kind::PassRay, false, false, false, 4><<<cap_grid, kThreads>>>(v, q);

                const bool flat = !v.fogs;
                const bool use_direct = flat && light_deposit && direct_rows;
                if (flat) {
                    constexpr int warps = kThreads / 32;
                    if (use_direct) fast_pairs_direct<<<(tile + warps - 1) / warps, kThreads>>>(v, q);
                    else fast_pairs<<<(tile + warps - 1) / warps, kThreads>>>(v, q);
                }
                if (flat && light_deposit) {
                    if (sort_deposit) {
                        prefix_256<<<1, kBins>>>(q.hist_dep);
                        bin_scatter<SortDeposit, Deposit><<<cap_grid, kThreads>>>(v, q, q.hist_dep);
                        if (use_direct) fast_deposit_record<true, true><<<grid, kThreads>>>(v, q);
                        else fast_deposit_record<true, false><<<grid, kThreads>>>(v, q);
                        if (sort_draw) {
                            check(cudaMemsetAsync(q.hist2, 0, kBins * sizeof(int)));
                            bin_histogram<SortShade, DepositDraw><<<cap_grid, kThreads>>>(v, q);
                            prefix_256<<<1, kBins>>>(q.hist2);
                            bin_scatter<SortShade, DepositDraw><<<cap_grid, kThreads>>>(v, q, q.hist2);
                            if (use_direct) fast_deposit_draw<true, true, 4><<<grid, kThreads>>>(v, q);
                            else fast_deposit_draw<true, false, 4><<<grid, kThreads>>>(v, q);
                        } else {
                            if (use_direct) fast_deposit_draw<false, true, 4><<<grid, kThreads>>>(v, q);
                            else fast_deposit_draw<false, false, 4><<<grid, kThreads>>>(v, q);
                        }
                    } else {
                        if (use_direct) {
                            fast_deposit_record<false, true><<<grid, kThreads>>>(v, q);
                            fast_deposit_draw<false, true, 4><<<grid, kThreads>>>(v, q);
                        } else {
                            fast_deposit_record<false, false><<<grid, kThreads>>>(v, q);
                            fast_deposit_draw<false, false, 4><<<grid, kThreads>>>(v, q);
                        }
                    }
                } else if (sort_deposit) {
                    prefix_256<<<1, kBins>>>(q.hist_dep);
                    bin_scatter<SortDeposit, Kind::Deposit><<<cap_grid, kThreads>>>(v, q, q.hist_dep);
                    if (v.fogs) fast_finish<Kind::Deposit, true, false, true, 4><<<grid, kThreads>>>(v, q);
                    else fast_finish<Kind::Deposit, false, true, true, 4><<<grid, kThreads>>>(v, q);
                } else {
                    if (v.fogs) fast_finish<Kind::Deposit, true, false, false, 4><<<grid, kThreads>>>(v, q);
                    else fast_finish<Kind::Deposit, false, true, false, 4><<<grid, kThreads>>>(v, q);
                }
                if (use_direct) fast_emit<true><<<grid, kThreads>>>(q, tile);
                else fast_emit<false><<<grid, kThreads>>>(q, tile);
                check(cudaGetLastError());
            }
            used = read_totals();
            q.base = q.target;
            std::swap(q.in, q.out);
        }

        const int fold_blocks = std::min(s.fold_warps / 4, (n + 3) / 4);
        fast_fold_segments<<<fold_blocks, 128>>>(s.fold_lanes, n, q, counts, result, rows, nr, events, ne, stops, cap);
        check(cudaGetLastError());
        if (ncu_mark) cudaProfilerStop();
        Counters cused{};
        check(cudaMemcpy(&cused, counts, sizeof(cused), cudaMemcpyDeviceToHost));
        const auto traced = Clock::now();
        if (q.cache.size && v.shares) {
            Totals fin{};
            check(cudaMemcpy(&fin, q.totals, sizeof(fin), cudaMemcpyDeviceToHost));
            std::printf("KEPT_WF_REUSE cache=%u hits=%d queries=%d pct=%.1f%%\n", q.cache.size, fin.hits,
                        fin.queries, fin.queries > 0 ? 100.0 * double(fin.hits) / double(fin.queries) : 0.0);
        }

        receive(out.results, result, n);
        notify(out.results);
        const auto notified = Clock::now();

        order_segments<64, 2, 1><<<n, 64>>>(result, rows);
        order_segments<256, 8, 128><<<n, 256>>>(result, rows);
        order_segments<512, 8, 2048><<<n, 512>>>(result, rows);
        check(cudaStreamSynchronize(nullptr));
        const auto ordered = Clock::now();

        if (touch.valid()) touch.get();
        receive(out.stopped, stops, std::min(cused.stops, cap));
        if (compact) {
            fast_host_slices<<<(n + 3) / 4, 4 * warp>>>(result, n, v.origins, indices, rows, host_rows, slices,
                                                        host_count, keep_aux ? s.entry_count : -1);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(s.h_host_count, host_count, sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaStreamSynchronize(nullptr));
            const int payload = *s.h_host_count;
            receive(out.slices, slices, n);
            receive(out.rows, host_rows, payload);
            std::printf("KEPT_COMPACT rows=%d transferred=%d\n", cused.rows, payload);
        } else {
            receive(out.rows, rows, std::min(cused.rows, nr));
        }
        if (!retain_events) receive(out.events, events, std::min(cused.events, ne));
        out.prepare_ms = ms(ready - start);
        out.kernel_ms = ms(traced - ready);
        out.sort_ms = ms(ordered - notified);
        out.receive_ms = ms(Clock::now() - ordered) + ms(notified - traced);
        return out;
    }
}  // namespace bolt::kept_wave_fast
