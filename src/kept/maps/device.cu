#include "src/kept/field_read/read2_buffer.cuh"
// Flight raster. Geometry and adjacency stay resident across all views of a
// read. A radix key puts the tile first and the original triangle number
// second. Thus the order of atomic reservations never affects the map.
#include "maps.hpp"
#include "map_stream.cuh"
#include "edges.cuh"
#include <bit>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace bolt::read2 {
    namespace {
        using Key = unsigned long long;
        struct Totals {
            Key submitted, aside, pairs, tested, covered, components;
        };
        constexpr int W = 8, H = 4;
        // The greatest edge value over a rectangular range is attained at
        // the corner chosen by the signed slopes. Use exactly test()'s order
        // of operations, including reach and slack. IEEE rounded operations
        // are monotone here, so a negative maximum excludes every lane.
        __device__ bool possible(const View& v, const Setup& s, int l, int r, int b, int t, Real round) {
            for (int k = 0; k < 3; ++k) {
                const Real a = v.coord_a(s.sign * s.ex[k] < 0 ? l : r);
                const Real y = v.coord_b(s.sign * s.ey[k] < 0 ? b : t);
                const Real edge = s.e0[k] + a * s.ex[k] + y * s.ey[k];
                const Real reach = std::abs(s.ex[k]) * v.half_a() + std::abs(s.ey[k]) * v.half_b();
                const Real slack = round * (std::abs(s.e0[k]) + std::abs(s.ex[k]) + std::abs(s.ey[k]));
                if (s.sign * edge + reach + slack < 0)
                    return false;
            }
            return true;
        }

        __global__ void project(View view, const Flat* flat, int n, const char* active, Setup* setups, int* parents,
                                Totals* totals, Key* pairs, Key capacity, Real round, bool reuse) {
            int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
                return;
            Setup s = make_setup(view, flat[t]);
            if (reuse) {
                s.comp = setups[t].comp;
                s.cut = setups[t].cut;
            } else {
                parents[t] = s.facing ? t : -1;
            }
            setups[t] = s;
            if (!active[s.cell])
                return;
            atomicAdd(&totals->submitted, 1ULL);
            if (!s.valid) {
                atomicAdd(&totals->aside, 1ULL);
                return;
            }
            atomicAdd(&totals->tested, Key(s.i1 - s.i0 + 1) * (s.j1 - s.j0 + 1));
            int nx = (view.width + W - 1) / W;
            Key size = Key(s.i1 / W - s.i0 / W + 1) * (s.j1 / H - s.j0 / H + 1);
            // A triangle straddling the eye plane was assigned the
            // entire lattice. Reject it before expanding that rectangle.
            if (!possible(view, s, s.i0, s.i1, s.j0, s.j1, round))
                return;
            for (int y = s.j0 / H; y <= s.j1 / H; ++y)
                for (int x = s.i0 / W; x <= s.i1 / W; ++x) {
                    if (size > 1 && !possible(view, s, x * W, x * W + W - 1, y * H, y * H + H - 1, round))
                        continue;
                    Key pos = atomicAdd(&totals->pairs, 1ULL);
                    if (pos < capacity)
                        pairs[pos] = (Key(y * nx + x) << 32) | unsigned(t);
                }
        }

        __device__ int root(int* parent, int x) {
            for (;;) {
                int a = atomicAdd(parent + x, 0);
                if (a == x)
                    return x;
                int b = atomicAdd(parent + a, 0);
                atomicMin(parent + x, b);
                x = b;
            }
        }
        // Every successful hook strictly decreases a root. After the launch the
        // least numbered triangle is the representative, as in the host union.
        __global__ void join(Setup* setups, const int* adj, int n, int* parent) {
            int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n || !setups[t].facing)
                return;
            unsigned cut = 0;
            for (int k = 0; k < 3; ++k) {
                int u = adj[t * 3 + k];
                if (u < 0 || setups[t].facing != setups[u].facing) {
                    cut |= 1u << k;
                } else if (t < u) {
                    for (;;) {
                        int a = root(parent, t), b = root(parent, u);
                        if (a == b)
                            break;
                        int high = max(a, b);
                        if (atomicCAS(parent + high, high, min(a, b)) == high)
                            break;
                    }
                }
            }
            setups[t].cut = cut;
        }
        __global__ void labels(Setup* setups, int* parent, int n, Totals* totals) {
            int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n || !setups[t].facing)
                return;
            int a = root(parent, t);
            setups[t].comp = a;
            atomicExch(parent + t, a);
            if (a == t)
                atomicAdd(&totals->components, 1ULL);
        }
        __device__ int lower(const Key* keys, int count, Key target) {
            int lo = 0;
            while (lo < count) {
                int mid = lo + (count - lo) / 2;
                if (keys[mid] < target)
                    lo = mid + 1;
                else
                    count = mid;
            }
            return lo;
        }
        constexpr int dense = 512;
        template <bool cooperative>
        __global__ void raster(View view, const Setup* setups, const Key* keys, int count, Real round,
                               PencilCell* cells, PencilHit* hits, Totals* totals) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int lane = threadIdx.x % 32;
            const int owner = cooperative ? idx / 32 : idx;
            const int tile = owner / 32;
            const int nx = (view.width + W - 1) / W;
            const int i = tile % nx * W + owner % W, j = tile / nx * H + (owner % 32) / W;
            if (i >= view.width || j >= view.height)
                return;
            const int end = lower(keys, count, Key(tile + 1) << 32);
            const int begin = lower(keys, end, Key(tile) << 32);
            if ((end - begin >= dense) != cooperative)
                return;
            const int p = j * view.width + i;
            int covered = 0;
            PencilCell cell{};
            PencilHit best{};
            if constexpr (cooperative) {
                // One warp per point for long bins. Lanes examine a run
                // of 32 consecutive sorted triangles in parallel. Consume
                // the surviving bits in increasing order for exact ties,
                // plane merges and bounded component admission.
                for (int k = begin; k < end; k += 32) {
                    bool keep = false;
                    if (k + lane < end) {
                        const Setup& s = setups[unsigned(keys[k + lane])];
                        keep = i >= s.i0 && i <= s.i1 && j >= s.j0 && j <= s.j1 &&
                               possible(view, s, i, i, j, j, round);
                    }
                    unsigned mask = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0) {
                        while (mask) {
                            const int q = k + __ffs(mask) - 1;
                            test(view, setups[unsigned(keys[q])], i, j, round, cell, best, covered);
                            mask &= mask - 1;
                        }
                    }
                }
                if (lane)
                    return;
            } else {
                for (int k = begin; k < end; ++k) {
                    const Setup& s = setups[unsigned(keys[k])];
                    if (i >= s.i0 && i <= s.i1 && j >= s.j0 && j <= s.j1)
                        test(view, s, i, j, round, cell, best, covered);
                }
            }
            hits[p] = best;
            cells[p] = cell;
            if (covered)
                atomicAdd(&totals->covered, Key(covered));
        }
    }  // namespace

    struct Device {
        bool perspective = false;
        Vec3 origin{};
        Key components = 0;
        MapStream queue;
        MapBuffer<Flat> flat{queue};
        MapBuffer<Setup> setups{queue};
        MapBuffer<int> adj{queue}, parent{queue};
        MapBuffer<char> active{queue}, scratch{queue};
        MapBuffer<Key> keys{queue}, sorted{queue};
        MapBuffer<Totals> totals{queue};
        MapBuffer<PencilHit> hits{queue};
        MapBuffer<PencilCell> cells{queue};
    };

    void device_prepare(Raster& r) {
        r.device = std::make_shared<Device>();
        auto& d = *r.device;
        const int n = int(r.flat.size());
        d.flat.upload(r.flat.data(), n);
        d.parent.reserve(n);
        d.setups.reserve(n);
        d.totals.reserve(1);
        d.keys.reserve(4ull * n);
        const int edges = 3 * n;
        const size_t cap = std::bit_ceil(size_t(edges) + 1);
        MapBuffer<int> heads(d.queue), next(d.queue), slots(d.queue), counts(d.queue);
        heads.reserve(cap);
        next.reserve(edges);
        slots.reserve(edges);
        counts.reserve(2);
        d.adj.reserve(edges);
        auto stream = d.queue.stream;
        check(cudaMemsetAsync(heads.p, 0xff, cap * sizeof(int), stream));
        check(cudaMemsetAsync(counts.p, 0, 2 * sizeof(int), stream));
        measure("insert_edges", insert_edges, (edges + 127) / 128, 128, stream, [&] {
            insert_edges<<<(edges + 127) / 128, 128, 0, stream>>>(d.flat.p, edges, int(cap - 1), heads.p, next.p, slots.p);
        });
        check(cudaGetLastError());
        measure("match_edges", match_edges, (edges + 127) / 128, 128, stream, [&] {
            match_edges<<<(edges + 127) / 128, 128, 0, stream>>>(d.flat.p, edges, heads.p, next.p, slots.p, d.adj.p, counts.p);
        });
        check(cudaGetLastError());
        int result[2];
        counts.download(result, 2);
        d.queue.sync();
        r.adjacency.edges = result[0];
        r.adjacency.shared = result[1];
    }

    bool device_view(Raster& r, const View& view, const std::vector<char>& active, Real round, PencilHit* hits,
                     PencilCell* cells, int* component, PencilCounts& counts) {
        const int n = int(r.flat.size()), pixels = view.width * view.height;
        auto& d = *r.device;
        auto stream = d.queue.stream;
        // Perspective facing is sign(dot(normal, p0-origin)). Neither
        // components nor silhouette edges depend on the face axes or mask.
        const bool reuse = d.perspective && view.kind == PencilKind::PERSPECTIVE &&
                           d.origin.x == view.origin.x && d.origin.y == view.origin.y && d.origin.z == view.origin.z;
        d.perspective = false;
        d.active.upload(active.data(), active.size());
        d.hits.reserve(pixels);
        d.cells.reserve(pixels);
        Totals total{};
        const int blocks = (n + 127) / 128;
        for (;;) {
            check(cudaMemsetAsync(d.totals.p, 0, sizeof(Totals), stream));
            measure("project", project, blocks, 128, stream, [&] {
                project<<<blocks, 128, 0, stream>>>(view, d.flat.p, n, d.active.p, d.setups.p, d.parent.p, d.totals.p, d.keys.p,
                                     d.keys.capacity, round, reuse);
            });
            check(cudaGetLastError());
            d.totals.download(&total, 1);
            d.queue.sync();
            if (total.pairs > 32000000ULL)
                return false;
            if (total.pairs <= d.keys.capacity)
                break;
            d.keys.reserve(total.pairs);
        }
        if (!reuse) {
            measure("join", join, blocks, 128, stream, [&] {
                join<<<blocks, 128, 0, stream>>>(d.setups.p, d.adj.p, n, d.parent.p);
            });
            check(cudaGetLastError());
            measure("labels", labels, blocks, 128, stream, [&] {
                labels<<<blocks, 128, 0, stream>>>(d.setups.p, d.parent.p, n, d.totals.p);
            });
            check(cudaGetLastError());
        }
        const int m = int(total.pairs);
        if (m) {
            size_t bytes = 0;
            d.sorted.reserve(m);
            check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, d.keys.p, d.sorted.p, m, 0, 64, stream));
            d.scratch.reserve(bytes);
            check(cub::DeviceRadixSort::SortKeys(d.scratch.p, bytes, d.keys.p, d.sorted.p, m, 0, 64, stream));
        }
        const int tiles = ((view.width + W - 1) / W) * ((view.height + H - 1) / H);
        measure("raster<false>", raster<false>, (tiles + 3) / 4, 128, stream, [&] {
            raster<false><<<(tiles + 3) / 4, 128, 0, stream>>>(view, d.setups.p, d.sorted.p, m, round, d.cells.p, d.hits.p,
                                                d.totals.p);
        });
        check(cudaGetLastError());
        if (m >= dense)
            measure("raster<true>", raster<true>, tiles * 8, 128, stream, [&] {
                raster<true><<<tiles * 8, 128, 0, stream>>>(view, d.setups.p, d.sorted.p, m, round, d.cells.p, d.hits.p, d.totals.p);
            });
        check(cudaGetLastError());
        d.cells.download(cells, pixels);
        d.hits.download(hits, pixels);
        d.parent.download(component, n);
        d.totals.download(&total, 1);
        d.queue.sync();
        d.perspective = view.kind == PencilKind::PERSPECTIVE;
        d.origin = view.origin;
        if (!reuse)
            d.components = total.components;
        counts.components += d.components;
        counts.triangles_submitted += total.submitted;
        counts.triangles_set_aside += total.aside;
        counts.points_tested += total.tested;
        counts.points_covered += total.covered;
        return true;
    }
}  // namespace bolt::read2
