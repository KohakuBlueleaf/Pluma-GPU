// The rasteriser of the light maps on the card. Kernels are the earlier device path's (read2/device.cu) in method: projection of the
// lent triangles to the view's lattice and their pairs with 8 x 4 tiles, a radix sort of the pairs by tile then triangle, one thread (or,
// for a dense tile, one warp) a lattice point taking the triangles in that order, so that the result never depends on the order of the
// atomics; the host's own functions (read2/raster.hpp: make_setup, test) are what decides, compiled for the card. What is new here is the
// output: the container's layout made on the card (counts, scans, a gather) and the host copy of the map only where a lattice cell holds
// something, written straight from the card into memory nobody has initialised.
#include "device_maps.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "src/kept/maps/edges.cuh"
#include "src/kept/maps/map_stream.cuh"

namespace bolt::lamp_device {

    using namespace bolt::read2;

    namespace {
        using Key = unsigned long long;
        struct Totals {
            Key submitted, aside, pairs, tested, covered, components;
        };
        constexpr int W = 8, H = 4;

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
        // Every successful hook strictly decreases a root: the least numbered triangle is the representative, as in the host's union.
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

        // One lattice point by a warp, for a tile whose bin is long. What test() does for a triangle is split: the part that depends on the
        // triangle alone (the edge functions, overlap and cover, the cell's bounds on the distance, the meeting's distance) is made by a lane a
        // triangle, 32 at a time; the part that depends on what came before (the planes of the cell, its surfaces, the nearest meeting) is made
        // in the order of the sort, every lane keeping the same count, flags and nearest meeting, lane k the plane k and the surface k, so that
        // the search of the planes and the surfaces is one ballot. Every operation is test()'s, on the same values in the same order.
        struct Record {
            bool overlaps, covers, open, hit, front;
            Real distance, nearest, farthest;
        };

        __device__ Record triangle_record(const View& v, const Setup& s, int i, int j, Real round) {
            Record r{};
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            const Real a = v.coord_a(i), b = v.coord_b(j), half_a = v.half_a(), half_b = v.half_b();
            const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
            Real e[3], reach[3], slack[3];
            bool overlaps = true, covers = true;
            for (int k = 0; k < 3; ++k) {
                e[k] = s.e0[k] + a * s.ex[k] + b * s.ey[k];
                reach[k] = std::abs(s.ex[k]) * half_a + std::abs(s.ey[k]) * half_b;
                slack[k] = round * (std::abs(s.e0[k]) + std::abs(s.ex[k]) + std::abs(s.ey[k]));
                overlaps = overlaps && s.sign * e[k] + reach[k] + slack[k] >= Real(0.0);
                covers = covers && s.sign * e[k] - reach[k] > slack[k];
            }
            r.overlaps = overlaps;
            r.covers = covers;
            if (overlaps) {
                for (int k = 0; k < 3; ++k) {
                    if (((s.cut >> k) & 1u) != 0 && std::abs(e[k]) <= reach[k] + slack[k]) {
                        r.open = true;
                    }
                }
                cell_bounds(v, s, a, b, half_a, half_b, &r.nearest, &r.farthest);
            }
            bool inside = true;
            for (int k = 0; k < 3 && inside; ++k) {
                inside = e[k] == Real(0.0) ? s.owned[k] : s.sign * e[k] > Real(0.0);
            }
            if (!inside) {
                return r;
            }
            Real distance, denominator;
            if (perspective) {
                denominator = s.s0 + a * s.sx + b * s.sy;
                if (!(s.sign * denominator > Real(0.0))) {
                    return r;
                }
                distance = std::sqrt(Real(1.0) + a * a * xx + b * b * yy) * (s.n0 / denominator);
            } else {
                denominator = s.s0;
                const Real t = (s.n0 - a * s.nx - b * s.ny) / denominator;
                if (!(t > Real(0.0))) {
                    return r;
                }
                distance = t;
            }
            r.hit = true;
            r.distance = distance;
            r.front = denominator < Real(0.0);
            return r;
        }

        __device__ void warp_point(const View& view, const Setup* setups, const Key* keys, int begin, int end, int i, int j,
                                   Real round, int lane, PencilCell& out, PencilHit& best, int& covered) {
            constexpr unsigned full = 0xffffffffu;
            // Replicated in every lane.
            int count = 0, groups = 0;
            bool overflow = false, partial = false, group_overflow = false;
            // Lane k's plane k and surface k.
            PencilCell::Plane plane{};
            PencilCell::Group group{};
            for (int k = begin; k < end; k += 32) {
                bool keep = false;
                Record rec{};
                if (k + lane < end) {
                    const Setup& s = setups[unsigned(keys[k + lane])];
                    keep = i >= s.i0 && i <= s.i1 && j >= s.j0 && j <= s.j1 && possible(view, s, i, i, j, j, round);
                    if (keep) {
                        rec = triangle_record(view, s, i, j, round);
                    }
                }
                unsigned mask = __ballot_sync(full, keep);
                while (mask) {
                    const int src = __ffs(mask) - 1;
                    mask &= mask - 1;
                    const Setup& s = setups[unsigned(keys[k + src])];
                    Record r;
                    r.overlaps = __shfl_sync(full, rec.overlaps, src);
                    r.covers = __shfl_sync(full, rec.covers, src);
                    r.open = __shfl_sync(full, rec.open, src);
                    r.hit = __shfl_sync(full, rec.hit, src);
                    r.front = __shfl_sync(full, rec.front, src);
                    r.distance = __shfl_sync(full, rec.distance, src);
                    r.nearest = __shfl_sync(full, rec.nearest, src);
                    r.farthest = __shfl_sync(full, rec.farthest, src);
                    int surface = -1;
                    if (r.overlaps) {
                        // put_in_cell
                        partial = partial || s.cover < Real(1.0) || s.varies;
                        if (!(overflow && !r.covers)) {
                            const bool match =
                                lane < count && coplanar(plane, s, round) && plane.cover == s.cover && plane.varies == s.varies;
                            const unsigned found = __ballot_sync(full, match);
                            if (found) {
                                if (lane == __ffs(found) - 1) {
                                    plane.covered = plane.covered || r.covers;
                                }
                            } else if (count >= PENCIL_CELL_PLANES) {
                                overflow = true;
                            } else {
                                if (lane == count) {
                                    plane.normal = s.unit;
                                    plane.offset = s.off;
                                    plane.covered = r.covers;
                                    plane.cover = s.cover;
                                    plane.varies = s.varies;
                                }
                                ++count;
                            }
                        }
                        // group_for
                        const unsigned has = __ballot_sync(full, lane < groups && group.component == s.comp);
                        if (has) {
                            surface = __ffs(has) - 1;
                        } else if (groups >= PENCIL_CELL_GROUPS) {
                            group_overflow = true;
                        } else {
                            if (lane == groups) {
                                group.component = s.comp;
                            }
                            surface = groups++;
                        }
                        if (surface >= 0 && lane == surface) {
                            if (r.open) {
                                group.open = true;
                            }
                            group.nearest = std::min(group.nearest, r.nearest);
                            group.farthest = std::max(group.farthest, r.farthest);
                        }
                    }
                    if (r.hit) {
                        ++covered;
                        if (surface >= 0 && lane == surface && group.sheets < 2) {
                            group.sheets += 1;
                        }
                        if (nearer(r.distance, !r.front, s, best)) {
                            const Vec3 n = (Real(1.0) / length(s.normal)) * s.normal;
                            best.kind = r.front || s.two_sided ? PencilHit::Kind::SURFACE : PencilHit::Kind::ABSORBED;
                            best.cell = s.cell;
                            best.key_known = true;
                            best.key = s.key;
                            best.distance = r.distance;
                            best.side = r.front ? 1 : -1;
                            best.normal = r.front ? n : -n;
                        }
                    }
                }
            }
            // The record of the point: the planes and surfaces the lanes hold, gathered by lane 0.
            out.partial = partial;
            out.count = static_cast<std::uint8_t>(count);
            out.overflow = overflow;
            out.groups = static_cast<std::uint8_t>(groups);
            out.group_overflow = group_overflow;
            for (int k = 0; k < PENCIL_CELL_PLANES; ++k) {
                PencilCell::Plane q;
                q.normal.x = __shfl_sync(full, plane.normal.x, k);
                q.normal.y = __shfl_sync(full, plane.normal.y, k);
                q.normal.z = __shfl_sync(full, plane.normal.z, k);
                q.offset = __shfl_sync(full, plane.offset, k);
                q.covered = __shfl_sync(full, plane.covered, k);
                q.cover = __shfl_sync(full, plane.cover, k);
                q.varies = __shfl_sync(full, plane.varies, k);
                if (lane == 0 && k < count) {
                    out.plane[k] = q;
                }
            }
            for (int k = 0; k < PENCIL_CELL_GROUPS; ++k) {
                PencilCell::Group q;
                q.component = __shfl_sync(full, group.component, k);
                q.open = __shfl_sync(full, group.open, k);
                q.sheets = static_cast<std::uint8_t>(__shfl_sync(full, int(group.sheets), k));
                q.nearest = __shfl_sync(full, group.nearest, k);
                q.farthest = __shfl_sync(full, group.farthest, k);
                if (lane == 0 && k < groups) {
                    out.group[k] = q;
                }
            }
        }

        template <bool cooperative>
        __global__ void raster(View view, const Setup* setups, const Key* keys, int count, Real round, PencilCell* cells,
                               PencilHit* hits, Totals* totals, int dense) {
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
                warp_point(view, setups, keys, begin, end, i, j, round, lane, cell, best, covered);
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

        __device__ bool holds(const PencilCell& c) {
            return c.count || c.groups || c.partial || c.overflow || c.group_overflow;
        }

        // The bands of PENCIL_BAND_ROWS lattice rows that hold a plane or a surface anywhere.
        __global__ void flag_bands(const PencilCell* cells, int width, int points, int* bands) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= points)
                return;
            const int band = (p / width) / PENCIL_BAND_ROWS;
            if (holds(cells[p]) && !bands[band])
                bands[band] = 1;
        }

        __global__ void count_lists(const PencilCell* cells, int points, int* planes, int* groups) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p > points)
                return;
            planes[p] = p < points ? int(cells[p].count) : 0;
            groups[p] = p < points ? int(cells[p].groups) : 0;
        }

        // The device pointers of a view's container arrays, plain data for a kernel's arguments.
        struct Arrays {
            int *hit_cell, *hit_i;
            std::uint64_t* hit_key;
            float* hit_f;
            int *cell_i, *plane_first, *group_first, *plane_i, *group_i;
            float *plane_f, *group_f;
        };

        // The container's arrays (docs/format.md lhit.*, lcell.*), in the order the exporter writes them.
        __global__ void gather(const PencilCell* cells, const PencilHit* hits, int points, Arrays r) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= points)
                return;
            const PencilHit& h = hits[p];
            r.hit_cell[p] = h.cell;
            r.hit_i[3 * p] = int(h.kind);
            r.hit_i[3 * p + 1] = h.key_known ? 1 : 0;
            r.hit_i[3 * p + 2] = h.side;
            r.hit_key[p] = h.key;
            float* f = r.hit_f + 7 * p;
            f[0] = h.unresolved.x;
            f[1] = h.unresolved.y;
            f[2] = h.unresolved.z;
            f[3] = h.distance;
            f[4] = h.normal.x;
            f[5] = h.normal.y;
            f[6] = h.normal.z;
            const PencilCell& c = cells[p];
            int* ci = r.cell_i + 5 * p;
            ci[0] = c.partial ? 1 : 0;
            ci[1] = c.count;
            ci[2] = c.overflow ? 1 : 0;
            ci[3] = c.group_overflow ? 1 : 0;
            ci[4] = c.groups;
            for (int a = 0; a < c.count; ++a) {
                const int k = r.plane_first[p] + a;
                float* pf = r.plane_f + 5 * k;
                pf[0] = c.plane[a].normal.x;
                pf[1] = c.plane[a].normal.y;
                pf[2] = c.plane[a].normal.z;
                pf[3] = c.plane[a].offset;
                pf[4] = c.plane[a].cover;
                r.plane_i[2 * k] = c.plane[a].covered ? 1 : 0;
                r.plane_i[2 * k + 1] = c.plane[a].varies ? 1 : 0;
            }
            for (int a = 0; a < c.groups; ++a) {
                const int k = r.group_first[p] + a;
                r.group_f[2 * k] = c.group[a].nearest;
                r.group_f[2 * k + 1] = c.group[a].farthest;
                r.group_i[3 * k] = c.group[a].component;
                r.group_i[3 * k + 1] = c.group[a].open ? 1 : 0;
                r.group_i[3 * k + 2] = c.group[a].sheets;
            }
        }
    }  // namespace

    // The lent triangles and their adjacency: made once, read by the kernels of every worker.
    struct Scene {
        MapStream queue;
        MapBuffer<Flat> flat{queue};
        MapBuffer<int> adj{queue};
        int triangles = 0;
    };

    // One worker: a stream and the scratch of a view's raster. A map is made by one worker; several maps by several workers at once.
    struct Gpu {
        std::shared_ptr<Scene> scene;
        bool perspective = false;
        Vec3 origin{};
        Key components = 0;
        MapStream queue;
        MapBuffer<Setup> setups{queue};
        MapBuffer<int> parent{queue};
        MapBuffer<char> active{queue}, scratch{queue};
        MapBuffer<Key> keys{queue}, sorted{queue};
        MapBuffer<Totals> totals{queue};
        MapBuffer<PencilHit> hits{queue};
        MapBuffer<PencilCell> cells{queue};
        MapBuffer<int> counts{queue}, firsts{queue}, band_flags{queue};
        std::size_t resident_bytes = 0;
    };

    namespace {
        // The pool of the maps kept on the card: its own, so that what it holds does not change how the rest of the process's allocations
        // behave. It keeps what it has taken until the maps are released (release_pool), so that making the next maps calls no driver.
        cudaMemPool_t resident_pool() {
            static cudaMemPool_t pool = [] {
                int device = 0;
                cudaMemPool_t made = nullptr;
                cudaMemPoolProps props{};
                props.allocType = cudaMemAllocationTypePinned;
                props.handleTypes = cudaMemHandleTypeNone;
                props.location.type = cudaMemLocationTypeDevice;
                if (cudaGetDevice(&device) == cudaSuccess) {
                    props.location.id = device;
                    if (cudaMemPoolCreate(&made, &props) == cudaSuccess) {
                        unsigned long long keep = ~0ull;
                        cudaMemPoolSetAttribute(made, cudaMemPoolAttrReleaseThreshold, &keep);
                    }
                }
                return made;
            }();
            return pool;
        }
    }  // namespace

    void release_pool() {
        if (cudaMemPool_t pool = resident_pool()) {
            cudaDeviceSynchronize();
            cudaMemPoolTrimTo(pool, 0);
        }
    }

    std::shared_ptr<Gpu> gpu_prepare(const std::vector<Flat>& flat, long* edges, long* shared) {
        auto scene = std::make_shared<Scene>();
        auto& sc = *scene;
        const int n = int(flat.size());
        sc.triangles = n;
        sc.flat.upload(flat.data(), n);
        const int e = 3 * n;
        const std::size_t cap = std::bit_ceil(std::size_t(e) + 1);
        MapBuffer<int> heads(sc.queue), next(sc.queue), slots(sc.queue), counts(sc.queue);
        heads.reserve(cap);
        next.reserve(e);
        slots.reserve(e);
        counts.reserve(2);
        sc.adj.reserve(e);
        auto stream = sc.queue.stream;
        check(cudaMemsetAsync(heads.p, 0xff, cap * sizeof(int), stream));
        check(cudaMemsetAsync(counts.p, 0, 2 * sizeof(int), stream));
        insert_edges<<<(e + 127) / 128, 128, 0, stream>>>(sc.flat.p, e, int(cap - 1), heads.p, next.p, slots.p);
        check(cudaGetLastError());
        match_edges<<<(e + 127) / 128, 128, 0, stream>>>(sc.flat.p, e, heads.p, next.p, slots.p, sc.adj.p, counts.p);
        check(cudaGetLastError());
        int result[2];
        counts.download(result, 2);
        sc.queue.sync();
        *edges = result[0];
        *shared = result[1];
        return gpu_worker(scene);
    }

    std::shared_ptr<Gpu> gpu_worker(const std::shared_ptr<Scene>& scene) {
        auto g = std::make_shared<Gpu>();
        auto& d = *g;
        d.scene = scene;
        const int n = scene->triangles;
        d.parent.reserve(n);
        d.setups.reserve(n);
        d.totals.reserve(1);
        d.keys.reserve(4ull * n);
        return g;
    }

    namespace {
        __global__ void table_extract(const Flat* flat, int n, std::uint64_t* key, int* index) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = flat[i].key;
                index[i] = i;
            }
        }
        __global__ void table_cells(const Flat* flat, const int* index, int n, int* cell) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                cell[i] = flat[index[i]].cell;
            }
        }
        // A row is kept when it is the last of its (cell, key).
        __global__ void table_last(const Flat* flat, const int* index, int n, int* last) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                const Flat& a = flat[index[i]];
                bool keep = true;
                if (i + 1 < n) {
                    const Flat& b = flat[index[i + 1]];
                    keep = !(a.cell == b.cell && a.key == b.key);
                }
                last[i] = keep ? 1 : 0;
            }
        }
        __global__ void table_scatter(const Flat* flat, const int* index, const int* last, const int* where, int n,
                                      int* out_index, int* out_cell, std::uint64_t* out_key) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n && last[i]) {
                const int at = where[i];
                out_index[at] = index[i];
                out_cell[at] = flat[index[i]].cell;
                out_key[at] = flat[index[i]].key;
            }
        }
    }  // namespace

    std::shared_ptr<TriangleTable> gpu_triangle_table(Gpu& d) {
        const int n = d.scene->triangles;
        auto table = std::make_shared<TriangleTable>();
        if (n == 0) {
            return table;
        }
        auto stream = d.queue.stream;
        const Flat* flat = d.scene->flat.p;
        MapBuffer<std::uint64_t> key_a(d.queue), key_b(d.queue);
        MapBuffer<int> idx_a(d.queue), idx_b(d.queue), cell_a(d.queue), cell_b(d.queue), last(d.queue), where(d.queue);
        key_a.reserve(n);
        key_b.reserve(n);
        idx_a.reserve(n);
        idx_b.reserve(n);
        cell_a.reserve(n);
        cell_b.reserve(n);
        last.reserve(n + 1);
        where.reserve(n + 1);
        const int blocks = (n + 255) / 256;
        table_extract<<<blocks, 256, 0, stream>>>(flat, n, key_a.p, idx_a.p);
        std::size_t bytes = 0;
        // Two stable sorts: by key, then by cell: the rows come ordered by (cell, key) and, for a repeated key, by number.
        check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, key_a.p, key_b.p, idx_a.p, idx_b.p, n, 0, 64, stream));
        MapBuffer<char> temp(d.queue);
        temp.reserve(bytes);
        check(cub::DeviceRadixSort::SortPairs(temp.p, bytes, key_a.p, key_b.p, idx_a.p, idx_b.p, n, 0, 64, stream));
        table_cells<<<blocks, 256, 0, stream>>>(flat, idx_b.p, n, cell_a.p);
        std::size_t bytes2 = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, bytes2, cell_a.p, cell_b.p, idx_b.p, idx_a.p, n, 0, 32, stream));
        temp.reserve(bytes2);
        check(cub::DeviceRadixSort::SortPairs(temp.p, bytes2, cell_a.p, cell_b.p, idx_b.p, idx_a.p, n, 0, 32, stream));
        // idx_a: the numbers in (cell, key, number) order.
        table_last<<<blocks, 256, 0, stream>>>(flat, idx_a.p, n, last.p);
        std::size_t bytes3 = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, bytes3, last.p, where.p, n + 1, stream));
        temp.reserve(bytes3);
        check(cudaMemsetAsync(last.p + n, 0, sizeof(int), stream));  // the scan runs over n + 1 entries, the last of them 0
        check(cub::DeviceScan::ExclusiveSum(temp.p, bytes3, last.p, where.p, n + 1, stream));
        int count = 0;
        check(cudaMemcpyAsync(&count, where.p + n, sizeof(int), cudaMemcpyDeviceToHost, stream));
        d.queue.sync();
        const std::size_t total = 16ull * count;
        char* base = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&base), std::max<std::size_t>(total, 8)));
        table->memory = std::shared_ptr<void>(base, [](void* q) { cudaFree(q); });
        table->count = count;
        table->bytes = total;
        table->index = reinterpret_cast<int*>(base);
        table->cell = reinterpret_cast<int*>(base + 4ull * count);
        table->key = reinterpret_cast<std::uint64_t*>(base + 8ull * count);
        table_scatter<<<blocks, 256, 0, stream>>>(flat, idx_a.p, last.p, where.p, n, table->index, table->cell, table->key);
        check(cudaGetLastError());
        d.queue.sync();
        return table;
    }

    std::shared_ptr<Gpu> gpu_worker(const Gpu& other) {
        return gpu_worker(other.scene);
    }

    std::size_t gpu_scene_bytes(const Gpu& d) {
        return d.scene->flat.capacity * sizeof(Flat) + d.scene->adj.capacity * 4;
    }

    std::size_t gpu_bytes(const Gpu& d) {
        return d.setups.capacity * sizeof(Setup) + d.parent.capacity * 4 + d.keys.capacity * 8 + d.sorted.capacity * 8 +
               d.scratch.capacity + d.hits.capacity * sizeof(PencilHit) + d.cells.capacity * sizeof(PencilCell) +
               (d.counts.capacity + d.firsts.capacity + d.band_flags.capacity) * 4 + d.active.capacity +
               d.totals.capacity * sizeof(Totals);
    }

    namespace {
        // BOLT_LAMP_DEVICE_DETAIL=1: the laps of a view (the stream is waited for at each, so only a diagnostic run is timed with it).
        struct Laps {
            bool on = std::getenv("BOLT_LAMP_DEVICE_DETAIL") != nullptr;
            std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
            double project = 0, sort = 0, raster = 0, host = 0, resident = 0;
            void lap(double& into, const MapStream& q) {
                if (!on) {
                    return;
                }
                q.sync();
                const auto now = std::chrono::steady_clock::now();
                into += std::chrono::duration<double, std::milli>(now - t).count();
                t = now;
            }
        };
    }  // namespace

    bool gpu_view(Gpu& d, const View& view, const std::vector<char>& active, Real round, bool keep_resident, bool host_hits,
                  bool host_cells, std::size_t budget, PencilHit* hits_out, int* component, ViewOut* out, std::string* why) {
        const int n = d.scene->triangles, pixels = view.width * view.height;
        auto stream = d.queue.stream;
        // The dense scratch of the view (hit and cell records) is bounded by the budget before anything is made.
        const std::size_t dense_bytes = std::size_t(pixels) * (sizeof(PencilHit) + sizeof(PencilCell));
        if (dense_bytes > budget / 2) {
            *why = "a view's dense records (" + std::to_string(dense_bytes >> 20) + " MB) exceed half the budget";
            return false;
        }
        Laps laps;
        const bool reuse = d.perspective && view.kind == PencilKind::PERSPECTIVE && d.origin.x == view.origin.x &&
                           d.origin.y == view.origin.y && d.origin.z == view.origin.z;
        d.perspective = false;
        d.active.upload(active.data(), active.size());
        d.hits.reserve(pixels);
        d.cells.reserve(pixels);
        Totals total{};
        const int blocks = (n + 127) / 128;
        for (;;) {
            check(cudaMemsetAsync(d.totals.p, 0, sizeof(Totals), stream));
            project<<<blocks, 128, 0, stream>>>(view, d.scene->flat.p, n, d.active.p, d.setups.p, d.parent.p, d.totals.p,
                                                d.keys.p, d.keys.capacity, round, reuse);
            check(cudaGetLastError());
            d.totals.download(&total, 1);
            d.queue.sync();
            if (total.pairs * 16 > budget) {
                *why = std::to_string(total.pairs) + " pairs of triangle and tile exceed the budget";
                return false;
            }
            if (total.pairs <= d.keys.capacity)
                break;
            d.keys.reserve(total.pairs);
        }
        if (!reuse) {
            join<<<blocks, 128, 0, stream>>>(d.setups.p, d.scene->adj.p, n, d.parent.p);
            check(cudaGetLastError());
            labels<<<blocks, 128, 0, stream>>>(d.setups.p, d.parent.p, n, d.totals.p);
            check(cudaGetLastError());
        }
        laps.lap(laps.project, d.queue);
        const int m = int(total.pairs);
        if (m) {
            std::size_t bytes = 0;
            d.sorted.reserve(m);
            check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, d.keys.p, d.sorted.p, m, 0, 64, stream));
            d.scratch.reserve(bytes);
            check(cub::DeviceRadixSort::SortKeys(d.scratch.p, bytes, d.keys.p, d.sorted.p, m, 0, 64, stream));
        }
        laps.lap(laps.sort, d.queue);
        const int tiles = ((view.width + W - 1) / W) * ((view.height + H - 1) / H);
        // A tile whose bin holds this many triangles is made by a warp a point (the triangles' tests of the bin are made 32 at a time, the
        // planes and surfaces of the point taken in the order of the sort): BOLT_LAMP_DEVICE_DENSE, default 512.
        static const int dense = [] {
            const char* value = std::getenv("BOLT_LAMP_DEVICE_DENSE");
            return value ? std::atoi(value) : 512;
        }();
        raster<false>
            <<<(tiles + 3) / 4, 128, 0, stream>>>(view, d.setups.p, d.sorted.p, m, round, d.cells.p, d.hits.p, d.totals.p, dense);
        check(cudaGetLastError());
        if (m >= dense) {
            raster<true>
                <<<tiles * 8, 128, 0, stream>>>(view, d.setups.p, d.sorted.p, m, round, d.cells.p, d.hits.p, d.totals.p, dense);
            check(cudaGetLastError());
        }
        laps.lap(laps.raster, d.queue);
        // The host copy: every hit, and the bands of cells that hold anything.
        const int bands = (view.height + PENCIL_BAND_ROWS - 1) / PENCIL_BAND_ROWS;
        std::vector<int> flags(bands, 0);
        if (host_cells) {
            d.band_flags.reserve(bands);
            check(cudaMemsetAsync(d.band_flags.p, 0, bands * sizeof(int), stream));
            flag_bands<<<(pixels + 255) / 256, 256, 0, stream>>>(d.cells.p, view.width, pixels, d.band_flags.p);
            check(cudaGetLastError());
            d.band_flags.download(flags.data(), bands);
        }
        if (host_hits) {
            d.hits.download(hits_out, pixels);
            d.parent.download(component, n);
        }
        d.totals.download(&total, 1);
        // The container's layout, on the card.
        int plane_total = 0, group_total = 0;
        if (keep_resident) {
            d.counts.reserve(2 * std::size_t(pixels + 1));
            d.firsts.reserve(2 * std::size_t(pixels + 1));
            int* planes = d.counts.p;
            int* groups = d.counts.p + pixels + 1;
            count_lists<<<(pixels + 256) / 256, 256, 0, stream>>>(d.cells.p, pixels, planes, groups);
            check(cudaGetLastError());
            std::size_t bytes = 0;
            check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, planes, d.firsts.p, pixels + 1, stream));
            d.scratch.reserve(bytes);
            check(cub::DeviceScan::ExclusiveSum(d.scratch.p, bytes, planes, d.firsts.p, pixels + 1, stream));
            check(cub::DeviceScan::ExclusiveSum(d.scratch.p, bytes, groups, d.firsts.p + pixels + 1, pixels + 1, stream));
            int totals2[2];
            check(cudaMemcpyAsync(&totals2[0], d.firsts.p + pixels, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(&totals2[1], d.firsts.p + 2 * pixels + 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
            d.queue.sync();
            plane_total = totals2[0];
            group_total = totals2[1];
        } else {
            d.queue.sync();
        }
        // Host bands, straight from the card into memory nobody has initialised (the records are fully written by the copy).
        out->bands.assign(bands, nullptr);
        for (int b = 0; b < bands; ++b) {
            if (!flags[b]) {
                continue;
            }
            const int rows = std::min(PENCIL_BAND_ROWS, view.height - b * PENCIL_BAND_ROWS);
            const std::size_t count = std::size_t(rows) * view.width;
            auto* raw = static_cast<PencilCell*>(::operator new(count * sizeof(PencilCell)));
            out->bands[b] = std::shared_ptr<PencilCell[]>(raw, [](PencilCell* q) { ::operator delete(q); });
            check(cudaMemcpyAsync(raw, d.cells.p + std::size_t(b) * PENCIL_BAND_ROWS * view.width, count * sizeof(PencilCell),
                                  cudaMemcpyDeviceToHost, stream));
        }
        laps.lap(laps.host, d.queue);
        if (keep_resident) {
            ViewResident& r = out->resident;
            r.points = pixels;
            r.planes = plane_total;
            r.groups = group_total;
            // One allocation holds the arrays, each at an 8-byte boundary.
            std::size_t at = 0;
            const auto take = [&at](std::size_t bytes) {
                const std::size_t start = at;
                at += (bytes + 7) & ~std::size_t(7);
                return start;
            };
            const std::size_t o_component = take(4ull * n);
            const std::size_t o_hit_cell = take(4ull * pixels), o_hit_i = take(12ull * pixels), o_hit_key = take(8ull * pixels),
                              o_hit_f = take(28ull * pixels), o_cell_i = take(20ull * pixels),
                              o_plane_first = take(4ull * (pixels + 1)), o_group_first = take(4ull * (pixels + 1)),
                              o_plane_f = take(20ull * plane_total), o_plane_i = take(8ull * plane_total),
                              o_group_f = take(8ull * group_total), o_group_i = take(12ull * group_total);
            // From the device's memory pool, in the worker's stream, so that no allocation waits for the other workers' kernels.
            char* base = nullptr;
            cudaMemPool_t pool = d.queue.pools != 0 ? resident_pool() : nullptr;
            bool pooled = pool != nullptr;
            if (pooled && cudaMallocFromPoolAsync(reinterpret_cast<void**>(&base), std::max<std::size_t>(at, 8), pool, stream) !=
                              cudaSuccess) {
                cudaGetLastError();
                pooled = false;
            }
            if (!pooled) {
                check(cudaMalloc(reinterpret_cast<void**>(&base), std::max<std::size_t>(at, 8)));
            }
            r.memory = std::shared_ptr<void>(base, [pooled](void* q) {
                if (pooled) {
                    cudaFreeAsync(q, cudaStreamPerThread);
                } else {
                    cudaFree(q);
                }
            });
            r.bytes = at;
            d.resident_bytes += at;
            r.component = reinterpret_cast<int*>(base + o_component);
            r.triangles = n;
            check(cudaMemcpyAsync(r.component, d.parent.p, 4ull * n, cudaMemcpyDeviceToDevice, stream));
            r.hit_cell = reinterpret_cast<int*>(base + o_hit_cell);
            r.hit_i = reinterpret_cast<int*>(base + o_hit_i);
            r.hit_key = reinterpret_cast<std::uint64_t*>(base + o_hit_key);
            r.hit_f = reinterpret_cast<float*>(base + o_hit_f);
            r.cell_i = reinterpret_cast<int*>(base + o_cell_i);
            r.plane_first = reinterpret_cast<int*>(base + o_plane_first);
            r.group_first = reinterpret_cast<int*>(base + o_group_first);
            r.plane_f = reinterpret_cast<float*>(base + o_plane_f);
            r.plane_i = reinterpret_cast<int*>(base + o_plane_i);
            r.group_f = reinterpret_cast<float*>(base + o_group_f);
            r.group_i = reinterpret_cast<int*>(base + o_group_i);
            check(cudaMemcpyAsync(r.plane_first, d.firsts.p, 4ull * (pixels + 1), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(r.group_first, d.firsts.p + pixels + 1, 4ull * (pixels + 1), cudaMemcpyDeviceToDevice, stream));
            const Arrays a{r.hit_cell,    r.hit_i,   r.hit_key, r.hit_f,   r.cell_i, r.plane_first,
                           r.group_first, r.plane_i, r.group_i, r.plane_f, r.group_f};
            gather<<<(pixels + 255) / 256, 256, 0, stream>>>(d.cells.p, d.hits.p, pixels, a);
            check(cudaGetLastError());
        }
        d.queue.sync();
        laps.lap(laps.resident, d.queue);
        if (laps.on) {
            std::printf(
                "LAMP_DEVICE_VIEW points=%d triangles=%d pairs=%d project_ms=%.3f sort_ms=%.3f raster_ms=%.3f host_copy_ms=%.3f "
                "resident_ms=%.3f planes=%d groups=%d\n",
                pixels, n, m, laps.project, laps.sort, laps.raster, laps.host, laps.resident, plane_total, group_total);
        }
        d.perspective = view.kind == PencilKind::PERSPECTIVE;
        d.origin = view.origin;
        if (!reuse)
            d.components = total.components;
        out->components = long(d.components);
        out->submitted = long(total.submitted);
        out->aside = long(total.aside);
        out->tested = long(total.tested);
        out->covered = long(total.covered);
        return true;
    }

}  // namespace bolt::lamp_device
