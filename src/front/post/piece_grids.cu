// The entry pieces' geometry on the device: ray_share.cpp's piece_medians, quarter_area, SubCells (the medians and
// the quarters' shares), quantile and SubCells::grid (the cuts at the quantiles i / side and the cells' measures), for
// the start grids before the post and the pooled grids at the grids' sync. One warp a piece: the area of the piece's
// part in a box is the sum over its polygons' edges of the integral of (clamp(x, x0, x1) - x0) dy along the edge's
// part in the band of y (Green's theorem, the polygons counter-clockwise), the edges shared among the lanes; the
// bisections run in step on the warp. On the pieces' polygons the walk holds (walk_arrays.hpp, Cell: entry_pieces,
// polygon_start, vertices).
#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>

#include <cmath>

#include "post_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;
        constexpr int WARP = 32;
        // The warps of a block of the pieces' kernels, and the edges a warp keeps in shared memory (a piece with
        // more reads its edges from its cell's arrays at each use).
        constexpr int WARPS = 4;
        constexpr int EDGE_ROOM = 192;
        constexpr unsigned int ALL = 0xffffffffU;

        __device__ __forceinline__ Real real_min(Real a, Real b) {
            return b < a ? b : a;
        }
        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }

        // The warp's sum, the same on every lane (lane 0's).
        __device__ __forceinline__ Real warp_sum(Real v) {
            for (int d = WARP / 2; d > 0; d /= 2) {
                v += __shfl_down_sync(ALL, v, d);
            }
            return __shfl_sync(ALL, v, 0);
        }
        __device__ __forceinline__ Real warp_min(Real v) {
            for (int d = WARP / 2; d > 0; d /= 2) {
                v = real_min(v, __shfl_xor_sync(ALL, v, d));
            }
            return v;
        }
        __device__ __forceinline__ Real warp_max(Real v) {
            for (int d = WARP / 2; d > 0; d /= 2) {
                v = real_max(v, __shfl_xor_sync(ALL, v, d));
            }
            return v;
        }

        // An edge of a polygon, from a vertex to the next, and the polygon's bounds, less the piece's centre.
        struct Edge {
            V2 a, b, lo, hi;
        };

        // The integral of (clamp(x, lo.x, hi.x) - lo.x) dy along the edge's part where lo.y <= y <= hi.y.
        __device__ Real edge_box(const Edge& e, V2 lo, V2 hi) {
            // A polygon off the box adds nothing (skipped whole, its rounding left out).
            if (e.hi.x <= lo.x || e.lo.x >= hi.x || e.hi.y <= lo.y || e.lo.y >= hi.y) {
                return 0.0f;
            }
            const Real dy = e.b.y - e.a.y;
            if (dy == Real(0.0f)) {
                return 0.0f;
            }
            const Real dx = e.b.x - e.a.x;
            const Real u0 = (lo.y - e.a.y) / dy, u1 = (hi.y - e.a.y) / dy;
            const Real ta = real_max(Real(0.0f), real_min(u0, u1)), tb = real_min(Real(1.0f), real_max(u0, u1));
            if (!(ta < tb)) {
                return 0.0f;
            }
            // The places where x crosses lo.x and hi.x, inside (ta, tb), in order.
            Real c0 = tb, c1 = tb;
            if (dx != Real(0.0f)) {
                const Real w0 = (lo.x - e.a.x) / dx, w1 = (hi.x - e.a.x) / dx;
                const Real v0 = real_min(w0, w1), v1 = real_max(w0, w1);
                c0 = v0 > ta && v0 < tb ? v0 : tb;
                c1 = v1 > ta && v1 < tb ? v1 : tb;
                if (c1 < c0) {
                    const Real t = c0;
                    c0 = c1;
                    c1 = t;
                }
            }
            const auto g = [&](Real t) { return real_min(real_max(e.a.x + t * dx, lo.x), hi.x) - lo.x; };
            const Real ga = g(ta), g0 = g(c0), g1 = g(c1), gb = g(tb);
            return Real(0.5f) * dy * ((ga + g0) * (c0 - ta) + (g0 + g1) * (c1 - c0) + (g1 + gb) * (tb - c1));
        }

        // A piece on a warp: its cell's vertices from v0, its polygons from `first`, `count` of them, its edges
        // (one a vertex), its bounds and centre; its edges in `room` when they fit.
        struct Piece {
            const Cell* cell;
            int v0, edges, first, count;
            V2 lo, hi, o;
            const Edge* room;

            // The edge of the vertex v0 + j.
            __device__ Edge read(int j) const {
                const int v = v0 + j;
                int l = first, h = first + count;
                while (h - l > 1) {
                    const int m = (l + h) / 2;
                    (cell->polygon_start[m] <= v ? l : h) = m;
                }
                const int p0 = cell->polygon_start[l], p1 = cell->polygon_start[l + 1];
                const int next = v + 1 < p1 ? v + 1 : p0;
                const V2 a = cell->vertices[v], b = cell->vertices[next];
                V2 pl = a, ph = a;
                for (int i = p0; i < p1; ++i) {
                    const V2 w = cell->vertices[i];
                    pl = {real_min(pl.x, w.x), real_min(pl.y, w.y)};
                    ph = {real_max(ph.x, w.x), real_max(ph.y, w.y)};
                }
                Edge e;
                e.a = {a.x - o.x, a.y - o.y};
                e.b = {b.x - o.x, b.y - o.y};
                e.lo = {pl.x - o.x, pl.y - o.y};
                e.hi = {ph.x - o.x, ph.y - o.y};
                return e;
            }
            __device__ Edge edge(int j) const { return edges <= EDGE_ROOM ? room[j] : read(j); }

            // The area of the piece's part in the box [lo, hi] (absolute), on every lane.
            __device__ Real box(V2 bl, V2 bh) const {
                const V2 l{bl.x - o.x, bl.y - o.y}, h{bh.x - o.x, bh.y - o.y};
                Real s = 0.0f;
                for (int j = static_cast<int>(threadIdx.x % WARP); j < edges; j += WARP) {
                    s += edge_box(edge(j), l, h);
                }
                return warp_sum(s);
            }

            // The area of the piece's part where the coordinate `axis` is at most x (area_below).
            __device__ Real below(int axis, Real x) const {
                return box(lo, {axis == 0 ? x : hi.x, axis == 0 ? hi.y : x});
            }

            // quantile: the coordinate below which `fraction` of the area lies along `axis`, by bisection until the
            // interval no longer shrinks.
            __device__ Real quantile(int axis, Real fraction, Real total) const {
                Real l = axis == 0 ? lo.x : lo.y, h = axis == 0 ? hi.x : hi.y;
                const Real half = fraction * total;
                Real mid = Real(0.5f) * (l + h);
                while (mid > l && mid < h) {
                    if (below(axis, mid) < half) {
                        l = mid;
                    } else {
                        h = mid;
                    }
                    mid = Real(0.5f) * (l + h);
                }
                return mid;
            }
        };

        // The run-wide piece `piece` on the warp, its edges in `room` (EDGE_ROOM) when they fit.
        __device__ Piece take_piece(const Post& p, int piece, Edge* room) {
            const PostPiece& d = p.pieces[piece];
            const Cell* cell = p.cells + d.cell;
            const EntryPiece& e = cell->entry_pieces[piece - p.post_cells[d.cell].piece_first];
            Piece s;
            s.cell = cell;
            s.first = e.polygon_first;
            s.count = e.polygon_count;
            s.v0 = cell->polygon_start[s.first];
            s.edges = cell->polygon_start[s.first + s.count] - s.v0;
            s.room = room;
            const int lane = static_cast<int>(threadIdx.x % WARP);
            const V2 v = s.edges > 0 ? cell->vertices[s.v0] : V2{0.0f, 0.0f};
            V2 lo = v, hi = v;
            for (int j = lane; j < s.edges; j += WARP) {
                const V2 w = cell->vertices[s.v0 + j];
                lo = {real_min(lo.x, w.x), real_min(lo.y, w.y)};
                hi = {real_max(hi.x, w.x), real_max(hi.y, w.y)};
            }
            s.lo = {warp_min(lo.x), warp_min(lo.y)};
            s.hi = {warp_max(hi.x), warp_max(hi.y)};
            s.o = {Real(0.5f) * (s.lo.x + s.hi.x), Real(0.5f) * (s.lo.y + s.hi.y)};
            if (s.edges <= EDGE_ROOM) {
                for (int j = lane; j < s.edges; j += WARP) {
                    room[j] = s.read(j);
                }
                __syncwarp();
            }
            return s;
        }

        // The cuts of a grid of `side` cells a side (side - 1 in s, then side - 1 in t) into `cut` (lane 0 writes).
        __device__ void grid_cuts(const Piece& s, int side, Real total, Real* cut) {
            for (int k = 0; k < 2 * (side - 1); ++k) {
                const int axis = k / (side - 1), i = k % (side - 1) + 1;
                const Real c = s.quantile(axis, static_cast<Real>(i) / static_cast<Real>(side), total);
                if (threadIdx.x % WARP == 0) {
                    cut[k] = c;
                }
            }
        }

        // SubCells: a piece's medians and its four quarters' shares; and its start grid's cuts.
        __global__ void __launch_bounds__(WARPS* WARP) piece_shapes(Post p, PostPiece* pieces, Real* cuts) {
            __shared__ Edge rooms[WARPS][EDGE_ROOM];
            const int w = static_cast<int>(threadIdx.x / WARP);
            const int q = static_cast<int>(blockIdx.x) * WARPS + w;
            if (q >= p.piece_count) {
                return;
            }
            const Piece s = take_piece(p, q, rooms[w]);
            const Real total = s.box(s.lo, s.hi);
            const V2 m{s.quantile(0, 0.5f, total), s.quantile(1, 0.5f, total)};
            Real share[4];
            Real sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const bool upper_s = (k & 1) != 0, upper_t = (k & 2) != 0;
                share[k] = s.box({upper_s ? m.x : s.lo.x, upper_t ? m.y : s.lo.y},
                                 {upper_s ? s.hi.x : m.x, upper_t ? s.hi.y : m.y});
                sum += share[k];
            }
            const PostPiece& d = p.pieces[q];
            if (d.start_side > 1) {
                grid_cuts(s, d.start_side, total, cuts + d.start_cut);
            }
            if (threadIdx.x % WARP == 0) {
                PostPiece& out = pieces[q];
                out.median = m;
                for (int k = 0; k < 4; ++k) {
                    out.quarter[k] = sum > 0.0f ? share[k] / sum : 0.25f;
                }
            }
        }

        // A pooled grid's numbers of cuts and cells (none without a side).
        __global__ void pooled_sizes(Post p, long long* cuts, long long* cells) {
            const int key = blockIdx.x * blockDim.x + threadIdx.x;
            if (key > p.pooled_count) {
                return;
            }
            const int side = key < p.pooled_count ? p.side[key] : 0;
            cuts[key] = side > 0 ? 2 * (side - 1) : 0;
            cells[key] = side > 0 ? static_cast<long long>(side) * side : 0;
        }

        // Whether the pooled grids' cuts or cells outgrow the room set aside for them.
        __global__ void grid_totals(Post p) {
            const long long n = p.pooled_count;
            *p.outgrown = p.cut_first[n] > p.grid_room || p.bin_first[n] > p.grid_room ? 1 : 0;
        }

        // SubCells::grid for a piece's pooled keys (one a slot): each side once, its cuts and its cells' shares of
        // the piece, given to every slot of that side.
        __global__ void __launch_bounds__(WARPS* WARP) pooled_grids(Post p) {
            __shared__ Edge rooms[WARPS][EDGE_ROOM];
            const int w = static_cast<int>(threadIdx.x / WARP);
            const int q = static_cast<int>(blockIdx.x) * WARPS + w;
            if (q >= p.piece_count || *p.outgrown) {
                return;
            }
            const PostCell& pc = p.post_cells[p.pieces[q].cell];
            const int slots = pc.slots;
            const long long key0 = pc.pooled_first + static_cast<long long>(q - pc.piece_first) * slots;
            const int lane = static_cast<int>(threadIdx.x % WARP);
            bool taken = false;
            Piece s;
            Real total = 0.0f;
            for (int j = 0; j < slots; ++j) {
                const int side = p.side[key0 + j];
                bool seen = side < 1;
                for (int i = 0; i < j && !seen; ++i) {
                    seen = p.side[key0 + i] == side;
                }
                if (seen) {
                    continue;
                }
                if (!taken) {
                    s = take_piece(p, q, rooms[w]);
                    total = s.box(s.lo, s.hi);
                    taken = true;
                }
                Real* cut = p.cuts + p.cut_first[key0 + j];
                Real* measure = p.measure + p.bin_first[key0 + j];
                grid_cuts(s, side, total, cut);
                __syncwarp();
                Real sum = 0.0f;
                for (int ti = 0; ti < side; ++ti) {
                    const Real y0 = ti > 0 ? cut[side - 1 + ti - 1] : s.lo.y,
                               y1 = ti + 1 < side ? cut[side - 1 + ti] : s.hi.y;
                    for (int si = 0; si < side; ++si) {
                        const Real x0 = si > 0 ? cut[si - 1] : s.lo.x, x1 = si + 1 < side ? cut[si] : s.hi.x;
                        const Real a = s.box({x0, y0}, {x1, y1});
                        if (lane == 0) {
                            measure[si + side * ti] = a;
                        }
                        sum += a;
                    }
                }
                __syncwarp();
                const int cells = side * side;
                for (int c = lane; c < cells; c += WARP) {
                    measure[c] = sum > 0.0f ? measure[c] / sum : 1.0f / static_cast<Real>(cells);
                }
                __syncwarp();
                // The later slots of the same side.
                for (int k = j + 1; k < slots; ++k) {
                    if (p.side[key0 + k] != side) {
                        continue;
                    }
                    Real* to_cut = p.cuts + p.cut_first[key0 + k];
                    Real* to_measure = p.measure + p.bin_first[key0 + k];
                    for (int c = lane; c < 2 * (side - 1); c += WARP) {
                        to_cut[c] = cut[c];
                    }
                    for (int c = lane; c < cells; c += WARP) {
                        to_measure[c] = measure[c];
                    }
                }
            }
        }

        unsigned int blocks_of(long long n) {
            return static_cast<unsigned int>((n + THREADS - 1) / THREADS);
        }
        unsigned int warp_blocks(int n) {
            return static_cast<unsigned int>((n + WARPS - 1) / WARPS);
        }

    }  // namespace

    void post_pieces(const Post& post, PostPiece* pieces, Real* cuts, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.piece_count > 0) {
            piece_shapes<<<warp_blocks(post.piece_count), WARPS * WARP, 0, s>>>(post, pieces, cuts);
        }
    }

    std::size_t pooled_scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<long long*>(nullptr),
                                      static_cast<long long*>(nullptr), count + 1);
        return (bytes + 255) / 256 * 256 + (2 * (static_cast<std::size_t>(count) + 1) + 1) * sizeof(long long);
    }

    void post_grid_places(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const std::size_t n = static_cast<std::size_t>(post.pooled_count) + 1;
        // The counts past the scans' room, on a long long's boundary.
        const std::size_t room = (scratch_bytes - 2 * n * sizeof(long long)) / sizeof(long long) * sizeof(long long);
        long long* cuts = reinterpret_cast<long long*>(static_cast<char*>(scratch) + room);
        long long* cells = cuts + n;
        pooled_sizes<<<blocks_of(static_cast<long long>(n)), THREADS, 0, s>>>(post, cuts, cells);
        std::size_t temp = room;
        cub::DeviceScan::ExclusiveSum(scratch, temp, cuts, post.cut_first, static_cast<int>(n), s);
        temp = room;
        cub::DeviceScan::ExclusiveSum(scratch, temp, cells, post.bin_first, static_cast<int>(n), s);
        grid_totals<<<1, 1, 0, s>>>(post);
    }

    void post_grids(const Post& post, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.pooled_count > 0 && post.piece_count > 0) {
            pooled_grids<<<warp_blocks(post.piece_count), WARPS * WARP, 0, s>>>(post);
        }
    }

}  // namespace bolt::device_walk
