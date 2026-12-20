// The device programs of table_rays.hpp. Divide: a thread a node of the queue (table_divide.cuh), those past the last
// idle. Land: a thread a node, its rays one after another, each from a point of the piece along a direction of the
// node; what it lands on is added to the batch's sums.
#include <optix.h>

#include "table_divide.cuh"
#include "table_rays.hpp"

using bolt::Real;
using namespace bolt::device_table;

extern "C" {
__constant__ RayParams params;
}

namespace {

    __device__ __forceinline__ unsigned long long mixed(unsigned long long k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        return k ^ (k >> 33);
    }
    constexpr unsigned long long EMPTY = ~0ULL;
    // The places looked at before the hash table counts as full.
    constexpr int PROBES = 128;

    // Adds the five values of (column, entry).
    __device__ void add_entry(const Batch& b, int column, int entry, const Real* v) {
        const unsigned long long key = static_cast<unsigned long long>(column) << 32 | static_cast<unsigned int>(entry);
        unsigned int at = static_cast<unsigned int>(mixed(key)) & b.slot_mask;
        for (int i = 0; i < PROBES; ++i, at = (at + 1) & b.slot_mask) {
            Slot& slot = b.slots[at];
            unsigned long long held = *const_cast<volatile unsigned long long*>(&slot.key);
            if (held == EMPTY) {
                held = atomicCAS(&slot.key, EMPTY, key);
                if (held == EMPTY) {
                    atomicAdd(&b.count->used, 1);
                    held = key;
                }
            }
            if (held == key) {
                for (int k = 0; k < 5; ++k) {
                    atomicAdd(&slot.v[k], v[k]);
                }
                return;
            }
        }
        atomicOr(&b.count->full, FULL_SLOTS);
    }

    // The first four dimensions of Sobol's sequence, each scrambled (Owen's scrambling by a hash, Laine and Karras).
    struct Directions {
        unsigned int v[4][32];
    };
    constexpr Directions sobol() {
        Directions d{};
        constexpr int degree[4] = {0, 1, 2, 3};
        constexpr unsigned int inner[4] = {0, 0, 1, 1}, m[4][3] = {{1, 1, 1}, {1, 0, 0}, {1, 3, 0}, {1, 3, 1}};
        for (int i = 0; i < 32; ++i) {
            d.v[0][i] = 1U << (31 - i);
        }
        for (int k = 1; k < 4; ++k) {
            const int s = degree[k];
            for (int i = 0; i < 32; ++i) {
                if (i < s) {
                    d.v[k][i] = m[k][i] << (31 - i);
                    continue;
                }
                d.v[k][i] = d.v[k][i - s] ^ (d.v[k][i - s] >> s);
                for (int j = 1; j < s; ++j) {
                    d.v[k][i] ^= ((inner[k] >> (s - 1 - j)) & 1U) * d.v[k][i - j];
                }
            }
        }
        return d;
    }
    __constant__ constexpr Directions SOBOL = sobol();

    __device__ __forceinline__ Real scrambled(unsigned int x, unsigned int seed) {
        x = __brev(x);
        x += seed;
        x ^= x * 0x6c50b47cU;
        x ^= x * 0xb82f1e52U;
        x ^= x * 0xc7afe638U;
        x ^= x * 0x8d22f6e6U;
        x = __brev(x);
        // The largest float below 1 at most.
        return static_cast<Real>(x >> 8) * Real(0x1p-24);
    }
    __device__ __forceinline__ unsigned int hashed(unsigned int a, unsigned int b) {
        return static_cast<unsigned int>(mixed(static_cast<unsigned long long>(a) << 32 | b));
    }

    // The point of the piece at (u, v) of the unit square, uniform by area: a triangle of its polygons' fans by u.
    __device__ V2 on_piece(const TableScene& sc, const Piece& piece, Real u, Real v) {
        Real left = u * piece.polygon_area;
        V2 a{0, 0}, b{0, 0}, c{0, 0};
        Real size = 1;
        for (int p = piece.polygon; p < piece.polygon + piece.polygons; ++p) {
            const Loop& loop = sc.polygons[p];
            if (p + 1 < piece.polygon + piece.polygons && left >= loop.area) {
                left -= loop.area;
                continue;
            }
            const V2* at = sc.vertices + loop.vertex;
            for (int k = 1; k + 1 < loop.vertices; ++k) {
                a = at[0];
                b = at[k];
                c = at[k + 1];
                size = Real(0.5f) * magnitude(cross(b - a, c - a));
                if (left < size) {
                    break;
                }
                left -= k + 2 < loop.vertices ? size : 0;
            }
            break;
        }
        const Real s = sqrtf(least(size > 0 ? left / size : Real(0), 1));
        return a + s * (b - a) + (s * v) * (c - b);
    }

    // What the line from o along d meets first: a piece, ~ a face or NOTHING; how far, the hit object says.
    __device__ __forceinline__ int traced(V3 o, V3 d) {
        optixTraverse(params.surfaces, make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z), Real(0), INFINITY,
                      Real(0), OptixVisibilityMask(255),
                      OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0, 1, 0);
        return optixHitObjectIsHit() ? params.surface[optixHitObjectGetPrimitiveIndex()] : NOTHING;
    }

}  // namespace

extern "C" __global__ void __raygen__divide() {
    const Batch& b = params.batch;
    const int i = b.count->from + static_cast<int>(optixGetLaunchIndex().x);
    if (i < b.count->to) {
        divide(params.scene, b, node_at(b, i), traced);
    }
}

extern "C" __global__ void __raygen__land() {
    const TableScene& sc = params.scene;
    const Batch& b = params.batch;
    const Leaf leaf = b.leaves[optixGetLaunchIndex().x];
    const int col = leaf.node.column;
    const Piece& piece = sc.pieces[sc.senders[sc.columns[col].sender].piece];
    const Face& own = sc.faces[piece.face];
    const int K = sc.regions[own.region].K, q = sc.columns[col].square;
    const V2 centre{(q % K + Real(0.5f)) / K, (q / K + Real(0.5f)) / K};
    Rect rects[2];
    const int parts =
        RectMeasure(leaf.node.x0, leaf.node.x1, leaf.node.y0, leaf.node.y1).part(leaf.node.lo, leaf.node.hi, rects);
    const Real w = leaf.weight / static_cast<Real>(params.node_rays);
    const int meets = sc.meet_first[col], count = sc.meet_first[col + 1] - meets;
    Real* classes = b.classes + 4 * (static_cast<std::size_t>(meets - sc.meet_first[b.column]) + (col - b.column));
    const unsigned int seed =
        hashed(hashed(col, __float_as_uint(leaf.node.x0)), __float_as_uint(leaf.node.y0 + 2 * leaf.node.hi));
    const unsigned int seeds[4] = {hashed(seed, 1), hashed(seed, 2), hashed(seed, 3), hashed(seed, 4)};
    // What the node adds to its column besides the entries: the sunk and the lost share, each with its moments.
    Real sums[2][5] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
    Real landed = 0, depth = 0;
    unsigned int x[4] = {0, 0, 0, 0};
    for (int i = 0; i < params.node_rays; ++i) {
        // The sequence in Gray's order: a point from the one before by one direction number a dimension.
        Real u[4];
        for (int k = 0; k < 4; ++k) {
            u[k] = scrambled(x[k], seeds[k]);
        }
        const int next = __ffs(~i) - 1;
        for (int k = 0; k < 4; ++k) {
            x[k] ^= SOBOL.v[k][next];
        }
        const V2 from = on_piece(sc, piece, u[0], u[1]);
        const bool second = parts == 2 && u[2] >= rects[0].share;
        const Rect& r = rects[second ? 1 : 0];
        const Real along = parts == 2 ? least(1, (second ? u[2] - rects[0].share : u[2]) / r.share) : u[2];
        const V2 square{r.x0 + (r.x1 - r.x0) * along, r.y0 + (r.y1 - r.y0) * u[3]};
        const V3 o = point(own, from), d = direction_out(own, square);
        const V2 offset = from - piece.centroid, turn = square - centre;
        const V2 side = from - piece.median;
        const int quarter = (side.x > 0 ? 1 : 0) + (side.y > 0 ? 2 : 0);
        const int in = traced(o, d);
        if (in == NOTHING) {
            atomicAdd(classes + 4 * count + quarter, w);
            sums[0][0] += w;
            sums[0][1] += w * offset.x;
            sums[0][2] += w * offset.y;
            sums[0][3] += w * turn.x;
            sums[0][4] += w * turn.y;
            continue;
        }
        const int fi = face_of(sc, in);
        const Face& f = sc.faces[fi];
        landed += w;
        depth += w * optixHitObjectGetRayTmax();
        // The face's place in the column's list.
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (sc.meet_face[meets + mid] < fi) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < count && sc.meet_face[meets + lo] == fi) {
            atomicAdd(classes + 4 * lo + quarter, w);
        }
        if (in < 0) {
            sums[1][0] += w;
            sums[1][1] += w * offset.x;
            sums[1][2] += w * offset.y;
            sums[1][3] += w * turn.x;
            sums[1][4] += w * turn.y;
            continue;
        }
        const int Kr = sc.regions[f.region].K;
        const V2 on = disc_to_square({dot(d, f.t1), dot(d, f.t2)});
        const Real v[5] = {w, w * offset.x, w * offset.y, w * turn.x, w * turn.y};
        add_entry(b, col, sc.pieces[in].entry + interval_of(on.x, Kr) + Kr * interval_of(on.y, Kr), v);
    }
    ColumnSums& to = b.sums[col - b.column];
    for (int k = 0; k < 2; ++k) {
        if (sums[k][0] > 0) {
            atomicAdd(k == 0 ? &to.sink : &to.lost, sums[k][0]);
            Real* m = k == 0 ? to.sink_moment : to.lost_moment;
            for (int j = 0; j < 4; ++j) {
                atomicAdd(m + j, sums[k][j + 1]);
            }
        }
    }
    if (landed > 0) {
        atomicAdd(&to.landed, landed);
        atomicAdd(&to.depth, depth);
    }
}
