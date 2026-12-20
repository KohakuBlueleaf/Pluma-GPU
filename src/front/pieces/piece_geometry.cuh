// The geometry the pieces' kernels share (private to frontend/triangles/optix): a face's coordinates, polygons clipped
// by polygons, numbers as sortable bits.
#pragma once
#include "../polygon_clip.cuh"
#include "piece_arrays.hpp"

namespace bolt::device_pieces {

    namespace {

        using namespace device_table;

        __device__ __forceinline__ V2 coords(const PlaneFace& f, V3 x) {
            const V3 r = x - f.origin;
            return {dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev)};
        }
        __device__ __forceinline__ V3 point(const PlaneFace& f, V2 st) {
            return f.origin + st.x * f.eu + st.y * f.ev;
        }
        // A number's bits turned so that unsigned order is the numbers' order.
        __device__ __forceinline__ unsigned ordered(Real v) {
            const unsigned bits = __float_as_uint(v);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }
        __device__ __forceinline__ bool overlap(V2 alo, V2 ahi, V2 blo, V2 bhi) {
            return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y;
        }
        __device__ __forceinline__ void refuse(const PieceArrays& a, int why) {
            atomicOr(&a.count->full, why);
        }
        __device__ void turned(V2* p, int n) {
            for (int i = 0, j = n - 1; i < j; ++i, --j) {
                const V2 k = p[i];
                p[i] = p[j];
                p[j] = k;
            }
        }
        // Polygon p inside the convex q, made in the two rooms given; where it is is returned.
        __device__ const V2* inside(const PieceArrays& a, const V2* p, int* n, const V2* q, int nq, V2* one, V2* two) {
            const V2* from = p;
            V2* to = one;
            V2* spare = two;
            bool over = false;
            for (int i = 0; i < nq && *n > 0; ++i) {
                *n = clip(from, *n, left_of(q[i], q[i + 1 == nq ? 0 : i + 1]), false, to, ROOM, a.polygon_vertex_merge,
                          &over);
                from = to;
                V2* next = spare;
                spare = to;
                to = next;
            }
            if (over) {
                refuse(a, REFUSED_ROOM);
            }
            return from;
        }
        // The last of `count` running sums at or before t.
        __device__ int holder(const int* first, int count, int t) {
            int lo = 0, hi = count;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                (first[mid] <= t ? lo : hi) = mid;
            }
            return lo;
        }
        __device__ __forceinline__ int source_at(const PieceArrays& a, int k) {
            return static_cast<int>(static_cast<unsigned>(a.met[k]));
        }
        // The place after the region's polygons in a slot's sources.
        __device__ int region_end(const PieceArrays& a, int slot) {
            int lo = a.slot_first[slot], hi = a.slot_first[slot + 1];
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (a.sources[source_at(a, mid)].kind == REGION) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }
        __device__ void grid_square(const PlaneFace& f, int iu, int iv, V2* p) {
            const Real x0 = static_cast<Real>(iu) / f.nu, x1 = static_cast<Real>(iu + 1) / f.nu;
            const Real y0 = static_cast<Real>(iv) / f.nv, y1 = static_cast<Real>(iv + 1) / f.nv;
            p[0] = {x0, y0};
            p[1] = {x1, y0};
            p[2] = {x1, y1};
            p[3] = {x0, y1};
        }
        // A grid cell of face `from` in face `to`'s (s, t), counter-clockwise.
        __device__ void carried_square(const PlaneFace& from, const PlaneFace& to, int iu, int iv, V2* p) {
            grid_square(from, iu, iv, p);
            for (int k = 0; k < 4; ++k) {
                p[k] = coords(to, point(from, p[k]));
            }
            if (signed_area(p, 4) < 0) {
                turned(p, 4);
            }
        }
        __host__ __device__ __forceinline__ int least_of(int a, int b) {
            return a < b ? a : b;
        }
        __device__ __forceinline__ int most_of(int a, int b) {
            return a < b ? b : a;
        }
        __host__ int blocks(long long n) {
            return static_cast<int>((n + THREADS - 1) / THREADS);
        }

    }  // namespace

}  // namespace bolt::device_pieces
