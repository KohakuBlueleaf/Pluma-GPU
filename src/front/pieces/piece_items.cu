// The items of the pieces' work: which polygons of a part meet which grid cell of its face a, and each grid cell's
// common polygon with the grid cells of the other face.
#include "../device_memory.hpp"
#include "piece_geometry.cuh"
#include <cub/cub.cuh>

namespace bolt::device_pieces {

    namespace {

        // Columns u0..u1 and rows v0..v1.
        struct Span {
            int u0, u1, v0, v1;
        };
        // The slots of a source's box, from its part's first.
        __device__ Span span_of(const PieceArrays& a, int source) {
            const PartIn& p = a.parts[a.sources[source].part];
            const PlaneFace& f = a.faces[p.a];
            const V2 lo = a.lo[source], hi = a.hi[source];
            Span s{interval_of(lo.x, f.nu) - p.u0, interval_of(hi.x, f.nu) - p.u0, interval_of(lo.y, f.nv) - p.v0,
                   interval_of(hi.y, f.nv) - p.v0};
            s.u0 = s.u0 < 0 ? 0 : s.u0;
            s.v0 = s.v0 < 0 ? 0 : s.v0;
            s.u1 = s.u1 >= p.wide ? p.wide - 1 : s.u1;
            s.v1 = s.v1 >= p.high ? p.high - 1 : s.v1;
            return s;
        }

        __global__ void place_sources_kernel(PieceArrays a, int* counts) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= a.source_count) {
                return;
            }
            const Source s = a.sources[i];
            const PartIn& p = a.parts[s.part];
            V2* to = a.placed + s.vertex;
            for (int k = 0; k < s.count; ++k) {
                const V2 v = a.given[s.vertex + k];
                to[k] = s.kind == OTHER ? coords(a.faces[p.a], point(a.faces[p.b], v)) : v;
            }
            if (signed_area(to, s.count) < 0) {
                turned(to, s.count);
            }
            bounds(to, s.count, a.lo[i], a.hi[i]);
            const Span r = span_of(a, i);
            counts[i] = r.u1 < r.u0 || r.v1 < r.v0 ? 0 : (r.u1 - r.u0 + 1) * (r.v1 - r.v0 + 1);
        }

        __global__ void list_pairs_kernel(PieceArrays a, const int* first, int pairs, unsigned long long* keys,
                                          int* slot_counts) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t >= pairs) {
                return;
            }
            const int i = holder(first, a.source_count, t);
            const PartIn& p = a.parts[a.sources[i].part];
            const Span r = span_of(a, i);
            const int k = t - first[i], wide = r.u1 - r.u0 + 1;
            const int slot = p.slot + r.u0 + k % wide + p.wide * (r.v0 + k / wide);
            keys[t] = (static_cast<unsigned long long>(slot) << 32) | static_cast<unsigned>(i);
            atomicAdd(slot_counts + slot, 1);
        }

        struct SlotCell {
            int part, iu, iv;
        };
        __device__ SlotCell cell_of(const PieceArrays& a, int slot) {
            int lo = 0, hi = a.part_count;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                (a.parts[mid].slot <= slot ? lo : hi) = mid;
            }
            const PartIn& p = a.parts[lo];
            const int k = slot - p.slot;
            return {lo, p.u0 + k % p.wide, p.v0 + k / p.wide};
        }
        // The grid cells of face b the slot's square may meet.
        __device__ Span others_of(const PieceArrays& a, const SlotCell& c) {
            const PartIn& p = a.parts[c.part];
            V2 square[4], lo, hi;
            carried_square(a.faces[p.a], a.faces[p.b], c.iu, c.iv, square);
            bounds(square, 4, lo, hi);
            const PlaneFace& f = a.faces[p.b];
            return {interval_of(lo.x, f.nu), interval_of(hi.x, f.nu), interval_of(lo.y, f.nv), interval_of(hi.y, f.nv)};
        }
        __global__ void count_items_kernel(PieceArrays a, int* counts) {
            const int slot = blockIdx.x * THREADS + threadIdx.x;
            if (slot >= a.slot_count) {
                return;
            }
            const int at = a.slot_first[slot];
            // The part's own region comes first among the slot's sources.
            if (at == a.slot_first[slot + 1] || a.sources[static_cast<unsigned>(a.met[at])].kind != REGION) {
                counts[slot] = 0;
                return;
            }
            const SlotCell c = cell_of(a, slot);
            if (a.parts[c.part].b < 0) {
                counts[slot] = 1;
                return;
            }
            const Span r = others_of(a, c);
            counts[slot] = (r.u1 - r.u0 + 1) * (r.v1 - r.v0 + 1);
        }

        __global__ void make_items_kernel(PieceArrays a, const int* first, int* exists, int* meetings) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t >= a.item_count) {
                return;
            }
            const int slot = holder(first, a.slot_count, t);
            const SlotCell c = cell_of(a, slot);
            const PartIn& p = a.parts[c.part];
            const PlaneFace& fa = a.faces[p.a];
            Item item;
            item.part = c.part;
            item.slot = slot;
            item.iu = c.iu;
            item.iv = c.iv;
            item.ou = item.ov = -1;
            const Real own = p.scale_a / static_cast<Real>(fa.nu * fa.nv);
            item.floor = a.piece_sliver * own;
            V2 square[4];
            grid_square(fa, c.iu, c.iv, square);
            int n = 4;
            const V2* common = square;
            V2 one[ROOM], two[ROOM], other[4];
            if (p.b >= 0) {
                const PlaneFace& fb = a.faces[p.b];
                const Span r = others_of(a, c);
                const int k = t - first[slot], wide = r.u1 - r.u0 + 1;
                item.ou = r.u0 + k % wide;
                item.ov = r.v0 + k / wide;
                item.floor = a.piece_sliver * least(own, p.scale_b / static_cast<Real>(fb.nu * fb.nv));
                carried_square(fb, fa, item.ou, item.ov, other);
                common = inside(a, square, &n, other, 4, one, two);
            }
            if (n > ITEM_ROOM) {
                refuse(a, REFUSED_ROOM);
                n = 0;
            }
            const bool made = n > 0 && signed_area(common, n) > 0;
            item.n = made ? n : 0;
            for (int k = 0; k < item.n; ++k) {
                item.v[k] = common[k];
            }
            a.items[t] = item;
            exists[t] = made ? 1 : 0;
            meetings[t] = made ? a.slot_first[slot + 1] - region_end(a, slot) : 0;
        }
        __global__ void list_items_kernel(PieceArrays a, const int* exists, const int* place) {
            const int t = blockIdx.x * THREADS + threadIdx.x;
            if (t < a.item_count && exists[t]) {
                a.work[place[t]] = t;
            }
            if (t == 0) {
                a.count->items = place[a.item_count];
            }
        }

    }  // namespace

    void place_sources(const PieceArrays& a, int* counts, cudaStream_t s) {
        place_sources_kernel<<<blocks(a.source_count), THREADS, 0, s>>>(a, counts);
    }
    void list_pairs(const PieceArrays& a, const int* first, int pairs, unsigned long long* keys, int* slot_counts,
                    cudaStream_t s) {
        list_pairs_kernel<<<blocks(pairs), THREADS, 0, s>>>(a, first, pairs, keys, slot_counts);
    }
    void sort_keys(unsigned long long* keys, unsigned long long* sorted, int count, int bits, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys, sorted, count, 0, bits, s),
                           "the pairs' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceRadixSort::SortKeys(scratch.data, bytes, keys, sorted, count, 0, bits, s),
                           "the pairs' sort");
    }
    void sort_pairs(unsigned long long* keys, unsigned long long* sorted, int* values, int* sorted_values, int count,
                    int bits, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted, values, sorted_values, count, 0, bits, s),
            "the fragments' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted, values, sorted_values,
                                                           count, 0, bits, s),
                           "the fragments' sort");
    }
    void count_items(const PieceArrays& a, int* counts, cudaStream_t s) {
        count_items_kernel<<<blocks(a.slot_count), THREADS, 0, s>>>(a, counts);
    }
    void make_items(const PieceArrays& a, const int* first, int* exists, int* meetings, cudaStream_t s) {
        make_items_kernel<<<blocks(a.item_count), THREADS, 0, s>>>(a, first, exists, meetings);
    }
    void list_items(const PieceArrays& a, const int* exists, const int* place, cudaStream_t s) {
        list_items_kernel<<<blocks(a.item_count), THREADS, 0, s>>>(a, exists, place);
    }

}  // namespace bolt::device_pieces
