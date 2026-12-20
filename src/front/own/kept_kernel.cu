// The cells' pieces made and kept on the device (kept_arrays.hpp). The work is split so that a warp's threads do one
// thing: a kernel over every piece with no branch on what the piece is, and a kernel over the few pieces that lie in a
// face or emit.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "kept_arrays.hpp"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace bolt::device_own {

    namespace {

        using namespace device_table;

        __global__ void region_keys_kernel(const FlatPiece* pieces, int total, unsigned* keys, int* ids) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k < total) {
                keys[k] = static_cast<unsigned>(pieces[k].region);
                ids[k] = k;
            }
        }

        __global__ void region_starts_kernel(const unsigned* sorted_keys, int total, int regions, int* start) {
            const int r = blockIdx.x * THREADS + threadIdx.x;
            if (r > regions) {
                return;
            }
            int lo = 0, hi = total;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (sorted_keys[mid] < static_cast<unsigned>(r)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            start[r] = lo;
        }

        __device__ __forceinline__ V3 unit(V3 a) {
            return (1 / length(a)) * a;
        }

        // mix64 and the fold of numbers (triangle_region.cpp).
        __device__ __forceinline__ unsigned long long mix(unsigned long long z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
        struct Folded {
            unsigned long long h;
            __device__ __forceinline__ void word(unsigned long long w) { h = mix(h ^ w); }
            __device__ __forceinline__ void vec(V3 v) {
                word(__float_as_uint(v.x));
                word(__float_as_uint(v.y));
                word(__float_as_uint(v.z));
            }
        };

        // The frame of the triangle a piece is of, its corners 1 and 2 swapped where the piece is its back
        // (triangle_frame).
        __device__ __forceinline__ void frame_of(const V3* t, int flipped, V3* t1, V3* t2, V3* m) {
            const V3 b = t[flipped != 0 ? 2 : 1], d = t[flipped != 0 ? 1 : 2];
            *m = unit(cross(b - t[0], d - t[0]));
            *t1 = unit(b - t[0]);
            *t2 = cross(*m, *t1);
        }

        __global__ void keep_pieces_kernel(KeptArrays a) {
            const int j = blockIdx.x * THREADS + threadIdx.x;
            if (j >= a.total) {
                return;
            }
            const FlatPiece c = a.cut[a.order[j]];
            const TriangleMarks t = a.marks[c.triangle];
            const MaterialMarks m = a.materials[t.material];
            const V3 origin = a.origins[c.region];
            const int own_sides = a.two_sided[c.triangle];
            const bool in_face = c.face >= 0, read = in_face || m.read != 0;
            device_walk::Piece pc{};
            pc.p0 = c.p[0] - origin;
            pc.p1 = c.p[1] - origin;
            pc.p2 = c.p[2] - origin;
            frame_of(a.corners + 3 * c.triangle, c.flipped, &pc.t1, &pc.t2, &pc.m);
            pc.plane = -1;
            pc.face = c.face;
            pc.material = t.material;
            pc.flags = m.flags | (own_sides != 0 ? device_walk::TRIANGLE_TWO_SIDED : 0) |
                       (own_sides != 0 && !in_face ? device_walk::TWO_SIDED : 0);
            pc.parent = t.parent;
            a.pieces[j] = pc;
            const Real nan = __uint_as_float(0x7FC00000u);
            const V3 none{nan, nan, nan};
            a.vertices[3 * j] = in_face ? none : pc.p0;
            a.vertices[3 * j + 1] = in_face ? none : pc.p1;
            a.vertices[3 * j + 2] = in_face ? none : pc.p2;
            a.triangles[j] = c.triangle;
            a.areas[j] = c.area;
            a.read[j] = read ? 1 : 0;
            a.used[c.region * a.material_count + t.material] = 1;
            // piece_content_hash of a piece in no face, at its place.
            Folded f{mix(a.seed)};
            f.vec(pc.p0);
            f.vec(pc.p1);
            f.vec(pc.p2);
            f.word(m.hash);
            f.word(t.hash);
            f.vec(a.corners[3 * c.triangle] - origin);
            f.word(static_cast<unsigned long long>(t.mesh + 1));
            f.word((pc.flags & device_walk::TWO_SIDED) != 0 ? 1 : 0);
            const unsigned long long at = mix(static_cast<unsigned long long>(j - a.start[c.region]));
            if (!read) {
                atomicAdd(a.sums + c.region, mix(f.h ^ at));
            }
        }

        __global__ void keep_some_kernel(KeptArrays a, const int* list, int count, FlatSome* some) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k >= count) {
                return;
            }
            const int j = list[k];
            const FlatPiece c = a.cut[a.order[j]];
            FlatSome o{};
            for (int i = 0; i < 3; ++i) {
                o.p[i] = c.p[i];
            }
            frame_of(a.corners + 3 * c.triangle, c.flipped, &o.t1, &o.t2, &o.m);
            o.area = c.area;
            o.triangle = c.triangle;
            o.region = c.region;
            o.place = j - a.start[c.region];
            o.face = c.face;
            o.two_sided = a.two_sided[c.triangle] != 0 && c.face < 0 ? 1 : 0;
            if (c.face >= 0) {
                const FaceAxes f = a.faces[a.regions[c.region].face + c.face];
                for (int i = 0; i < 3; ++i) {
                    const V3 q = c.p[i] - f.base;
                    if (f.box != 0) {
                        o.st[i] = {(dot(q, f.u) + f.hu) / (2 * f.hu), (dot(q, f.v) + f.hv) / (2 * f.hv)};
                    } else {
                        o.st[i] = {dot(q, f.u) / dot(f.u, f.u), dot(q, f.v) / dot(f.v, f.v)};
                    }
                }
                a.pieces[j].s0 = o.st[0];
                a.pieces[j].s1 = o.st[1];
                a.pieces[j].s2 = o.st[2];
            }
            some[k] = o;
        }

        __global__ void write_planes_kernel(const int* plane, const int* triangles, int total,
                                            device_walk::Piece* pieces) {
            const int j = blockIdx.x * THREADS + threadIdx.x;
            if (j < total) {
                pieces[j].plane = plane[triangles[j]];
            }
        }

        __global__ void take_planes_kernel(const int* plane, const int* of, int count, int* number) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k < count) {
                number[k] = plane[of[k]];
            }
        }

        __global__ void mark_across_kernel(const int* list, int count, device_walk::Piece* pieces) {
            const int k = blockIdx.x * THREADS + threadIdx.x;
            if (k < count) {
                pieces[list[k]].flags |= device_walk::BACK_ACROSS;
            }
        }

        int blocks(int n) {
            return (n + THREADS - 1) / THREADS;
        }

    }  // namespace

    void order_by_region(const FlatPiece* pieces, int total, int regions, unsigned* keys, unsigned* sorted_keys,
                         int* ids, int* order, int* start, cudaStream_t s) {
        region_keys_kernel<<<blocks(total), THREADS, 0, s>>>(pieces, total, keys, ids);
        int bits = 1;
        while (bits < 32 && (1u << bits) <= static_cast<unsigned>(regions)) {
            ++bits;
        }
        std::size_t bytes = 0;
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted_keys, ids, order, total, 0, bits, s),
            "the pieces' sort's room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(
            cub::DeviceRadixSort::SortPairs(scratch.data, bytes, keys, sorted_keys, ids, order, total, 0, bits, s),
            "the pieces' sort");
        region_starts_kernel<<<blocks(regions + 1), THREADS, 0, s>>>(sorted_keys, total, regions, start);
    }

    void keep_pieces(const KeptArrays& a, int* list, int* count, cudaStream_t s) {
        keep_pieces_kernel<<<blocks(a.total), THREADS, 0, s>>>(a);
        const thrust::counting_iterator<int> every(0);
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceSelect::Flagged(nullptr, bytes, every, a.read, list, count, a.total, s),
                           "the host's pieces' room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceSelect::Flagged(scratch.data, bytes, every, a.read, list, count, a.total, s),
                           "the host's pieces");
    }

    void keep_some(const KeptArrays& a, const int* list, int count, FlatSome* some, cudaStream_t s) {
        if (count > 0) {
            keep_some_kernel<<<blocks(count), THREADS, 0, s>>>(a, list, count, some);
        }
    }

    void write_planes(const int* plane, const int* triangles, int total, device_walk::Piece* pieces, cudaStream_t s) {
        write_planes_kernel<<<blocks(total), THREADS, 0, s>>>(plane, triangles, total, pieces);
    }

    void take_planes(const int* plane, const int* of, int count, int* number, cudaStream_t s) {
        take_planes_kernel<<<blocks(count), THREADS, 0, s>>>(plane, of, count, number);
    }

    void mark_across(const int* list, int count, device_walk::Piece* pieces, cudaStream_t s) {
        mark_across_kernel<<<blocks(count), THREADS, 0, s>>>(list, count, pieces);
    }

}  // namespace bolt::device_own
