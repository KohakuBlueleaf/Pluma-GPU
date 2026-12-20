// The triangles cut by the regions (ownership.cpp, cut_triangle) on the device: one thread a triangle, through the
// regions in their order, once to count its pieces and once to write them.
#include "../device_memory.hpp"
#include "../empty/table_geometry.cuh"
#include "cut_arrays.hpp"
#include <cub/device/device_reduce.cuh>

namespace bolt::device_own {

    namespace {

        using namespace device_table;

        // The signed distance of p beyond a face's plane: the region's own, and the one its cells share.
        __device__ __forceinline__ Real beyond(const FlatFace& f, V3 p) {
            return f.turn * dot(p - f.base, f.along) - f.half;
        }
        __device__ __forceinline__ Real shared_distance(const FlatFace& f, V3 p) {
            return f.sign * dot(f.normal, p - f.point);
        }

        __device__ __forceinline__ FlatTriangle triangle(const CutArrays& c, int i) {
            return {{c.corners[3 * i], c.corners[3 * i + 1], c.corners[3 * i + 2]}, c.two_sided[i]};
        }

        __device__ Real triangle_area(V3 a, V3 b, V3 c) {
            return Real(0.5f) * length(cross(b - a, c - a));
        }

        // Clips the polygon to the inside of the face, in place of `from` by way of `into`; the corners left.
        __device__ int clip_to(const FlatFace& f, Real tol, const V3* from, int n, V3* into, bool* cut) {
            int m = 0;
            const Real first = beyond(f, from[0]);
            Real d = first;
            for (int k = 0; k < n; ++k) {
                const bool last = k + 1 == n;
                const Real next = last ? first : beyond(f, from[k + 1]);
                *cut = *cut || d > tol;
                if (d <= tol) {
                    into[m++] = from[k];
                }
                if ((d < -tol && next > tol) || (d > tol && next < -tol)) {
                    into[m++] = from[k] + (d / (d - next)) * (from[last ? 0 : k + 1] - from[k]);
                }
                d = next;
            }
            return m;
        }

        // The pieces of triangle i, each given to `take`; false where the host refuses the triangle.
        template <class Take>
        __device__ bool cut_triangle(const CutArrays& c, int i, Real area, Real* dropped, Take take) {
            const FlatTriangle t = triangle(c, i);
            const Real tol = c.tolerance;
            const V3 up = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            const V3 m = (1 / length(up)) * up;
            for (int r = 0; r < c.region_count; ++r) {
                const FlatRegion& region = c.regions[r];
                const FlatFace* faces = c.faces + region.face;
                if (!region.thin) {
                    bool far = false;
                    for (int f = 0; f < region.faces && !far; ++f) {
                        far = beyond(faces[f], t.p[0]) > 2 * tol && beyond(faces[f], t.p[1]) > 2 * tol &&
                              beyond(faces[f], t.p[2]) > 2 * tol;
                    }
                    if (far) {
                        continue;
                    }
                }
                int face = -1;
                for (int f = 0; f < region.faces && face < 0; ++f) {
                    if (magnitude(shared_distance(faces[f], t.p[0])) <= tol &&
                        magnitude(shared_distance(faces[f], t.p[1])) <= tol &&
                        magnitude(shared_distance(faces[f], t.p[2])) <= tol) {
                        face = f;
                    }
                }
                if (face >= 0 && region.thin) {
                    return false;
                }
                bool flipped = false;
                if (face >= 0 && dot(m, faces[face].outward) < 0) {
                    if (!t.two_sided) {
                        continue;
                    }
                    flipped = true;
                }
                V3 room_a[FACES_ROOM + 3], room_b[FACES_ROOM + 3];
                V3 *poly = room_a, *into = room_b;
                poly[0] = t.p[0];
                poly[1] = t.p[flipped ? 2 : 1];
                poly[2] = t.p[flipped ? 1 : 2];
                int n = 3;
                bool cut = false;
                for (int f = 0; f < region.faces && n >= 3; ++f) {
                    if (f != face) {
                        n = clip_to(faces[f], tol, poly, n, into, &cut);
                        V3* other = poly;
                        poly = into;
                        into = other;
                    }
                }
                if (n < 3) {
                    continue;
                }
                if (!cut) {
                    poly[0] = t.p[0];
                    poly[1] = t.p[flipped ? 2 : 1];
                    poly[2] = t.p[flipped ? 1 : 2];
                    n = 3;
                }
                for (int k = 1; k + 1 < n; ++k) {
                    const Real a = triangle_area(poly[0], poly[k], poly[k + 1]);
                    if (a <= c.sliver * area) {
                        *dropped += a;
                        continue;
                    }
                    take(FlatPiece{{poly[0], poly[k], poly[k + 1]}, a, i, r, face, flipped ? 1 : 0});
                }
            }
            return true;
        }

        __global__ void count_kernel(CutArrays c, int* counts, Real* owned, Real* dropped, Real* gaps, int* refused) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= c.triangle_count) {
                return;
            }
            const FlatTriangle t = triangle(c, i);
            int count = 0;
            Real kept = 0, lost = 0;
            const Real area = triangle_area(t.p[0], t.p[1], t.p[2]);
            const bool told = cut_triangle(c, i, area, &lost, [&](const FlatPiece& p) {
                ++count;
                kept += p.area;
            });
            const Real gap = area - kept - lost;
            gaps[i] = gap > 0 ? gap : Real(0);
            if (!told || gap > c.unowned * area) {
                atomicOr(refused, told ? 2 : 1);
            }
            counts[i] = count;
            owned[i] = kept;
            dropped[i] = lost;
        }

        __global__ void write_kernel(CutArrays c, const int* first, FlatPiece* pieces) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= c.triangle_count || first[i] == first[i + 1]) {
                return;
            }
            const FlatTriangle t = triangle(c, i);
            int at = first[i];
            Real lost = 0;
            cut_triangle(c, i, triangle_area(t.p[0], t.p[1], t.p[2]), &lost,
                         [&](const FlatPiece& p) { pieces[at++] = p; });
        }

    }  // namespace

    void count_pieces(const CutArrays& cut, int* counts, Real* owned, Real* dropped, Real* gaps, int* refused,
                      cudaStream_t s) {
        count_kernel<<<(cut.triangle_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(cut, counts, owned, dropped, gaps,
                                                                                      refused);
    }
    void sum_areas(const Real* areas, int n, Real* sum, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceReduce::Sum(nullptr, bytes, areas, sum, n, s), "the areas' room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceReduce::Sum(scratch.data, bytes, areas, sum, n, s), "the areas");
    }
    void write_pieces(const CutArrays& cut, const int* first, FlatPiece* pieces, cudaStream_t s) {
        write_kernel<<<(cut.triangle_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(cut, first, pieces);
    }

}  // namespace bolt::device_own
