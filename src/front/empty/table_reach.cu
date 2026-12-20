// The faces each out-entry can meet (backend/empty/reach.cpp, BundleReach::OfPiece::square) on the device: one warp a
// sending piece, the faces it keeps for each of its squares marked in a row of bits, those hidden behind a face every
// line enters taken out, the bits counted and listed in order.
#include <cub/device/device_scan.cuh>

#include "../device_memory.hpp"
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __device__ __forceinline__ V3 local(const Face& f, V3 x) {
            return {dot(x, f.t1), dot(x, f.t2), dot(x, f.m)};
        }

        // Whether a direction of the box b meets the box h, and may enter a face of normal n.
        __device__ __forceinline__ void axis(Real lo, Real hi, Real over_lo, Real over_hi, Real h0, Real h1,
                                             Real& lower, Real& upper, bool& apart) {
            const Real a = h1 * over_lo, b = h0 * over_hi;
            upper = least(upper, lo > 0 ? a : INFINITY);
            lower = most(lower, lo < 0 ? a : Real(0));
            lower = most(lower, hi > 0 ? b : Real(0));
            upper = least(upper, hi < 0 ? b : INFINITY);
            apart = apart | ((lo == 0) & (h1 < 0)) | ((hi == 0) & (h0 > 0));
        }
        __device__ __forceinline__ bool kept(const DirectionBox& b, const Box3& h, V3 n, Real pad) {
            const Real against = (n.x > 0 ? b.lo.x : b.hi.x) * n.x + (n.y > 0 ? b.lo.y : b.hi.y) * n.y +
                                 (n.z > 0 ? b.lo.z : b.hi.z) * n.z;
            Real lower = 0, upper = INFINITY;
            bool apart = false;
            axis(b.lo.x, b.hi.x, b.over_lo.x, b.over_hi.x, h.lo.x, h.hi.x, lower, upper, apart);
            axis(b.lo.y, b.hi.y, b.over_lo.y, b.over_hi.y, h.lo.y, h.hi.y, lower, upper, apart);
            axis(b.lo.z, b.hi.z, b.over_lo.z, b.over_hi.z, h.lo.z, h.hi.z, lower, upper, apart);
            return (against < pad) & !apart & (upper > 0) & (lower <= upper);
        }
        __device__ __forceinline__ V3 of_lane(V3 v, int lane) {
            return {__shfl_sync(~0U, v.x, lane), __shfl_sync(~0U, v.y, lane), __shfl_sync(~0U, v.z, lane)};
        }

        // Whether every line of the bundle (the piece's vertices, the box's corners `gens`, each against the face's
        // normal) enters the face g: the warp's threads share the pairs of a vertex and a corner.
        __device__ bool total(const TableScene& sc, const Sender& from, const Face& own, const Piece& piece,
                              const V3* gens, const Face& g, int lane) {
            const Real pad = sc.channel_pad;
            if (g.turn == 0) {
                return false;
            }
            const V3 at = g.vertex[0];
            const int first = sc.polygons[piece.polygon].vertex;
            const Loop& last = sc.polygons[piece.polygon + piece.polygons - 1];
            const int pairs = 8 * (last.vertex + last.vertices - first);
            for (int base = 0; base < pairs; base += 32) {
                const int pair = base + lane;
                bool in = true;
                if (pair < pairs) {
                    const V3 x0 = point(own, sc.vertices[first + pair / 8]), w = gens[pair % 8];
                    const Real above = dot(x0 - at, g.normal);
                    in = above > pad * from.extent;
                    const V3 x = x0 - (above / dot(w, g.normal)) * w;
                    for (int e = 0; e < g.vertices && in; ++e) {
                        const V3 edge = g.vertex[e + 1 == g.vertices ? 0 : e + 1] - g.vertex[e];
                        const Real len = length(edge);
                        in = !(len > 0 &&
                               !(g.turn * dot(cross(edge, x - g.vertex[e]), g.normal) / len > pad * g.extent));
                    }
                }
                if (!__all_sync(~0U, in)) {
                    return false;
                }
            }
            return true;
        }

        // By face a and word of faces, those that lie wholly behind a's plane: one warp a word, a thread a face.
        __global__ void behind_kernel(TableScene sc, unsigned int* behind) {
            const int i = blockIdx.x * THREADS + threadIdx.x, word = i / 32;
            if (word >= sc.face_count * sc.words) {
                return;
            }
            const int a = word / sc.words, b = word % sc.words * 32 + i % 32;
            bool in = b < sc.face_count && b != a;
            if (in) {
                const Face &g = sc.faces[a], &o = sc.faces[b];
                const V3 at = g.vertex[0];
                Real reach = 0;
                for (int v = 0; v < o.vertices; ++v) {
                    reach = most(reach, length(o.vertex[v] - at));
                }
                for (int v = 0; v < o.vertices; ++v) {
                    in = in && dot(o.vertex[v] - at, g.normal) <= -sc.channel_pad * reach;
                }
            }
            const unsigned int bits = __ballot_sync(~0U, in);
            if (i % 32 == 0) {
                behind[word] = bits;
            }
        }

        // One warp a sender, a thread a face of a word: what a face is to the sender is the same for all its squares.
        __global__ void mark_kernel(TableScene sc, int senders, const unsigned int* behind, unsigned int* masks,
                                    int* face_counts) {
            const int i = blockIdx.x * THREADS + threadIdx.x, lane = i % 32;
            if (i / 32 >= senders) {
                return;
            }
            const Sender& from = sc.senders[i / 32];
            const Piece& piece = sc.pieces[from.piece];
            const Face& own = sc.faces[piece.face];
            const int K = sc.regions[own.region].K;
            const Real pad = sc.channel_pad;
            const DirectionBox* coarse = sc.boxes + sc.coarse_first[K];
            const DirectionBox* fine = sc.boxes + sc.fine_first[K];
            unsigned int* rows = masks + static_cast<std::size_t>(from.column) * 2 * sc.words;
            for (int w = 0; w < sc.words; ++w) {
                const int f = w * 32 + lane;
                bool other = f < sc.face_count && sc.faces[f].region != own.region;
                V3 n{0, 0, 0};
                Box3 h{};
                if (other) {
                    const Face& g = sc.faces[f];
                    n = local(own, g.normal);
                    h.lo = h.hi = local(own, g.vertex[0]);
                    for (int v = 1; v < g.vertices; ++v) {
                        const V3 x = local(own, g.vertex[v]);
                        h.lo = {least(h.lo.x, x.x), least(h.lo.y, x.y), least(h.lo.z, x.z)};
                        h.hi = {most(h.hi.x, x.x), most(h.hi.y, x.y), most(h.hi.z, x.z)};
                    }
                    h = {h.lo - from.box.hi, h.hi - from.box.lo};
                    const Real wide = pad * most(most(h.hi.x - h.lo.x, h.hi.y - h.lo.y), h.hi.z - h.lo.z);
                    other = !(h.hi.z < -wide);
                    h.lo = h.lo - V3{wide, wide, wide};
                    h.hi = h.hi + V3{wide, wide, wide};
                }
                for (int k = 0; k < K * K; ++k) {
                    const int iu = k % K, iv = k / K;
                    unsigned int may = __ballot_sync(~0U, other && kept(coarse[k], h, n, pad)), bits = 0;
                    // Two of the faces left at a time, half of the threads each, a thread one of the square's parts.
                    while (may != 0) {
                        const int a = __ffs(static_cast<int>(may)) - 1;
                        may &= may - 1;
                        const int b = may != 0 ? __ffs(static_cast<int>(may)) - 1 : a;
                        may &= may - 1;
                        const int face = lane < 16 ? a : b, q = lane % 16;
                        const Box3 box{of_lane(h.lo, face), of_lane(h.hi, face)};
                        const V3 normal = of_lane(n, face);
                        const unsigned int in = __ballot_sync(
                            ~0U, kept(fine[(PARTS * iu + q % PARTS) + PARTS * K * (PARTS * iv + q / PARTS)], box,
                                      normal, pad));
                        bits |= ((in & 0xFFFFU) != 0 ? 1U << a : 0U) | ((in >> 16) != 0 ? 1U << b : 0U);
                    }
                    if (lane == 0) {
                        rows[static_cast<std::size_t>(k) * 2 * sc.words + w] = bits;
                    }
                }
            }
            __syncwarp();
            // Those hidden behind a face that every line of the square's bundle enters are taken out.
            for (int k = 0; k < K * K; ++k) {
                unsigned int* keep = rows + static_cast<std::size_t>(k) * 2 * sc.words;
                unsigned int* entered = keep + sc.words;
                V3 gens[8];
                for (int g = 0; g < 8; ++g) {
                    gens[g] = ((g & 1) ? coarse[k].hi.x : coarse[k].lo.x) * own.t1 +
                              ((g & 2) ? coarse[k].hi.y : coarse[k].lo.y) * own.t2 +
                              ((g & 4) ? coarse[k].hi.z : coarse[k].lo.z) * own.m;
                }
                for (int w = 0; w < sc.words; ++w) {
                    // The faces every corner of the box goes into, a thread a face; then one at a time.
                    bool into = (keep[w] >> lane & 1U) != 0;
                    for (int g = 0; g < 8 && into; ++g) {
                        into = dot(gens[g], sc.faces[w * 32 + lane].normal) < -pad;
                    }
                    unsigned int bits = 0;
                    for (unsigned int left = __ballot_sync(~0U, into); left != 0; left &= left - 1) {
                        const int f = __ffs(static_cast<int>(left)) - 1;
                        bits |= total(sc, from, own, piece, gens, sc.faces[w * 32 + f], lane) ? 1U << f : 0U;
                    }
                    if (lane == 0) {
                        entered[w] = bits;
                    }
                }
                __syncwarp();
                int left = 0;
                for (int w = lane; w < sc.words; w += 32) {
                    unsigned int bits = keep[w];
                    for (int wa = 0; wa < sc.words && bits != 0; ++wa) {
                        for (unsigned int as = entered[wa]; as != 0; as &= as - 1) {
                            const int a = wa * 32 + __ffs(static_cast<int>(as)) - 1;
                            bits &= ~behind[a * sc.words + w];
                        }
                    }
                    keep[w] = bits;
                    left += __popc(bits);
                }
                if (left > 0) {
                    atomicAdd(face_counts + from.column + k, left);
                }
                __syncwarp();
            }
        }

        __global__ void list_kernel(TableScene sc, const unsigned int* masks) {
            const int col = blockIdx.x * THREADS + threadIdx.x;
            if (col >= sc.column_count) {
                return;
            }
            const unsigned int* keep = masks + static_cast<std::size_t>(col) * 2 * sc.words;
            int f = sc.meet_first[col];
            for (int w = 0; w < sc.words; ++w) {
                for (unsigned int bits = keep[w]; bits != 0; bits &= bits - 1) {
                    sc.meet_face[f++] = w * 32 + __ffs(static_cast<int>(bits)) - 1;
                }
            }
        }

    }  // namespace

    void mark_faces(const TableScene& scene, int senders, unsigned int* behind, unsigned int* masks, int* face_counts,
                    cudaStream_t s) {
        constexpr int WARPS = THREADS / 32;
        behind_kernel<<<(scene.face_count * scene.words + WARPS - 1) / WARPS, THREADS, 0, s>>>(scene, behind);
        mark_kernel<<<(senders + WARPS - 1) / WARPS, THREADS, 0, s>>>(scene, senders, behind, masks, face_counts);
    }
    void list_faces(const TableScene& scene, const unsigned int* masks, cudaStream_t s) {
        list_kernel<<<(scene.column_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, masks);
    }
    void running_sums(int* counts, int* first, int n, cudaStream_t s) {
        std::size_t bytes = 0;
        device_walk::check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, first, n, s), "the sums' room");
        device_walk::PoolBlock scratch(s);
        scratch.allocate(bytes);
        device_walk::check(cub::DeviceScan::ExclusiveSum(scratch.data, bytes, counts, first, n, s), "the sums");
    }

}  // namespace bolt::device_table
