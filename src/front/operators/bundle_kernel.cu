// The exposed bundles' lists (channels.cpp, reach_of_exposed_bundles, the same tests and arithmetic): first every
// (piece, face) pair's box of vectors, then a warp a bundle, its lanes sharing out the faces (the cone test), then
// again a warp a bundle, its lanes sharing out a blocker's vertices and corners.
#include <cuda_runtime.h>

#include "../device_memory.hpp"
#include "bundle_arrays.hpp"

namespace bolt::device_operators {

    namespace {

        namespace dw = device_walk;
        using dw::check;

        struct Pair {
            Real lo[3], hi[3], n[3];
            int candidate;
        };

        struct Problem {
            const BundleFace* faces;
            const Real *face_world, *face_st;
            const BundlePiece* pieces;
            const Real *piece_world, *piece_local;
            const BundleBox* boxes;
            const Bundle* bundles;
            const std::uint32_t* behind;
            int face_count, words, sub;
            // The batch in hand: its pieces (the pairs' first) and its bundles.
            int piece_first, piece_count, bundle_first, bundle_count;
            Real pad;
            Pair* pairs;
            // By bundle: the candidates' mask, then the listed faces'; the hidden ones'; the flag of a shortened list.
            std::uint32_t *masks, *hidden;
            char* pruned;
            unsigned long long* counts;  // candidates, cone tests, blocker tests
        };

        constexpr int BLOCK = 256;
        constexpr int WARP = 32;

        __device__ __forceinline__ Real dot3(const Real* a, const Real* b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        __global__ void bundle_pairs(Problem p) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= static_cast<long long>(p.piece_count) * p.face_count) {
                return;
            }
            const BundlePiece& P = p.pieces[p.piece_first + i / p.face_count];
            const BundleFace& F = p.faces[i % p.face_count];
            Pair out{};
            if (F.cell != P.cell) {
                Real lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
                const Real* const first_local = p.piece_local + 3 * P.vert_first;
                for (int v = 0; v < F.vert_count; ++v) {
                    const Real* const X = p.face_world + 3 * (F.vert_first + v);
                    const Real d[3] = {X[0] - P.origin[0], X[1] - P.origin[1], X[2] - P.origin[2]};
                    const Real x[3] = {dot3(d, P.t[0]), dot3(d, P.t[1]), dot3(d, P.t[2])};
                    for (int k = 0; k < P.vert_count; ++k) {
                        const Real* const q = first_local + 3 * k;
                        for (int a = 0; a < 3; ++a) {
                            const Real y = x[a] - q[a];
                            lo[a] = fminf(lo[a], y);
                            hi[a] = fmaxf(hi[a], y);
                        }
                    }
                }
                const Real w = p.pad * fmaxf(fmaxf(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
                if (!(hi[2] < -w)) {
                    out.candidate = 1;
                    for (int a = 0; a < 3; ++a) {
                        out.lo[a] = lo[a] - w;
                        out.hi[a] = hi[a] + w;
                        out.n[a] = dot3(F.normal, P.t[a]);
                    }
                    atomicAdd(&p.counts[0], 1ULL);
                    atomicAdd(&p.counts[1], static_cast<unsigned long long>(P.K) * P.K);
                }
            }
            p.pairs[i] = out;
        }

        __device__ bool cone_meets_box(const BundleBox& B, const Pair& H) {
            Real lower = 0, upper = INFINITY;
            for (int a = 0; a < 3; ++a) {
                const Real lo = B.lo[a], hi = B.hi[a], h0 = H.lo[a], h1 = H.hi[a];
                if (lo > 0) {
                    upper = fminf(upper, h1 / lo);
                } else if (lo < 0) {
                    lower = fmaxf(lower, h1 / lo);
                } else if (h1 < 0) {
                    return false;
                }
                if (hi > 0) {
                    lower = fmaxf(lower, h0 / hi);
                } else if (hi < 0) {
                    upper = fminf(upper, h0 / hi);
                } else if (h0 > 0) {
                    return false;
                }
            }
            return upper > 0 && lower <= upper;
        }

        __global__ void bundle_cone(Problem p) {
            const int at = blockIdx.x * (BLOCK / WARP) + threadIdx.x / WARP, lane = threadIdx.x % WARP;
            if (at >= p.bundle_count) {
                return;
            }
            const int b = p.bundle_first + at;
            const Bundle one = p.bundles[b];
            const BundlePiece& P = p.pieces[one.piece];
            const int iu = one.square % P.K, iv = one.square / P.K;
            const Pair* const pairs = p.pairs + static_cast<long long>(one.piece - p.piece_first) * p.face_count;
            for (int f = lane; f < p.face_count; f += WARP) {
                const Pair H = pairs[f];
                if (!H.candidate) {
                    continue;
                }
                for (int h = 0; h < p.sub * p.sub; ++h) {
                    const BundleBox& S =
                        p.boxes[P.finer_first + (p.sub * iu + h % p.sub) + p.sub * P.K * (p.sub * iv + h / p.sub)];
                    const Real against = (H.n[0] > 0 ? S.lo[0] : S.hi[0]) * H.n[0] +
                                         (H.n[1] > 0 ? S.lo[1] : S.hi[1]) * H.n[1] +
                                         (H.n[2] > 0 ? S.lo[2] : S.hi[2]) * H.n[2];
                    if (against < p.pad && cone_meets_box(S, H)) {
                        atomicOr(&p.masks[static_cast<long long>(b) * p.words + f / 32], 1U << (f % 32));
                        break;
                    }
                }
            }
        }

        // Whether p lies inside the face's polygon by more than pad (polygon.cpp, inside_margin > pad).
        __device__ bool inside_by(const Real* st, int n, Real s, Real t, Real pad) {
            Real m = INFINITY;
            for (int i = 0; i < n; ++i) {
                const Real *a = st + 2 * i, *c = st + 2 * ((i + 1) % n);
                const Real ex = c[0] - a[0], ey = c[1] - a[1];
                const Real len = sqrtf(ex * ex + ey * ey);
                if (len == 0) {
                    continue;
                }
                const bool forward = a[0] < c[0] || (a[0] == c[0] && a[1] < c[1]);
                const Real o = forward ? ex * (t - a[1]) - ey * (s - a[0])
                                       : -((a[0] - c[0]) * (t - c[1]) - (a[1] - c[1]) * (s - c[0]));
                m = fminf(m, o / len);
            }
            return m > pad;
        }

        // Whether every line of the bundle meets face G (warp-wide).
        __device__ bool total_blocker(const Problem& p, const BundlePiece& P, const Real gens[8][3],
                                      const BundleFace& G, int lane) {
            bool ok = true;
            if (lane < 8) {
                ok = dot3(gens[lane], G.normal) < -p.pad;
            }
            for (int j = lane; j < P.vert_count && ok; j += WARP) {
                const Real* const q = p.piece_world + 3 * (P.vert_first + j);
                const Real d[3] = {q[0] - G.point[0], q[1] - G.point[1], q[2] - G.point[2]};
                ok = dot3(d, G.normal) > p.pad * P.extent;
            }
            if (__any_sync(0xffffffffU, !ok)) {
                return false;
            }
            for (int i = lane; i < 8 * P.vert_count && ok; i += WARP) {
                const Real* const q = p.piece_world + 3 * (P.vert_first + i / 8);
                const Real* const g = gens[i % 8];
                const Real d[3] = {G.point[0] - q[0], G.point[1] - q[1], G.point[2] - q[2]};
                const Real t = dot3(d, G.normal) / dot3(g, G.normal);
                const Real x[3] = {q[0] + t * g[0], q[1] + t * g[1], q[2] + t * g[2]};
                const Real rel[3] = {x[0] - G.place[0], x[1] - G.place[1], x[2] - G.place[2]};
                const Real r[3] = {dot3(rel, G.axis[0]) - G.origin[0], dot3(rel, G.axis[1]) - G.origin[1],
                                   dot3(rel, G.axis[2]) - G.origin[2]};
                const Real s = dot3(r, G.eu) / dot3(G.eu, G.eu), u = dot3(r, G.ev) / dot3(G.ev, G.ev);
                ok = inside_by(p.face_st + 2 * G.vert_first, G.vert_count, s, u, p.pad);
            }
            return !__any_sync(0xffffffffU, !ok);
        }

        __global__ void bundle_block(Problem p) {
            const int at = blockIdx.x * (BLOCK / WARP) + threadIdx.x / WARP, lane = threadIdx.x % WARP;
            if (at >= p.bundle_count) {
                return;
            }
            const int b = p.bundle_first + at;
            const Bundle one = p.bundles[b];
            const BundlePiece& P = p.pieces[one.piece];
            const BundleBox& B = p.boxes[P.box_first + one.square];
            Real gens[8][3];
            for (int c = 0; c < 8; ++c) {
                const Real x = (c & 1) ? B.hi[0] : B.lo[0], y = (c & 2) ? B.hi[1] : B.lo[1],
                           z = (c & 4) ? B.hi[2] : B.lo[2];
                for (int a = 0; a < 3; ++a) {
                    gens[c][a] = x * P.t[0][a] + y * P.t[1][a] + z * P.t[2][a];
                }
            }
            std::uint32_t* const masks = p.masks + static_cast<long long>(b) * p.words;
            std::uint32_t* const hidden = p.hidden + static_cast<long long>(b) * p.words;
            int tested = 0;
            for (int w = 0; w < p.words; ++w) {
                for (std::uint32_t m = masks[w]; m; m &= m - 1) {
                    const int a = 32 * w + __ffs(static_cast<int>(m)) - 1;
                    ++tested;
                    if (total_blocker(p, P, gens, p.faces[a], lane)) {
                        for (int k = lane; k < p.words; k += WARP) {
                            const std::uint32_t self = k == a / 32 ? 1U << (a % 32) : 0U;
                            hidden[k] |= p.behind[static_cast<long long>(a) * p.words + k] & ~self;
                        }
                        __syncwarp();
                    }
                }
            }
            __syncwarp();
            bool shortened = false;
            for (int k = lane; k < p.words; k += WARP) {
                shortened = shortened || (masks[k] & hidden[k]) != 0;
                masks[k] &= ~hidden[k];
            }
            const bool any = __any_sync(0xffffffffU, shortened);
            if (lane == 0) {
                p.pruned[b] = any ? 1 : 0;
                atomicAdd(&p.counts[2], static_cast<unsigned long long>(tested));
            }
        }

        // An array of the device's kept pool on `stream`, a host's array copied up or zeroed.
        template <class T> struct Array {
            dw::PoolBlock block;
            Array(std::size_t n, cudaStream_t s) : block(s) {
                block.allocate(n * sizeof(T));
                check(cudaMemsetAsync(block.data, 0, std::max<std::size_t>(n, 1) * sizeof(T), s), "cudaMemset");
            }
            Array(const std::vector<T>& v, cudaStream_t s) : block(s) {
                block.allocate(v.size() * sizeof(T));
                if (!v.empty()) {
                    check(cudaMemcpyAsync(block.data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s),
                          "copy to the device");
                }
            }
            T* data() const { return reinterpret_cast<T*>(block.data); }
        };

    }  // namespace

    BundleLists device_bundle_lists(const BundleProblem& q, void* stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        BundleLists out;
        const std::size_t n_b = q.bundles.size(), words = static_cast<std::size_t>(q.words);
        out.masks.assign(n_b * words, 0);
        out.pruned.assign(n_b, 0);
        if (n_b == 0 || q.faces.empty()) {
            return out;
        }
        const Array<BundleFace> faces(q.faces, s);
        const Array<Real> face_world(q.face_world, s), face_st(q.face_st, s), piece_world(q.piece_world, s),
            piece_local(q.piece_local, s);
        const Array<BundlePiece> pieces(q.pieces, s);
        const Array<BundleBox> boxes(q.boxes, s);
        const Array<Bundle> bundles(q.bundles, s);
        const Array<std::uint32_t> behind(q.behind, s);
        // The pieces in batches of at most PAIRS pairs (their records are the run's largest array); the bundles lie
        // piece after piece.
        constexpr std::size_t PAIRS = std::size_t{1} << 23;
        const std::size_t n_faces = q.faces.size(), n_pieces = q.pieces.size();
        const std::size_t batch = std::max<std::size_t>(1, PAIRS / n_faces);
        const Array<Pair> pairs(std::min(batch, n_pieces) * n_faces, s);
        const Array<std::uint32_t> masks(n_b * words, s), hidden(n_b * words, s);
        const Array<char> pruned(n_b, s);
        const Array<unsigned long long> counts(std::size_t(3), s);
        Problem p{faces.data(),
                  face_world.data(),
                  face_st.data(),
                  pieces.data(),
                  piece_world.data(),
                  piece_local.data(),
                  boxes.data(),
                  bundles.data(),
                  behind.data(),
                  static_cast<int>(n_faces),
                  q.words,
                  q.sub,
                  0,
                  0,
                  0,
                  0,
                  q.pad,
                  pairs.data(),
                  masks.data(),
                  hidden.data(),
                  pruned.data(),
                  counts.data()};
        const int warps = BLOCK / WARP;
        std::size_t done = 0;
        for (std::size_t first = 0; first < n_pieces; first += batch) {
            const std::size_t count = std::min(batch, n_pieces - first);
            std::size_t end = done;
            while (end < n_b && static_cast<std::size_t>(q.bundles[end].piece) < first + count) {
                ++end;
            }
            p.piece_first = static_cast<int>(first);
            p.piece_count = static_cast<int>(count);
            p.bundle_first = static_cast<int>(done);
            p.bundle_count = static_cast<int>(end - done);
            const int blocks = (p.bundle_count + warps - 1) / warps;
            bundle_pairs<<<static_cast<int>((count * n_faces + BLOCK - 1) / BLOCK), BLOCK, 0, s>>>(p);
            if (blocks > 0) {
                bundle_cone<<<blocks, BLOCK, 0, s>>>(p);
                bundle_block<<<blocks, BLOCK, 0, s>>>(p);
            }
            done = end;
        }
        check(cudaGetLastError(), "the channels' kernels");
        unsigned long long totals[3] = {0, 0, 0};
        check(cudaMemcpyAsync(out.masks.data(), masks.data(), out.masks.size() * sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost, s),
              "copy from the device");
        check(cudaMemcpyAsync(out.pruned.data(), pruned.data(), n_b, cudaMemcpyDeviceToHost, s),
              "copy from the device");
        check(cudaMemcpyAsync(totals, counts.data(), sizeof totals, cudaMemcpyDeviceToHost, s), "copy from the device");
        check(cudaStreamSynchronize(s), "the channels' kernels");
        out.candidates = static_cast<long>(totals[0]);
        out.cone_tests = static_cast<long>(totals[1]);
        out.blocker_tests = static_cast<long>(totals[2]);
        return out;
    }

}  // namespace bolt::device_operators
