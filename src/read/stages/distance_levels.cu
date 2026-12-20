// The first meetings' distances of the pencils' maps as a plain float array and, over it, levels of least and largest distance in blocks of 2^l cells
// (device/edge_walk.cuh), made once at load on the device. A block is taken with the next column and the next row.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "src/read/physics/edge_walk.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        __global__ void copy_distance_kernel(const float* hit, float* dist, long long cells) {
            const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (p < cells) {
                dist[p] = hit[7 * p + 3];
            }
        }

        // Level 1 from the cells, level l from the blocks of level l - 1 (the four children's extended blocks together are the extended block).
        __global__ void level_kernel(const float* dist, const float2* below, float2* out, int w, int h, int l) {
            const int lw = (w + (1 << l) - 1) >> l, lh = (h + (1 << l) - 1) >> l;
            const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (n >= lw * lh) {
                return;
            }
            const int bx = n % lw, by = n / lw;
            float lo = INF, hi = -INF;
            if (l == 1) {
                const int xa = bx << 1, ya = by << 1, xb = min(w - 1, xa + 2), yb = min(h - 1, ya + 2);
                for (int y = ya; y <= yb; ++y) {
                    for (int x = xa; x <= xb; ++x) {
                        lo = fminf(lo, dist[y * w + x]);
                        hi = fmaxf(hi, dist[y * w + x]);
                    }
                }
            } else {
                const int pw = (w + (1 << (l - 1)) - 1) >> (l - 1), ph = (h + (1 << (l - 1)) - 1) >> (l - 1);
                for (int k = 0; k < 4; ++k) {
                    const int cx = 2 * bx + (k & 1), cy = 2 * by + (k >> 1);
                    if (cx < pw && cy < ph) {
                        const float2 r = below[cy * pw + cx];
                        lo = fminf(lo, r.x);
                        hi = fmaxf(hi, r.y);
                    }
                }
            }
            out[n] = make_float2(lo, hi);
        }

    }  // namespace

    std::size_t build_distance_levels(SceneView* scene, const std::vector<int>& view_i, const std::vector<int>& cell_first) {
        const int views = static_cast<int>(view_i.size() / 5);
        long long cells = 0;
        std::vector<int> first(static_cast<std::size_t>(views) * WALK_LEVELS, 0);
        long long blocks = 0;
        for (int v = 0; v < views; ++v) {
            const int w = view_i[5 * v + 1], h = view_i[5 * v + 2];
            if (w > 16384 || h > 16384) {
                throw std::runtime_error("a map's view is wider than 16384 cells: the walk's levels do not hold it");
            }
            cells = std::max<long long>(cells, static_cast<long long>(cell_first[v]) + static_cast<long long>(w) * h);
            for (int l = 1; l == 1 || (1 << (l - 1)) < std::max(w, h); ++l) {
                first[static_cast<std::size_t>(v) * WALK_LEVELS + l] = static_cast<int>(blocks);
                blocks += static_cast<long long>((w + (1 << l) - 1) >> l) * ((h + (1 << l) - 1) >> l);
            }
        }
        if (blocks >= (1LL << 31)) {
            throw std::runtime_error("the maps' levels hold 2^31 blocks at most");
        }
        float* dist = device_array<float>(static_cast<std::size_t>(std::max<long long>(cells, 1)));
        float2* levels = device_array<float2>(static_cast<std::size_t>(std::max<long long>(blocks, 1)));
        int* d_first = device_array<int>(std::max<std::size_t>(first.size(), 1));
        cudaMemcpy(d_first, first.data(), first.size() * sizeof(int), cudaMemcpyHostToDevice);
        if (cells > 0) {
            copy_distance_kernel<<<static_cast<unsigned>((cells + 255) / 256), 256>>>(scene->lhit_f, dist, cells);
        }
        for (int v = 0; v < views; ++v) {
            const int w = view_i[5 * v + 1], h = view_i[5 * v + 2];
            const float* view_dist = dist + cell_first[v];
            for (int l = 1; l == 1 || (1 << (l - 1)) < std::max(w, h); ++l) {
                const int n = ((w + (1 << l) - 1) >> l) * ((h + (1 << l) - 1) >> l);
                const float2* below = l > 1 ? levels + first[static_cast<std::size_t>(v) * WALK_LEVELS + l - 1] : nullptr;
                level_kernel<<<(n + 127) / 128, 128>>>(view_dist, below, levels + first[static_cast<std::size_t>(v) * WALK_LEVELS + l], w, h, l);
            }
        }
        cudaDeviceSynchronize();
        scene->ldist = dist;
        scene->lmm = levels;
        scene->lmm_first = d_first;
        return static_cast<std::size_t>(cells) * sizeof(float) + static_cast<std::size_t>(blocks) * sizeof(float2);
    }

}  // namespace bcu
