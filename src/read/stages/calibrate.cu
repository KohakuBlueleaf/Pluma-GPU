// The calibration of the Flight reader's repetition (backend/read/spatial/transport.cpp compose_broad). Each sample of a repetition stands on the
// eight nodes of its lattice cube with the trilinear weights; a node sums the samples' area weight, its square, the area weight times the complement
// row F and times the difference d = continuation - F (and its square); a node's response shrinks the observed bias by its trust; each sample takes
// the weighted responses of its eight nodes and adds response x F to its value. Design: the unit is the lattice cube. A warp takes a block of 8 x 4 pixels, which mostly
// stand in one or two cubes; the lanes that share a cube add their eight corners' sums first, and the first lane of each cube makes the cube's entry in a hash table of
// cubes and the entries of its corners' nodes in a hash table of nodes, then adds the sums to the nodes with one atomic add a sum and corner. No list of entries, no
// sort. The sums are single precision, added in any order (docs/design.md 3, "Calibration").
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "src/read/physics/barrier.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/scene.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        constexpr int BOUNDS = 12;  // the lattice index ranges and counts the first kernel gathers (min and max of the three axes, cell, chart, valid, entries)

        BCU_FN bool nonnegative(float4 c) { return c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && isfinite(fmaxf(c.x, fmaxf(c.y, c.z))); }

        // The lattice cube of a sample: the index of its corner 0 and the fractions (transport.cpp visit). False where a coordinate is not a lattice index.
        BCU_FN bool cube_of(const SceneView& scene, int cell, int chart, float4 local, float pitch, int j[3], float fraction[3]) {
            float x[3];
            sample_lattice(scene, cell, chart, local, pitch, x);
            for (int d = 0; d < 3; ++d) {
                if (!(fabsf(x[d]) < 1073741823.0f)) {
                    return false;
                }
                j[d] = static_cast<int>(floorf(x[d]));
                fraction[d] = x[d] - static_cast<float>(j[d]);
            }
            return true;
        }

        // A sample counts where it has an area weight, its cell a step, and a non-negative continuation (the CPU drops the others from the calibration).
        __global__ void validate_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ SampleSet samples, int count, int* bounds) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count || samples.cell[i] < 0) {
                return;
            }
            const int cell = samples.cell[i];
            const float4 local = samples.local[i];
            const float pitch = scene.cell_pitch[cell];
            int j[3];
            float fraction[3];
            if (!(local.w > 0.0f && pitch > 0.0f) || !nonnegative(samples.continuation[i]) || !cube_of(scene, cell, samples.chart[i], local, pitch, j, fraction)) {
                samples.cell[i] = -1;
                return;
            }
            for (int d = 0; d < 3; ++d) {
                atomicMin(bounds + 2 * d, j[d]);
                atomicMax(bounds + 2 * d + 1, j[d] + 1);
            }
            atomicMax(bounds + 6, cell);
            atomicMax(bounds + 7, samples.chart[i]);
            atomicAdd(bounds + 8, 1);
        }

        // The mixed-radix key of a node: (cell, chart, lattice index) with the ranges of the repetition's samples.
        struct KeyRanges {
            std::uint64_t charts, rx, ry, rz;
            int low[3];
            std::uint64_t sentinel;
        };

        BCU_FN std::uint64_t node_key(const KeyRanges& r, int cell, int chart, int a, int b, int c) {
            return ((((static_cast<std::uint64_t>(cell) * r.charts + static_cast<std::uint64_t>(chart)) * r.rx + static_cast<std::uint64_t>(a - r.low[0])) * r.ry +
                     static_cast<std::uint64_t>(b - r.low[1])) * r.rz + static_cast<std::uint64_t>(c - r.low[2]));
        }

        // The weight of corner k of the cube with the fractions f (0 where a fraction is 0 for a corner that takes it).
        BCU_FN float corner_weight(const float f[3], int k) {
            float w = 1.0f;
            for (int d = 0; d < 3; ++d) {
                w *= (k & (1 << d)) != 0 ? f[d] : 1.0f - f[d];
            }
            return w;
        }

        // A node's sums: mass, mass2, F (3), d (3), d^2 (3), then its response (3): 15 floats.
        constexpr int NODE = 15;
        constexpr int SUMS = 11;  // the sums an entry adds (the first 11 of the node's floats)

        // The warp's block of pixels: TILE_W x TILE_H (8 x 4).
        constexpr int TILE_W = 8, TILE_H = 4;

        // The open hash tables (linear probing, a power of two of places): the key of an empty place is all ones. The cubes' table holds the eight node places of each cube (-1: none),
        // the nodes' the sums. A table that takes more than half of its places sets `full` and the host makes both larger and does the pass again.
        constexpr std::uint64_t EMPTY = ~std::uint64_t(0);

        struct Tables {
            std::uint64_t* cube_keys;
            int* cube_nodes;  // 8 a place
            std::uint64_t* node_keys;
            float* node_sums;  // NODE a place
            unsigned mask;     // places - 1
            int* counts;       // [0] cubes, [1] nodes, [2] full
        };

        BCU_FN std::uint64_t hash_of(std::uint64_t k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdull;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ull;
            k ^= k >> 33;
            return k;
        }

        // The place of `key` in the table (made if there was none); -1 where the table is full.
        __device__ int table_place(std::uint64_t* keys, unsigned mask, std::uint64_t key, int* count, int* full) {
            unsigned at = static_cast<unsigned>(hash_of(key)) & mask;
            for (unsigned probe = 0; probe <= mask; ++probe) {
                if (*reinterpret_cast<volatile int*>(full) != 0) {
                    return -1;
                }
                const std::uint64_t before = atomicCAS(reinterpret_cast<unsigned long long*>(keys + at), EMPTY, key);
                if (before == EMPTY) {
                    if (atomicAdd(count, 1) + 1 > static_cast<int>((mask + 1) / 2)) {
                        *reinterpret_cast<volatile int*>(full) = 1;
                    }
                    return static_cast<int>(at);
                }
                if (before == key) {
                    return static_cast<int>(at);
                }
                at = (at + 1) & mask;
            }
            return -1;
        }

        // The place of a key that is there.
        __device__ int table_find(const std::uint64_t* keys, unsigned mask, std::uint64_t key) {
            unsigned at = static_cast<unsigned>(hash_of(key)) & mask;
            for (unsigned probe = 0; probe <= mask; ++probe) {
                const std::uint64_t k = keys[at];
                if (k == key) {
                    return static_cast<int>(at);
                }
                if (k == EMPTY) {
                    return -1;
                }
                at = (at + 1) & mask;
            }
            return -1;
        }

        // The sums an entry adds to its node (corner k of the sample's cube; the 12th number is 1 where the corner takes the sample, the others are 0 where it does not).
        __device__ void entry_sums(const SampleSet& samples, int i, int k, const float fraction[3], float v[SUMS + 1]) {
            const float cw = corner_weight(fraction, k);
            const float a = samples.local[i].w * cw;
            const float4 f = samples.field[i], c = samples.continuation[i];
            const float F[3] = {f.x, f.y, f.z}, V[3] = {c.x, c.y, c.z};
            v[0] = a;
            v[1] = a * a;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const float d = a * (V[ch] - F[ch]);
                v[2 + ch] = a * F[ch];
                v[5 + ch] = d;
                v[8 + ch] = d * d;
            }
            v[SUMS] = cw > 0.0f ? 1.0f : 0.0f;
        }

        // The lane of the q-th (from 0) set bit of a lane mask.
        __device__ __forceinline__ int lane_of_rank(unsigned mask, int q) {
            for (int t = 0; t < q; ++t) {
                mask &= mask - 1u;
            }
            return __ffs(static_cast<int>(mask)) - 1;
        }

        // A warp takes a TILE_W x TILE_H block of the picture's pixels (a lane a pixel). The lanes that stand in the same cube add the sums of each corner in a tree over their
        // ranks (the same steps for the whole warp), the first lane of the cube finds its places and adds the sums to its nodes' with one atomic add a sum.
        __global__ void accumulate_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ SampleSet samples, int width, int height, const __grid_constant__ KeyRanges ranges,
                                          const __grid_constant__ Tables t, int tiles_x, int tiles_y) {
            const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
            if (warp >= tiles_x * tiles_y) {
                return;  // (whole warps only)
            }
            const int x = (warp % tiles_x) * TILE_W + (lane % TILE_W), y = (warp / tiles_x) * TILE_H + lane / TILE_W;
            const int i = y * width + x;
            bool here = x < width && y < height && samples.cell[i] >= 0;
            int j[3] = {0, 0, 0};
            float fraction[3] = {0.0f, 0.0f, 0.0f};
            std::uint64_t key = EMPTY;
            if (here) {
                cube_of(scene, samples.cell[i], samples.chart[i], samples.local[i], scene.cell_pitch[samples.cell[i]], j, fraction);
                key = node_key(ranges, samples.cell[i], samples.chart[i], j[0], j[1], j[2]);
            }
            const unsigned same = __match_any_sync(0xffffffffu, key);
            const int rank = __popc(same & ((1u << lane) - 1u)), count = __popc(same);
            int most = here ? count : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
            }
            int cube = -1;
            if (here && rank == 0) {
                cube = table_place(t.cube_keys, t.mask, key, t.counts, t.counts + 2);
            }
#pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                float v[SUMS + 1];
                for (int c = 0; c <= SUMS; ++c) {
                    v[c] = 0.0f;
                }
                if (here) {
                    entry_sums(samples, i, k, fraction, v);
                }
                for (int step = 1; step < most; step <<= 1) {
                    const bool take = rank % (2 * step) == 0 && rank + step < count;
                    const int from = take ? lane_of_rank(same, rank + step) : lane;
#pragma unroll
                    for (int c = 0; c <= SUMS; ++c) {
                        const float other = __shfl_sync(0xffffffffu, v[c], from);
                        v[c] += take ? other : 0.0f;
                    }
                }
                if (here && rank == 0 && cube >= 0 && v[SUMS] > 0.0f) {
                    const int node = table_place(t.node_keys, t.mask,
                                                 node_key(ranges, samples.cell[i], samples.chart[i], j[0] + (k & 1), j[1] + ((k >> 1) & 1), j[2] + ((k >> 2) & 1)), t.counts + 1, t.counts + 2);
                    if (node >= 0) {
                        t.cube_nodes[8 * cube + k] = node;
                        float* out = t.node_sums + static_cast<long long>(NODE) * node;
#pragma unroll
                        for (int c = 0; c < SUMS; ++c) {
                            atomicAdd(out + c, v[c]);
                        }
                    }
                }
            }
        }

        // BroadNode::response: the trust of the node's observed bias and its response (the bias over the field), shrunk to zero for a noisy node.
        __global__ void response_kernel(const __grid_constant__ Tables t) {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i > t.mask || t.node_keys[i] == EMPTY) {
                return;
            }
            float* s = t.node_sums + static_cast<long long>(NODE) * i;
            float power = 0.0f, noise = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                power += s[5 + ch] * s[5 + ch];
                noise += s[8 + ch];
            }
            const float mass = s[0];
            const float trust = power > noise && mass * mass > s[1] ? (power - noise) / power : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const float field = s[2 + ch];
                s[11 + ch] = field > 0.0f ? trust * s[5 + ch] / field : 0.0f;
            }
        }

        __global__ void correct_kernel(const __grid_constant__ SceneView scene, const __grid_constant__ SampleSet samples, int count, const __grid_constant__ KeyRanges ranges, const __grid_constant__ Tables t,
                                       float4* result) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count || samples.cell[i] < 0) {
                return;
            }
            int j[3];
            float fraction[3];
            cube_of(scene, samples.cell[i], samples.chart[i], samples.local[i], scene.cell_pitch[samples.cell[i]], j, fraction);
            const int cube = table_find(t.cube_keys, t.mask, node_key(ranges, samples.cell[i], samples.chart[i], j[0], j[1], j[2]));
            float correction[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 8 && cube >= 0; ++k) {
                const float w = corner_weight(fraction, k);
                const int node = t.cube_nodes[8 * cube + k];
                if (!(w > 0.0f) || node < 0) {
                    continue;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    correction[ch] += w * t.node_sums[static_cast<long long>(NODE) * node + 11 + ch];
                }
            }
            const float4 f = samples.field[i], r = result[i];
            const float4 sum = make_float4(r.x + correction[0] * f.x, r.y + correction[1] * f.y, r.z + correction[2] * f.z, r.w);
            if (nonnegative(sum)) {
                result[i] = sum;
            }
        }

        // The places of the two tables for `count` samples: a quarter of the samples' count, a power of two, at least 1024 (the nodes of a picture are far fewer than its pixels; a table
        // that fills is made four times larger).
        unsigned places_for(int count) {
            unsigned places = 1024;
            while (places < static_cast<unsigned>(std::max(count, 1)) / 4u) {
                places *= 2;
            }
            return places;
        }

        std::size_t tables_bytes(unsigned places) {
            return static_cast<std::size_t>(places) * (sizeof(std::uint64_t) + 8 * sizeof(int) + sizeof(std::uint64_t) + NODE * sizeof(float)) + 4 * 256;
        }

    }  // namespace

    std::size_t calibration_scratch_bytes(int count) { return 256 * 4 + tables_bytes(places_for(count)); }

    CalibrationStats run_calibration(const SceneView& scene, const SampleSet& samples, float4* result, int width, int height, char* scratch, std::size_t scratch_bytes, cudaStream_t stream) {
        CalibrationStats stats{};
        const int count = width * height;
        std::size_t at = 0;
        const auto carve = [&](std::size_t bytes) {
            at = (at + 255) & ~static_cast<std::size_t>(255);
            void* p = scratch + at;
            at += bytes;
            if (at > scratch_bytes) {
                throw std::runtime_error("the calibration was given less memory than it needs");
            }
            return p;
        };
        int* bounds = static_cast<int*>(carve(BOUNDS * sizeof(int)));
        int init[BOUNDS] = {0x7fffffff, -0x7fffffff, 0x7fffffff, -0x7fffffff, 0x7fffffff, -0x7fffffff, 0, 0, 0, 0, 0, 0};
        cudaMemcpyAsync(bounds, init, sizeof init, cudaMemcpyHostToDevice, stream);
        validate_kernel<<<(count + 255) / 256, 256, 0, stream>>>(scene, samples, count, bounds);
        int b[BOUNDS];
        cudaMemcpyAsync(b, bounds, sizeof b, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        stats.samples = b[8];
        if (b[8] == 0) {
            return stats;
        }
        // The key is the mixed radix of (cell, chart, a, b, c) over the ranges of this repetition; it must fit 62 bits.
        KeyRanges ranges{};
        ranges.charts = static_cast<std::uint64_t>(b[7]) + 1;
        ranges.rx = static_cast<std::uint64_t>(static_cast<long long>(b[1]) - b[0]) + 1;
        ranges.ry = static_cast<std::uint64_t>(static_cast<long long>(b[3]) - b[2]) + 1;
        ranges.rz = static_cast<std::uint64_t>(static_cast<long long>(b[5]) - b[4]) + 1;
        ranges.low[0] = b[0];
        ranges.low[1] = b[2];
        ranges.low[2] = b[4];
        const unsigned __int128 total = static_cast<unsigned __int128>(b[6] + 1) * ranges.charts * ranges.rx * ranges.ry * ranges.rz;
        if (total >= (static_cast<unsigned __int128>(1) << 62)) {
            throw std::runtime_error("refused: the calibration's lattice cubes of the picture are too many for a 62 bit node key");
        }
        ranges.sentinel = static_cast<std::uint64_t>(total);
        stats.entries = 8 * count;
        const int tiles_x = (width + TILE_W - 1) / TILE_W, tiles_y = (height + TILE_H - 1) / TILE_H;
        // The tables: in the scratch memory at first; larger ones (a table that took more than half of its places) from the device.
        unsigned places = places_for(count);
        char* own = nullptr;
        std::size_t own_bytes = 0;
        Tables t{};
        int counts_host[3] = {};
        for (;;) {
            char* base = nullptr;
            if (own == nullptr && tables_bytes(places) + ((at + 255) & ~static_cast<std::size_t>(255)) <= scratch_bytes) {
                base = static_cast<char*>(carve(tables_bytes(places)));
            } else {
                if (own != nullptr) {
                    device_free(own, own_bytes);
                }
                own_bytes = tables_bytes(places);
                own = static_cast<char*>(device_alloc(own_bytes));
                base = own;
            }
            std::size_t off = 0;
            const auto part = [&](std::size_t bytes) {
                void* p = base + off;
                off = (off + bytes + 255) & ~static_cast<std::size_t>(255);
                return p;
            };
            t.mask = places - 1;
            t.cube_keys = static_cast<std::uint64_t*>(part(sizeof(std::uint64_t) * places));
            t.cube_nodes = static_cast<int*>(part(8 * sizeof(int) * places));
            t.node_keys = static_cast<std::uint64_t*>(part(sizeof(std::uint64_t) * places));
            t.node_sums = static_cast<float*>(part(NODE * sizeof(float) * places));
            t.counts = static_cast<int*>(part(3 * sizeof(int)));
            cudaMemsetAsync(t.cube_keys, 0xff, sizeof(std::uint64_t) * places, stream);
            cudaMemsetAsync(t.cube_nodes, 0xff, 8 * sizeof(int) * places, stream);
            cudaMemsetAsync(t.node_keys, 0xff, sizeof(std::uint64_t) * places, stream);
            cudaMemsetAsync(t.node_sums, 0, NODE * sizeof(float) * places, stream);
            cudaMemsetAsync(t.counts, 0, 3 * sizeof(int), stream);
            accumulate_kernel<<<(tiles_x * tiles_y + 3) / 4, 128, 0, stream>>>(scene, samples, width, height, ranges, t, tiles_x, tiles_y);
            cudaMemcpyAsync(counts_host, t.counts, sizeof counts_host, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (counts_host[2] == 0) {
                break;
            }
            places *= 4;
        }
        stats.nodes = counts_host[1];
        response_kernel<<<(places + 255) / 256, 256, 0, stream>>>(t);
        correct_kernel<<<(count + 255) / 256, 256, 0, stream>>>(scene, samples, count, ranges, t, result);
        cudaStreamSynchronize(stream);
        if (own != nullptr) {
            device_free(own, own_bytes);
        }
        return stats;
    }

}  // namespace bcu
