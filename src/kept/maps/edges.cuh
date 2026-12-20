#pragma once
#include "bolt/core/keyed.hpp"

namespace bolt::read2 {
    namespace {
        __device__ bool same_vertex(Vec3 a, Vec3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        __device__ uint64_t vertex_hash(Vec3 p) {
            // Equal endpoints must hash together, including +/-0.
            const auto bits = [](Real v) { return v == 0 ? 0u : __float_as_uint(v); };
            return mix64(bits(p.x) ^ mix64(bits(p.y) ^ mix64(bits(p.z))));
        }
        __global__ void insert_edges(const Flat* flat, int n, int mask, int* heads, int* next, int* slots) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e >= n)
                return;
            const auto& w = flat[e / 3].w;
            Vec3 a = w[e % 3], b = w[(e + 1) % 3];
            const int slot = same_vertex(a, b) ? -1 : int((vertex_hash(a) ^ vertex_hash(b)) & mask);
            slots[e] = slot;
            if (slot >= 0)
                next[e] = atomicExch(heads + slot, e);
        }
        __global__ void match_edges(const Flat* flat, int n, const int* heads, const int* next, const int* slots,
                                    int* adjacency, int* counts) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e >= n)
                return;
            adjacency[e] = -1;
            if (slots[e] < 0)
                return;
            atomicAdd(counts, 1);
            const auto& w = flat[e / 3].w;
            Vec3 a = w[e % 3], b = w[(e + 1) % 3];
            int other = -1;
            for (int h = heads[slots[e]]; h >= 0; h = next[h]) {
                if (h == e)
                    continue;
                const auto& v = flat[h / 3].w;
                Vec3 x = v[h % 3], y = v[(h + 1) % 3];
                if (same_vertex(a, x) && same_vertex(b, y))
                    return;
                if (same_vertex(a, y) && same_vertex(b, x)) {
                    if (other >= 0)
                        return;
                    other = h / 3;
                }
            }
            if (other >= 0) {
                adjacency[e] = other;
                atomicAdd(counts + 1, 1);
            }
        }
    }
}  // namespace bolt::read2
