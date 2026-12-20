// The hash table stores only observation/corner ordinals. A collision is
// resolved against immutable input coordinates. Stable radix sorting by the
// final slot groups each node's contributions in original camera order.
#include "read2_buffer.cuh"
#include "backend/read/spatial/flight_batch.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <bit>

namespace bolt::read2 {
    namespace {
        __global__ void assign(const Observation* in, int m, int* slots, unsigned mask, unsigned* groups, int* ids) {
            int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= m)
                return;
            ids[j] = j;
            groups[j] = ~0u;
            const Observation& a = in[j / 8];
            if (a.cell < 0 || !(weight(a, j % 8) > 0))
                return;
            NodeKey target = key(a, j % 8);
            unsigned slot = target.hash() & mask;
            for (;;) {
                int prior = atomicCAS(slots + slot, -1, j);
                if (prior < 0 || key(in[prior / 8], prior % 8) == target)
                    break;
                slot = (slot + 1) & mask;
            }
            groups[j] = slot;
        }
        __global__ void reduce_nodes(const Observation* in, int m, const unsigned* groups, const int* ids,
                                     Colour* response, Counts* counts) {
            int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= m)
                return;
            const unsigned slot = groups[j];
            if (slot == ~0u || (j && groups[j - 1] == slot))
                return;
            Moment accum{};
            int end = j;
            do {
                int i = ids[end++];
                const Observation& a = in[i / 8];
                accum.deposit(a, weight(a, i % 8));
            } while (end < m && groups[end] == slot);
            response[slot] = accum.response();
            atomicAdd(&counts->links, end - j);
            atomicAdd(&counts->nodes, 1);
        }
        __global__ void interpolate(const Observation* in, int n, const unsigned* groups, const Colour* response,
                                    Colour* output) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            Colour c{};
            for (int k = 0; k < 8; ++k) {
                unsigned slot = groups[8 * i + k];
                if (slot != ~0u)
                    c = c + weight(in[i], k) * response[slot];
            }
            output[i] = c;
        }
    }  // namespace

    Counts correct_device(const Observation* host, int n, Colour* correction) {
        const int m = 8 * n;
        const unsigned cap = std::bit_ceil(2u * m);
        Buffer<Observation> in;
        Buffer<int> slots, ids, order;
        Buffer<unsigned> groups, sorted;
        Buffer<Colour> response, output;
        Buffer<Counts> counts;
        Buffer<char> scratch;
        in.upload(host, n);
        slots.reserve(cap);
        ids.reserve(m);
        order.reserve(m);
        groups.reserve(m);
        sorted.reserve(m);
        response.reserve(cap);
        output.reserve(n);
        counts.reserve(1);
        check(cudaMemset(slots.p, 0xff, cap * sizeof(int)));
        check(cudaMemset(counts.p, 0, sizeof(Counts)));
        measure("assign", assign, (m + 127) / 128, 128, nullptr, [&] {
            assign<<<(m + 127) / 128, 128>>>(in.p, m, slots.p, cap - 1, groups.p, ids.p);
        });
        check(cudaGetLastError());
        size_t bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, groups.p, sorted.p, ids.p, order.p, m));
        scratch.reserve(bytes);
        check(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, groups.p, sorted.p, ids.p, order.p, m));
        measure("reduce_nodes", reduce_nodes, (m + 127) / 128, 128, nullptr, [&] {
            reduce_nodes<<<(m + 127) / 128, 128>>>(in.p, m, sorted.p, order.p, response.p, counts.p);
        });
        check(cudaGetLastError());
        measure("interpolate", interpolate, (n + 127) / 128, 128, nullptr, [&] {
            interpolate<<<(n + 127) / 128, 128>>>(in.p, n, groups.p, response.p, output.p);
        });
        check(cudaGetLastError());
        output.download(correction, n);
        Counts total{};
        counts.download(&total, 1);
        return total;
    }
}  // namespace bolt::read2
