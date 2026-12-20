#include "map_stream.cuh"
#include "deposit.hpp"
#include <cub/device/device_radix_sort.cuh>

namespace bolt::read2 {
    namespace {
        // Stable sort keeps line order for an entry. Recreate the original
        // block's rounding boundary before adding the next block's updates.
        __global__ void apply(const int* key, const Contribution* v, int m, Colour* field) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= m || (i && key[i - 1] == key[i]))
                return;
            const int slot = key[i];
            Colour sum = field[slot];
            do {
                const int block = v[i].block;
                Colour local{};
                do {
                    local = local + v[i].weight;
                    ++i;
                } while (i < m && key[i] == slot && v[i].block == block);
                sum = sum + local;
            } while (i < m && key[i] == slot);
            field[slot] = sum;
        }
    }
    void add_device(const std::vector<int>& keys, const std::vector<Contribution>& values, Colour** fields, size_t n) {
        if (keys.empty())
            return;
        MapStream queue;
        MapBuffer<int> in(queue), out(queue);
        MapBuffer<Contribution> v(queue), sorted(queue);
        MapBuffer<Colour> field(queue);
        MapBuffer<char> scratch(queue);
        const int m = int(keys.size());
        in.upload(keys.data(), m);
        v.upload(values.data(), m);
        out.reserve(m);
        sorted.reserve(m);
        field.reserve(4 * n);
        for (int j = 0; j < 4; ++j)
            check(cudaMemcpyAsync(field.p + n * j, fields[j], n * sizeof(Colour), cudaMemcpyHostToDevice, queue.stream));
        size_t bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, in.p, out.p, v.p, sorted.p, m, 0, 32, queue.stream));
        scratch.reserve(bytes);
        check(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, in.p, out.p, v.p, sorted.p, m, 0, 32, queue.stream));
        apply<<<(m + 127) / 128, 128, 0, queue.stream>>>(out.p, sorted.p, m, field.p);
        check(cudaGetLastError());
        for (int j = 0; j < 4; ++j)
            check(cudaMemcpyAsync(fields[j], field.p + n * j, n * sizeof(Colour), cudaMemcpyDeviceToHost, queue.stream));
        queue.sync();
    }
}  // namespace bolt::read2
