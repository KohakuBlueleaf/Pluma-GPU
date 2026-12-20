// What the host sides of the interface's kernels share (private to frontend/triangles/optix): typed room of the pool,
// counts and their running sums, a value brought down, arrays sent up in one block, the chosen of a list.
#pragma once
#include <cstring>
#include <utility>
#include <vector>

#include "bolt/core/frame.hpp"
#include "device_memory.hpp"
#include "walk/walk_arrays.hpp"

namespace bolt {

    namespace device_table {
        void running_sums(int* counts, int* first, int n, cudaStream_t s);
    }
    namespace device_pieces {
        void sort_pairs(unsigned long long* keys, unsigned long long* sorted, int* values, int* sorted_values,
                        int count, int bits, cudaStream_t s);
    }

    namespace device_steps {

        // Two places in other lists.
        struct Two {
            int a, b;
        };

        // The elements whose flag is not 0, in order, to `out`; `count` (on the device) how many.
        void chosen(const Two* in, const char* flags, Two* out, int* count, int n, cudaStream_t s);
        // The numbers below n whose flag is not 0.
        void chosen_numbers(const char* flags, int* out, int* count, int n, cudaStream_t s);
        // The counts' sum, which an int may not hold.
        long long sum_of(const int* counts, int n, cudaStream_t s);

        inline device_walk::V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }
        // The least number of bits that write every number below n.
        inline int bits_of(long long n) {
            int bits = 1;
            while ((1LL << bits) < n) {
                ++bits;
            }
            return bits;
        }
        template <class T> T* room(device_walk::PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        inline void empty(void* at, std::size_t bytes, cudaStream_t s) {
            device_walk::check(cudaMemsetAsync(at, 0, bytes, s), "counts emptied");
        }
        // The running sums of n counts (room for one more), the sum of all at first[n].
        inline void summed(int* counts, int* first, int n, cudaStream_t s) {
            empty(counts + n, sizeof(int), s);
            device_table::running_sums(counts, first, n + 1, s);
        }
        template <class T> T down(const T* from, cudaStream_t s, const char* what) {
            T value;
            device_walk::check(cudaMemcpyAsync(&value, from, sizeof value, cudaMemcpyDeviceToHost, s), what);
            device_walk::check(cudaStreamSynchronize(s), what);
            return value;
        }

        // Places the given arrays in one block of the host and copies it up.
        struct Upload {
            device_walk::Layout layout;
            std::vector<char> host;
            std::vector<std::pair<std::size_t, std::pair<const void*, std::size_t>>> parts;
            template <class T> std::size_t place(const std::vector<T>& v) {
                const std::size_t at = layout.place<T>(v.size());
                parts.push_back({at, {v.data(), v.size() * sizeof(T)}});
                return at;
            }
            void send(device_walk::PoolBlock& block, cudaStream_t s, const char* what) {
                host.resize(layout.size);
                for (const auto& [at, from] : parts) {
                    if (from.second > 0) {
                        std::memcpy(host.data() + at, from.first, from.second);
                    }
                }
                block.allocate(layout.size);
                device_walk::check(cudaMemcpyAsync(block.data, host.data(), layout.size, cudaMemcpyHostToDevice, s),
                                   what);
            }
        };

    }  // namespace device_steps

}  // namespace bolt
