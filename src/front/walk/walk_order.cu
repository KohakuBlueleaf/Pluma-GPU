// The walks' end on the device (order_exits, declared in walked_run.hpp): each in-entry's exits numbered by starting
// line, then key, whatever the order the threads made them in, and the lines' counts made the in-entry's running sums.
// A starting line's exits are few (one in most scenes, some tens at most): each exit goes to its line's places, then
// each in-entry's lines' exits are sorted by key where they lie.
#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>

#include "../device_memory.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;

        // By in-entry: its lines' exits, passes and blocks made running sums, and its exits counted.
        __global__ void sum_lines(Run R, int* exits_of) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e >= R.entries) {
                return;
            }
            int exits = 0, passes = 0, blocks = 0;
            for (int li = R.line_start[e]; li < R.line_start[e + 1]; ++li) {
                exits += R.exits_after[li];
                passes += R.passes_after[li];
                blocks += R.blocks_after[li];
                R.exits_after[li] = exits;
                R.passes_after[li] = passes;
                R.blocks_after[li] = blocks;
            }
            R.ledgers[e].exits = exits;
            exits_of[e] = exits;
        }

        // By exit (the threads of the exits' room, those below the count the walks made): one of its starting line's
        // places in the in-entry's order (the line's exits in the order they reach it; numbered_exits sorts them).
        __global__ void place_exits(Run R, const int* entry_first, int* taken, int* order) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= static_cast<long long>(min(*R.exit_count, R.exit_capacity))) {
                return;
            }
            const Exit& x = R.exits[k];
            const int before = x.line > R.line_start[x.entry] ? R.exits_after[x.line - 1] : 0;
            order[entry_first[x.entry] + before + atomicAdd(&taken[x.line], 1)] = static_cast<int>(k);
        }

        // By in-entry: each line's exits sorted by key (exits of one key in the order they were made), numbered in
        // the in-entry, and the weight its lines' exits landed so far, exit after exit.
        __global__ void number_exits(Run R, int* order, const int* entry_first) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e >= R.entries) {
                return;
            }
            V3 landed{0.0f, 0.0f, 0.0f};
            const int first = entry_first[e];
            int x = first;
            for (int li = R.line_start[e]; li < R.line_start[e + 1]; ++li) {
                const int end = first + R.exits_after[li];
                for (int i = x + 1; i < end; ++i) {
                    const int k = order[i];
                    const std::uint64_t key = R.exits[k].key;
                    int j = i;
                    for (; j > x; --j) {
                        const int o = order[j - 1];
                        const std::uint64_t other = R.exits[o].key;
                        if (other < key || (other == key && o < k)) {
                            break;
                        }
                        order[j] = o;
                    }
                    order[j] = k;
                }
                for (; x < end; ++x) {
                    Exit& ex = R.exits[order[x]];
                    ex.seq = x - first;
                    landed = {landed.x + ex.weight.x, landed.y + ex.weight.y, landed.z + ex.weight.z};
                }
                R.landed_after[li] = landed;
            }
        }

        int blocks_of(long long n) {
            return static_cast<int>(std::max<long long>(1, (n + THREADS - 1) / THREADS));
        }

        // The scratch: the in-entries' exits and first exits, the lines' places taken, the exits' order, the scan's.
        struct OrderLayout {
            Layout layout;
            std::size_t at_exits = 0, at_taken = 0, at_first = 0, at_order = 0, at_temp = 0;
            OrderLayout(std::size_t entries, std::size_t lines, std::size_t room) {
                std::size_t scan_bytes = 0;
                check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, static_cast<int*>(nullptr),
                                                    static_cast<int*>(nullptr), entries + 1),
                      "the exits' scan");
                at_exits = layout.place<int>(entries + 1);
                at_taken = layout.place<int>(lines);
                at_first = layout.place<int>(entries + 1);
                at_order = layout.place<int>(room);
                at_temp = layout.place<char>(scan_bytes);
            }
        };

    }  // namespace

    std::size_t order_bytes(std::size_t entries, std::size_t lines, std::size_t room) {
        return OrderLayout(entries, lines, room).layout.size;
    }

    std::size_t order_exits(const Run& run, std::size_t lines, std::size_t room, cudaStream_t s) {
        const std::size_t n = room;
        const std::size_t n_e = static_cast<std::size_t>(run.entries);
        const OrderLayout o(n_e, lines, n);
        // Ordered on the stream (cudaFree would wait for the whole device), from the device's pool.
        kept_pool();
        char* b = nullptr;
        check(cudaMallocAsync(reinterpret_cast<void**>(&b), o.layout.size, s), "cudaMallocAsync");
        int* exits_of = reinterpret_cast<int*>(b + o.at_exits);
        int* taken = reinterpret_cast<int*>(b + o.at_taken);
        int* entry_first = reinterpret_cast<int*>(b + o.at_first);
        int* order = reinterpret_cast<int*>(b + o.at_order);
        std::size_t bytes = o.layout.size - o.at_temp;
        const long long m = static_cast<long long>(n);
        // The last in-entry's count (the scan's total) and the lines' places taken, from nothing.
        const std::size_t from = o.at_exits + n_e * sizeof(int);
        check(cudaMemsetAsync(b + from, 0, o.at_taken + lines * sizeof(int) - from, s), "cudaMemset");
        sum_lines<<<blocks_of(static_cast<long long>(n_e)), THREADS, 0, s>>>(run, exits_of);
        check(cub::DeviceScan::ExclusiveSum(b + o.at_temp, bytes, exits_of, entry_first, n_e + 1, s),
              "the exits' scan");
        if (n > 0) {
            place_exits<<<blocks_of(m), THREADS, 0, s>>>(run, entry_first, taken, order);
        }
        number_exits<<<blocks_of(static_cast<long long>(n_e)), THREADS, 0, s>>>(run, order, entry_first);
        check(cudaGetLastError(), "the exits' order");
        check(cudaFreeAsync(b, s), "cudaFreeAsync");
        return o.layout.size;
    }

}  // namespace bolt::device_walk
