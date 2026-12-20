// The plane grouping's kernels. The test of two triangles is the host's (ownership.cpp, plane_groups), in its order.
#include <cuda_runtime.h>

#include <algorithm>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "group_arrays.hpp"

namespace bolt::device_group {

    namespace {

        constexpr int WIDTH = 128;

        struct V3 {
            Real x, y, z;
        };
        __device__ __forceinline__ V3 sub(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ Real magnitude(Real a) {
            return a < 0 ? -a : a;
        }
        __device__ __forceinline__ V3 at3(const Real* v, int i) {
            return {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
        }
        __device__ __forceinline__ V3 corner(const Arrays& in, int t, int k) {
            return at3(in.corners, 3 * t + k);
        }

        constexpr std::int64_t HALF = std::int64_t(1) << 20;
        __device__ __forceinline__ std::uint64_t pack(std::int64_t x, std::int64_t y, std::int64_t z) {
            return static_cast<std::uint64_t>(x + HALF) << 42 | static_cast<std::uint64_t>(y + HALF) << 21 |
                   static_cast<std::uint64_t>(z + HALF);
        }
        __device__ __forceinline__ std::uint64_t run_of(int cell, std::int64_t bin) {
            return static_cast<std::uint64_t>(cell) << 32 | static_cast<std::uint32_t>(bin + (std::int64_t(1) << 31));
        }
        // The window of offsets along a cell's m within which a triangle of the cell can take another, and the
        // width of the cell's bins (the second tolerance is for the rounding of the offsets).
        __device__ __forceinline__ Real window(const Arrays& in, int cell) {
            return 2 * in.tolerance + in.diagonal * in.spread[cell];
        }
        __device__ __forceinline__ std::int64_t bin_of(Real offset, Real width) {
            return static_cast<std::int64_t>(floorf(offset / width));
        }
        // The first place of sorted[0 .. n) not below key.
        __device__ __forceinline__ int lower(const std::uint64_t* sorted, int n, std::uint64_t key) {
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (sorted[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        __global__ void normal_kernel(Arrays in, int* order) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const V3 p0 = corner(in, i, 0), a = sub(corner(in, i, 1), p0), b = sub(corner(in, i, 2), p0);
            const V3 c = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
            const Real inverse = Real(1) / sqrtf(dot(c, c));
            const V3 m = {inverse * c.x, inverse * c.y, inverse * c.z};
            in.normals[3 * i] = m.x;
            in.normals[3 * i + 1] = m.y;
            in.normals[3 * i + 2] = m.z;
            in.keys[i] =
                pack(static_cast<std::int64_t>(floorf(m.x / in.grid)), static_cast<std::int64_t>(floorf(m.y / in.grid)),
                     static_cast<std::int64_t>(floorf(m.z / in.grid)));
            order[i] = i;
        }

        // flag[k]: 1 where sorted_keys[k] starts a new value.
        __global__ void head_kernel(const std::uint64_t* sorted_keys, int count, int* flag) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k < count) {
                flag[k] = k == 0 || sorted_keys[k] != sorted_keys[k - 1];
            }
        }
        __global__ void cell_kernel(Arrays in, const std::uint64_t* sorted_keys, const int* sorted, const int* number) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= in.triangles) {
                return;
            }
            const int cell = number[k] - 1;
            in.cell_of[sorted[k]] = cell;
            if (k == 0 || sorted_keys[k] != sorted_keys[k - 1]) {
                in.cell_key[cell] = sorted_keys[k];
                in.cell_first[cell] = sorted[k];
                in.spread[cell] = 0;
            }
        }
        __global__ void spread_kernel(Arrays in) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const int cell = in.cell_of[i];
            const V3 d = sub(at3(in.normals, i), at3(in.normals, in.cell_first[cell]));
            const Real value = sqrtf(dot(d, d));
            // The largest of non-negative reals: their bits order as they do.
            atomicMax(reinterpret_cast<int*>(in.spread + cell), __float_as_int(value));
        }
        __global__ void bin_kernel(Arrays in, std::uint64_t* keys, int* order) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const int cell = in.cell_of[i];
            const Real offset = dot(corner(in, i, 0), at3(in.normals, in.cell_first[cell]));
            keys[i] = run_of(cell, bin_of(offset, window(in, cell)));
            order[i] = i;
        }
        __global__ void run_kernel(Arrays in, const std::uint64_t* sorted_keys, const int* number) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= in.triangles) {
                return;
            }
            const int cell = static_cast<int>(sorted_keys[k] >> 32);
            if (k == 0 || sorted_keys[k] != sorted_keys[k - 1]) {
                in.run_key[number[k] - 1] = sorted_keys[k];
                in.run_start[number[k] - 1] = k;
                if (k == 0 || static_cast<int>(sorted_keys[k - 1] >> 32) != cell) {
                    in.cell_run[cell] = number[k] - 1;
                }
            }
            if (k == in.triangles - 1) {
                in.run_start[number[k]] = in.triangles;
                in.cell_run[cell + 1] = number[k];
            }
        }

        __device__ __forceinline__ int cell_at(const Arrays& in, std::uint64_t key) {
            const int at = lower(in.cell_key, in.cells, key);
            return at < in.cells && in.cell_key[at] == key ? at : -1;
        }
        // The cells a triangle of cell c can be taken from: those around its normal's cell and around the cells its
        // opposite normal can lie in.
        __global__ void near_kernel(Arrays in) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= in.cells) {
                return;
            }
            const std::uint64_t key = in.cell_key[c], mask = (std::uint64_t(1) << 21) - 1;
            const std::int64_t x = static_cast<std::int64_t>(key >> 42 & mask) - HALF,
                               y = static_cast<std::int64_t>(key >> 21 & mask) - HALF,
                               z = static_cast<std::int64_t>(key & mask) - HALF;
            int* near = in.near + static_cast<std::size_t>(c) * NEIGHBOURS;
            int n = 0;
            for (int a = -1; a <= 1; ++a) {
                for (int b = -1; b <= 1; ++b) {
                    for (int d = -1; d <= 1; ++d) {
                        const int at = cell_at(in, pack(x + a, y + b, z + d));
                        if (at >= 0) {
                            near[n++] = at;
                        }
                    }
                }
            }
            // index(-v) is -index(v) - 1, or -index(v) on a grid line.
            for (std::int64_t a = -x - 2; a <= -x + 1; ++a) {
                for (std::int64_t b = -y - 2; b <= -y + 1; ++b) {
                    for (std::int64_t d = -z - 2; d <= -z + 1; ++d) {
                        if (llabs(a - x) <= 1 && llabs(b - y) <= 1 && llabs(d - z) <= 1) {
                            continue;
                        }
                        const int at = cell_at(in, pack(a, b, d));
                        if (at >= 0) {
                            near[n++] = at;
                        }
                    }
                }
            }
            in.near_count[c] = n;
        }

        // The lanes of a warp that must want a longer step for it to be made, while the others have work without it.
        constexpr int TOGETHER = 16;

        // What a warp looks for together: for each of its lanes' triangles the smallest one that could take it.
        struct Looks {
            int triangle[32], seen[32], first[32], best[32];
        };

        // best[lane]: the smallest i > seen that could take the lane's triangle j and is not itself taken, j if there
        // is none. The warp's 32 lanes share out the cells to look in, of whichever triangle they are: a lane that has
        // ended a cell takes the next one. Every lane calls it, `asks` or not.
        __device__ void look(const Arrays& in, Looks& w, bool asks, int j, int seen) {
            const int lane = threadIdx.x & 31;
            const int mine = asks ? in.near_count[in.cell_of[j]] : 0;
            int upto = mine;
            for (int d = 1; d < 32; d *= 2) {
                const int before = __shfl_up_sync(~0U, upto, d);
                upto += lane >= d ? before : 0;
            }
            const int total = __shfl_sync(~0U, upto, 31);
            w.triangle[lane] = j;
            w.seen[lane] = seen;
            w.first[lane] = upto - mine;
            w.best[lane] = j;
            __syncwarp();
            int given = 0;
            // The lane's cell: whose it is, the runs left in it and the entries left in the run.
            int whose = 0, run = 0, runs_end = 0, entry = 0, entries_end = 0;
            std::uint64_t until = 0;
            V3 m, q0, q1, q2;
            for (;;) {
                const unsigned idle = __ballot_sync(~0U, entry >= entries_end && run >= runs_end);
                if (idle == ~0U && given >= total) {
                    return;
                }
                if (__popc(idle) >= TOGETHER && given < total) {
                    const int item = given + __popc(idle & ((1U << lane) - 1));
                    if ((idle >> lane & 1) != 0 && item < total) {
                        // The last lane whose cells start at or before the item has it: one without cells starts
                        // where the next does.
                        int lo = 0, hi = 32;
                        while (hi - lo > 1) {
                            const int mid = (lo + hi) / 2;
                            (w.first[mid] <= item ? lo : hi) = mid;
                        }
                        whose = lo;
                        const int t = w.triangle[whose];
                        const int c =
                            in.near[static_cast<std::size_t>(in.cell_of[t]) * NEIGHBOURS + item - w.first[whose]];
                        if (in.cell_first[c] < w.best[whose]) {
                            m = at3(in.normals, t);
                            q0 = corner(in, t, 0);
                            q1 = corner(in, t, 1);
                            q2 = corner(in, t, 2);
                            const Real width = window(in, c), offset = dot(q0, at3(in.normals, in.cell_first[c]));
                            until = run_of(c, bin_of(offset + width, width));
                            runs_end = in.cell_run[c + 1];
                            run = in.cell_run[c] + lower(in.run_key + in.cell_run[c], runs_end - in.cell_run[c],
                                                         run_of(c, bin_of(offset - width, width)));
                        }
                    }
                    given += __popc(idle);
                }
                for (int step = 0; step < 4; ++step) {
                    if (entry < entries_end) {
                        const int i = in.entries[entry++];
                        if (i >= w.best[whose]) {
                            entry = entries_end;  // the run's entries ascend
                        } else if (i > w.seen[whose] && in.state[i] < 0) {
                            const V3 mi = at3(in.normals, i), o = corner(in, i, 0);
                            if (magnitude(dot(m, mi)) >= in.least_dot &&
                                magnitude(dot(sub(q0, o), mi)) <= in.tolerance &&
                                magnitude(dot(sub(q1, o), mi)) <= in.tolerance &&
                                magnitude(dot(sub(q2, o), mi)) <= in.tolerance) {
                                atomicMin(&w.best[whose], i);
                                entry = entries_end;
                            }
                        }
                    } else if (run < runs_end) {
                        if (in.run_key[run] > until) {
                            run = runs_end;
                        } else {
                            entry = in.run_start[run];
                            entries_end = in.run_start[++run];
                            // Of a run looked through before, from the first after the one seen.
                            for (int past = entries_end; w.seen[whose] >= 0 && entry < past;) {
                                const int mid = (entry + past) / 2;
                                if (in.entries[mid] <= w.seen[whose]) {
                                    entry = mid + 1;
                                } else {
                                    past = mid;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Each triangle's first look: none is taken yet, so one with no candidate leads.
        __global__ void look_kernel(Arrays in) {
            __shared__ Looks warps[WIDTH / 32];
            Looks& w = warps[threadIdx.x / 32];
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            const bool asks = j < in.triangles;
            look(in, w, asks, j, -1);
            __syncwarp();
            if (asks) {
                const int best = w.best[threadIdx.x & 31];
                in.from[j] = best;
                in.state[j] = best == j ? LEADS : UNDECIDED;
                in.waiting[j] = NOBODY;
            }
        }

        // A triangle whose candidate leads is taken by it; another waits in its candidate's list.
        __global__ void take_kernel(Arrays in) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= in.triangles || in.from[j] == j) {
                return;
            }
            const int i = in.from[j];
            // i is its own candidate where it leads: `from` is not written here, the states are.
            if (in.from[i] == i) {
                in.state[j] = i;
            } else {
                in.link[j] = atomicExch(&in.waiting[i], j);
            }
        }

        // The lists of the triangles decided so far, closed and written out: a warp takes its places together.
        __global__ void list_kernel(Arrays in, Told out) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            const bool has = j < in.triangles && in.state[j] >= 0 && in.waiting[j] != NOBODY;
            const unsigned mask = __ballot_sync(~0U, has);
            const int lane = threadIdx.x & 31;
            int place = lane == 0 && mask != 0 ? atomicAdd(out.count, __popc(mask)) : 0;
            place = __shfl_sync(~0U, place, 0) + __popc(mask & ((1U << lane) - 1));
            if (has) {
                out.decided[place] = j;
                out.list[place] = in.waiting[j];
                in.waiting[j] = CLOSED;
            }
        }

        // The decided triangles' lists a warp has still to go through.
        constexpr int ROOM = 256;
        struct Stack {
            int decided[ROOM], list[ROOM];
        };

        // The lists of given[0 .. count) gone through, each triangle in them decided or put in the list of the next one
        // it waits for; the list of one decided is gone through in its turn by the same warp. No thread waits for
        // another: a triangle is in the hands of one lane or in one list. What a warp's stack has no room for is
        // written to `out`.
        __global__ void settle_kernel(Arrays in, Told given, int count, int lanes, Told out) {
            __shared__ Looks warps[WIDTH / 32];
            __shared__ Stack stacks[WIDTH / 32];
            Looks& w = warps[threadIdx.x / 32];
            Stack& stack = stacks[threadIdx.x / 32];
            // Each warp starts with `lanes` lists, so that they are spread over the warps the device holds.
            const int lane = threadIdx.x & 31;
            const int at = (blockIdx.x * (WIDTH / 32) + threadIdx.x / 32) * lanes + lane;
            const unsigned below = (1U << lane) - 1;
            // The lane's decided triangle and what is left of its list; the triangle in hand and the last one it was
            // seen to wait for.
            int decided = 0, rest = NOBODY, j = NOBODY, seen = 0, height = 0;
            if (lane < lanes && at < count) {
                decided = given.decided[at];
                rest = given.list[at];
            }
            for (;;) {
                // A lane with neither takes a list of the stack.
                const bool idle = j == NOBODY && rest == NOBODY;
                const unsigned free = __ballot_sync(~0U, idle);
                if (free == ~0U && height == 0) {
                    return;
                }
                const int take = height - 1 - __popc(free & below);
                if (idle && take >= 0) {
                    decided = stack.decided[take];
                    rest = stack.list[take];
                }
                height = height > __popc(free) ? height - __popc(free) : 0;
                __syncwarp();

                bool done = false;
                if (j == NOBODY && rest != NOBODY) {
                    j = rest;
                    rest = in.link[j];
                    seen = decided;
                }
                // What it waits for, as it is now.
                bool looks = false;
                if (j != NOBODY) {
                    const int its = static_cast<volatile int*>(in.state)[seen];
                    if (its == LEADS) {
                        in.state[j] = seen;
                        done = true;
                    } else {
                        looks = its != UNDECIDED;
                    }
                }
                // A look waits until half the lanes want one or nothing else is left to do; its triangle stays in hand.
                const unsigned wanted = __ballot_sync(~0U, looks),
                               others = __ballot_sync(~0U, !looks && (j != NOBODY || height > 0));
                if (__popc(wanted) >= TOGETHER || (wanted != 0 && others == 0)) {
                    look(in, w, looks, j, seen);
                    __syncwarp();
                    if (looks) {
                        seen = w.best[lane];
                        if (seen == j) {
                            in.state[j] = LEADS;
                            done = true;
                        }
                    }
                }
                if (j != NOBODY && !done && static_cast<volatile int*>(in.state)[seen] == UNDECIDED) {
                    // Into its list, unless that one is decided meanwhile: then it is asked again.
                    int head = static_cast<volatile int*>(in.waiting)[seen];
                    while (head != CLOSED) {
                        in.link[j] = head;
                        __threadfence();
                        const int was = atomicCAS(&in.waiting[seen], head, j);
                        if (was == head) {
                            j = NOBODY;
                            break;
                        }
                        head = was;
                    }
                }
                // One decided: its state first, then its list closed.
                int list = NOBODY;
                if (done) {
                    __threadfence();
                    list = atomicExch(&in.waiting[j], CLOSED);
                }
                const unsigned more = __ballot_sync(~0U, list != NOBODY);
                if (more != 0) {
                    const int to = height + __popc(more & below), kept = ROOM - height;
                    if (list != NOBODY && to < ROOM) {
                        stack.decided[to] = j;
                        stack.list[to] = list;
                    } else if (list != NOBODY) {
                        const int place = atomicAdd(out.count, 1);
                        out.decided[place] = j;
                        out.list[place] = list;
                    }
                    height += __popc(more) < kept ? __popc(more) : kept;
                    __syncwarp();
                }
                if (done) {
                    j = NOBODY;
                }
            }
        }

        __global__ void leader_kernel(Arrays in, int* flag) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < in.triangles) {
                flag[i] = in.state[i] == LEADS;
            }
        }
        __global__ void group_kernel(Arrays in, const int* number, int* group) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < in.triangles) {
                group[i] = number[in.state[i] == LEADS ? i : in.state[i]] - 1;
            }
        }

        int blocks(int count) {
            return (count + WIDTH - 1) / WIDTH;
        }

        void* scan_space = nullptr;
        std::size_t scan_size = 0;

        // values[k] replaced by the sum of values[0 .. k]; the last one returned.
        int scanned(int* values, int count) {
            std::size_t bytes = scan_size;
            cub::DeviceScan::InclusiveSum(scan_space, bytes, values, values, count);
            int total = 0;
            cudaMemcpy(&total, values + count - 1, sizeof(int), cudaMemcpyDeviceToHost);
            return total;
        }

    }  // namespace

    void set_scan_space(void* temporary, std::size_t bytes) {
        scan_space = temporary;
        scan_size = bytes;
    }
    std::size_t scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), count);
        return bytes;
    }
    std::size_t sort_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<const std::uint64_t*>(nullptr),
                                        static_cast<std::uint64_t*>(nullptr), static_cast<const int*>(nullptr),
                                        static_cast<int*>(nullptr), count);
        return bytes;
    }
    void sort_pairs(void* temporary, std::size_t bytes, const std::uint64_t* keys, std::uint64_t* sorted_keys,
                    const int* values, int* sorted_values, int count) {
        cub::DeviceRadixSort::SortPairs(temporary, bytes, keys, sorted_keys, values, sorted_values, count);
    }

    void normals_and_keys(const Arrays& in, int* order) {
        normal_kernel<<<blocks(in.triangles), WIDTH>>>(in, order);
    }
    int number_cells(const Arrays& in, const std::uint64_t* sorted_keys, const int* sorted, int* scratch) {
        head_kernel<<<blocks(in.triangles), WIDTH>>>(sorted_keys, in.triangles, scratch);
        const int cells = scanned(scratch, in.triangles);
        cell_kernel<<<blocks(in.triangles), WIDTH>>>(in, sorted_keys, sorted, scratch);
        return cells;
    }
    void spreads(const Arrays& in) {
        spread_kernel<<<blocks(in.triangles), WIDTH>>>(in);
    }
    void bin_keys(const Arrays& in, std::uint64_t* keys, int* order) {
        bin_kernel<<<blocks(in.triangles), WIDTH>>>(in, keys, order);
    }
    int number_runs(const Arrays& in, const std::uint64_t* sorted_keys, int* scratch) {
        head_kernel<<<blocks(in.triangles), WIDTH>>>(sorted_keys, in.triangles, scratch);
        const int runs = scanned(scratch, in.triangles);
        run_kernel<<<blocks(in.triangles), WIDTH>>>(in, sorted_keys, scratch);
        return runs;
    }
    void neighbours(const Arrays& in) {
        near_kernel<<<blocks(in.cells), WIDTH>>>(in);
    }
    void first_look(const Arrays& in) {
        cudaMemset(in.state, 0xFF, static_cast<std::size_t>(in.triangles) * sizeof(int));  // none taken
        look_kernel<<<blocks(in.triangles), WIDTH>>>(in);
    }
    int take(const Arrays& in, const Told& out) {
        cudaMemset(out.count, 0, sizeof(int));
        take_kernel<<<blocks(in.triangles), WIDTH>>>(in);
        list_kernel<<<blocks(in.triangles), WIDTH>>>(in, out);
        int lists = 0;
        cudaMemcpy(&lists, out.count, sizeof(int), cudaMemcpyDeviceToHost);
        return lists;
    }
    int settle(const Arrays& in, const Told& given, int count, const Told& out) {
        cudaMemset(out.count, 0, sizeof(int));
        int device = 0, sms = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        constexpr int WARPS = 32;  // an SM's
        const int lanes = std::min(32, 1 + (count - 1) / (sms * WARPS));
        settle_kernel<<<blocks((count + lanes - 1) / lanes * 32), WIDTH>>>(in, given, count, lanes, out);
        int lists = 0;
        cudaMemcpy(&lists, out.count, sizeof(int), cudaMemcpyDeviceToHost);
        return lists;
    }
    int number_groups(const Arrays& in, int* scratch, int* group) {
        leader_kernel<<<blocks(in.triangles), WIDTH>>>(in, scratch);
        const int groups = scanned(scratch, in.triangles);
        group_kernel<<<blocks(in.triangles), WIDTH>>>(in, scratch, group);
        return groups;
    }

}  // namespace bolt::device_group
