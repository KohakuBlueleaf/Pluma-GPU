#include "bolt/frontend/triangles/optix/own/device_groups.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <future>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "group_arrays.hpp"

namespace bolt {

    namespace {

        // The launches after which the host groups instead: more than one only where a warp's room for lists is short.
        constexpr int LAUNCHES = 2000;

    }  // namespace

    bool device_plane_groups(const Scene& s, DeviceTriangles& triangles, std::vector<int>* group) {
        using namespace device_group;
        using device_walk::check;
        using device_walk::Layout;
        using device_walk::PoolBlock;
        const int n = static_cast<int>(s.triangles.size());
        if (n == 0) {
            return true;
        }
        const std::size_t count = static_cast<std::size_t>(n);

        Layout layout;
        const std::size_t at_normals = layout.place<Real>(3 * count), at_keys = layout.place<std::uint64_t>(count),
                          at_sorted = layout.place<std::uint64_t>(count), at_order = layout.place<int>(count),
                          at_entries = layout.place<int>(count), at_cell_of = layout.place<int>(count),
                          at_cell_key = layout.place<std::uint64_t>(count), at_cell_first = layout.place<int>(count),
                          at_spread = layout.place<Real>(count), at_run_key = layout.place<std::uint64_t>(count),
                          at_run_start = layout.place<int>(count + 1), at_state = layout.place<int>(count),
                          at_open = layout.place<int>(count), at_next = layout.place<int>(count),
                          at_scratch = layout.place<int>(count), at_cell_run = layout.place<int>(count + 1),
                          at_counter = layout.place<int>(1), at_near_count = layout.place<int>(count),
                          at_from = layout.place<int>(count), at_waiting = layout.place<int>(count),
                          at_link = layout.place<int>(count), at_open_list = layout.place<int>(count),
                          at_next_list = layout.place<int>(count);
        PoolBlock block(nullptr), temporary(nullptr), near(nullptr);
        const std::size_t sort_room = sort_bytes(n), scan_room = scan_bytes(n);
        // The room needs the triangles' number only: taken while the threads here pack and send them.
        std::future<void> taking = std::async(std::launch::async, [&]() {
            device_walk::kept_pool();
            block.allocate(layout.size);
            temporary.allocate(std::max(sort_room, scan_room));
        });
        const DeviceTriangles::View shared = triangles.of(s);
        taking.get();
        const Real size = shared.size;
        set_scan_space(temporary.data, scan_room);
        const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(block.data + at); };
        const auto reals = [&](std::size_t at) { return reinterpret_cast<Real*>(block.data + at); };
        const auto words = [&](std::size_t at) { return reinterpret_cast<std::uint64_t*>(block.data + at); };
        const Numerics& num = numerics();
        // The least |m_i . m_j| the host admits, as a Real.
        Real least_dot = static_cast<Real>(1.0f - num.plane_group_normal);
        if (least_dot < 1.0f - num.plane_group_normal) {
            least_dot = std::nextafter(least_dot, Real(2));
        }
        Arrays in{static_cast<const Real*>(shared.corners),
                  reals(at_normals),
                  words(at_keys),
                  ints(at_cell_of),
                  words(at_cell_key),
                  ints(at_cell_first),
                  reals(at_spread),
                  words(at_run_key),
                  ints(at_run_start),
                  ints(at_cell_run),
                  ints(at_entries),
                  ints(at_from),
                  nullptr,
                  ints(at_near_count),
                  ints(at_state),
                  ints(at_waiting),
                  ints(at_link),
                  num.plane_group_grid,
                  num.plane_group_distance * size,
                  least_dot,
                  2 * std::sqrt(Real(3)) * size,
                  n,
                  0,
                  0};

        normals_and_keys(in, ints(at_order));
        sort_pairs(temporary.data, sort_room, in.keys, words(at_sorted), ints(at_order), ints(at_entries), n);
        in.cells = number_cells(in, words(at_sorted), ints(at_entries), ints(at_scratch));
        spreads(in);
        bin_keys(in, in.keys, ints(at_order));
        sort_pairs(temporary.data, sort_room, in.keys, words(at_sorted), ints(at_order), ints(at_entries), n);
        in.runs = number_runs(in, words(at_sorted), ints(at_scratch));
        near.allocate(static_cast<std::size_t>(in.cells) * NEIGHBOURS * sizeof(int));
        in.near = reinterpret_cast<int*>(near.data);
        neighbours(in);

        first_look(in);
        Told given{ints(at_open), ints(at_open_list), ints(at_counter)},
            next{ints(at_next), ints(at_next_list), ints(at_counter)};
        int launches = 0;
        for (int lists = take(in, given); lists > 0; std::swap(given, next)) {
            if (++launches > LAUNCHES) {
                return false;
            }
            lists = settle(in, given, lists, next);
        }
        int* numbers = static_cast<int*>(triangles.plane_room());
        triangles.planes_made(number_groups(in, ints(at_scratch), numbers));
        check(cudaGetLastError(), "plane grouping's kernels");
        // The steps that read the numbers do so on streams of their own.
        check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        if (group) {
            group->resize(count);
            check(cudaMemcpy(group->data(), numbers, count * sizeof(int), cudaMemcpyDeviceToHost), "plane numbers");
        }
        std::fprintf(stderr, "plane groups on the device: %d cells, %d runs, %d launches\n", in.cells, in.runs,
                     launches);
        return true;
    }

}  // namespace bolt
