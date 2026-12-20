// The host's side of the joining of the contact classes' polygons on the device (device_merge.hpp): the sets as
// flat arrays, the rounds until no pair is joined, the polygons brought back.
#include <algorithm>
#include <cmath>
#include <utility>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/supports/device_merge.hpp"
#include "merge_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_merge;
        using device_walk::check;
        using device_walk::PoolBlock;

        struct Stream {
            cudaStream_t stream = nullptr;
            Stream() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
            Stream(const Stream&) = delete;
            Stream& operator=(const Stream&) = delete;
            ~Stream() { cudaStreamDestroy(stream); }
            void wait() const { check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
        };

        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* upload(PoolBlock& block, const std::vector<T>& from) {
            T* to = room<T>(block, from.size());
            check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                  "the classes up");
            return to;
        }
        void download(void* to, const void* from, std::size_t bytes, cudaStream_t s) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, s), "the classes down");
        }
        // The running sums of n counts: at[k] the sum before k, at[n] the sum of all, which is returned.
        int summed(int* counts, int* at, int n, const Stream& stream) {
            check(cudaMemsetAsync(counts + n, 0, sizeof(int), stream.stream), "the last count emptied");
            device_table::running_sums(counts, at, n + 1, stream.stream);
            int total = 0;
            download(&total, at + n, sizeof total, stream.stream);
            stream.wait();
            return total;
        }

    }  // namespace

    bool device_merge_classes(const std::vector<ConvexSet*>& sets) {
        static_assert(sizeof(Real) == sizeof(0.0F), "the device's joining is made in single precision");
        std::vector<V2> corners;
        std::vector<int> first, size, end, of_set;
        std::vector<Real> window;
        for (std::size_t which = 0; which < sets.size(); ++which) {
            const ConvexSet* set = sets[which];
            // The window of the edges' search: several merge distances of the set's size (or of its coordinates,
            // where they are larger and their rounding with them); the exact test follows.
            Real lo_x = 0.0f, hi_x = 0.0f, lo_y = 0.0f, hi_y = 0.0f, far = 0.0f;
            bool any = false;
            for (const Polygon& p : *set) {
                for (const Vec2 v : p) {
                    lo_x = any ? std::min(lo_x, v.x) : v.x;
                    hi_x = any ? std::max(hi_x, v.x) : v.x;
                    lo_y = any ? std::min(lo_y, v.y) : v.y;
                    hi_y = any ? std::max(hi_y, v.y) : v.y;
                    far = std::max({far, std::abs(v.x), std::abs(v.y)});
                    any = true;
                }
            }
            const Real reach = 4 * numerics().canonical_vertex_merge * std::max({hi_x - lo_x, hi_y - lo_y, far});
            const int stop = static_cast<int>(first.size() + set->size());
            for (const Polygon& p : *set) {
                first.push_back(static_cast<int>(corners.size()));
                size.push_back(static_cast<int>(p.size()));
                end.push_back(stop);
                of_set.push_back(static_cast<int>(which));
                window.push_back(reach);
                for (const Vec2 v : p) {
                    corners.push_back({v.x, v.y});
                }
            }
        }
        const int n = static_cast<int>(first.size());
        if (n == 0) {
            return true;
        }
        device_walk::kept_pool();
        const Stream stream;
        const cudaStream_t s = stream.stream;
        PoolBlock v_a(s), v_b(s), first_a(s), first_b(s), size_a(s), size_b(s), end_block(s), count_block(s),
            at_block(s), edge_block(s), rooms_block(s), place_block(s), scratch_block(s), joined_block(s),
            best_block(s), take_block(s), taken_block(s), active_block(s), set_block(s), window_block(s),
            owner_block(s), key_block(s), sorted_block(s), corner_block(s), sorted_corner_block(s);
        const int* set_of = upload(set_block, of_set);
        const Real* windows = upload(window_block, window);
        // The corners only get fewer.
        const std::size_t most_corners = corners.size();
        int* owner = room<int>(owner_block, most_corners);
        unsigned long long* keys = room<unsigned long long>(key_block, most_corners);
        unsigned long long* sorted_keys = room<unsigned long long>(sorted_block, most_corners);
        int* corner_ids = room<int>(corner_block, most_corners);
        int* sorted_corners = room<int>(sorted_corner_block, most_corners);
        // One place more: the two rounds' arrays change places, and the sums need n + 1.
        first.push_back(0);
        size.push_back(0);
        V2* v = upload(v_a, corners);
        int* from = upload(first_a, first);
        int* sizes = upload(size_a, size);
        const int* ends = upload(end_block, end);
        int* next_from = room<int>(first_b, static_cast<std::size_t>(n) + 1);
        int* next_sizes = room<int>(size_b, static_cast<std::size_t>(n) + 1);
        int* counts = room<int>(count_block, most_corners + 1);
        int* at = room<int>(at_block, most_corners + 1);
        unsigned long long* best = room<unsigned long long>(best_block, static_cast<std::size_t>(n));
        int* take = room<int>(take_block, static_cast<std::size_t>(n));
        int* taken = room<int>(taken_block, 1);
        int* active = room<int>(active_block, static_cast<std::size_t>(n));
        check(cudaMemsetAsync(active, 1, static_cast<std::size_t>(n) * sizeof(int), s), "all polygons active");
        const Numerics& num = numerics();
        int corner_count = static_cast<int>(corners.size());
        for (;;) {
            const MergeArrays m{v,
                                from,
                                sizes,
                                ends,
                                n,
                                set_of,
                                windows,
                                owner,
                                corner_count,
                                active,
                                num.canonical_vertex_merge,
                                num.canonical_collinear,
                                num.piece_sliver};
            sort_edges(m, keys, sorted_keys, corner_ids, sorted_corners, s);
            count_edges(m, sorted_keys, sorted_corners, counts, s);
            const int edge_count = summed(counts, at, corner_count, stream);
            if (edge_count == 0) {
                break;
            }
            SharedEdge* edges = room<SharedEdge>(edge_block, static_cast<std::size_t>(edge_count));
            write_edges(m, sorted_keys, sorted_corners, at, edges, s);
            int* rooms = room<int>(rooms_block, static_cast<std::size_t>(edge_count) + 1);
            int* place = room<int>(place_block, static_cast<std::size_t>(edge_count) + 1);
            join_rooms(m, edges, edge_count, rooms, s);
            const int scratch_count = summed(rooms, place, edge_count, stream);
            V2* scratch = room<V2>(scratch_block, static_cast<std::size_t>(scratch_count));
            int* joined = room<int>(joined_block, static_cast<std::size_t>(edge_count));
            join_edges(m, edges, edge_count, place, scratch, joined, s);
            match_edges(m, edges, edge_count, joined, best, take, taken, s);
            int pairs = 0;
            download(&pairs, taken, sizeof pairs, s);
            stream.wait();
            if (pairs == 0) {
                break;
            }
            new_sizes(m, take, joined, next_sizes, s);
            // The sums overwrite nothing of next_sizes but its last, empty place.
            corner_count = summed(next_sizes, next_from, n, stream);
            V2* out = room<V2>(v_b, static_cast<std::size_t>(corner_count));
            write_polygons(m, take, place, scratch, next_from, next_sizes, out, s);
            stream.wait();
            std::swap(v_a.data, v_b.data);
            std::swap(v_a.size, v_b.size);
            v = out;
            std::swap(from, next_from);
            std::swap(sizes, next_sizes);
        }
        corners.resize(static_cast<std::size_t>(corner_count));
        download(corners.data(), v, corners.size() * sizeof(V2), s);
        first.pop_back();
        size.pop_back();
        download(first.data(), from, first.size() * sizeof(int), s);
        download(size.data(), sizes, size.size() * sizeof(int), s);
        stream.wait();
        std::size_t p = 0;
        for (ConvexSet* set : sets) {
            ConvexSet out;
            for (std::size_t k = 0; k < set->size(); ++k, ++p) {
                if (size[p] == 0) {
                    continue;
                }
                Polygon poly;
                poly.reserve(static_cast<std::size_t>(size[p]));
                for (int c = first[p]; c < first[p] + size[p]; ++c) {
                    poly.push_back({corners[static_cast<std::size_t>(c)].x, corners[static_cast<std::size_t>(c)].y});
                }
                out.push_back(std::move(poly));
            }
            *set = std::move(out);
        }
        return true;
    }

}  // namespace bolt
