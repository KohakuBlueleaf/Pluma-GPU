// The host's side of the pieces' neighbours on the device (device_neighbours.hpp): the faces up, the kernels in order,
// the lists down.
#include "bolt/frontend/triangles/optix/neighbours/device_neighbours.hpp"

#include <limits>
#include <stdexcept>

#include "../pieces/held_pieces.hpp"
#include "bolt/core/numerics.hpp"
#include "neighbour_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_near;
        using namespace device_steps;
        using device_walk::check;
        using device_walk::Layout;
        using device_walk::PoolBlock;

        // The counts' running sums and their total, the number of a kernel's items.
        int spread(int* counts, int* first, int n, cudaStream_t s) {
            if (sum_of(counts, n, s) > std::numeric_limits<int>::max() - 256) {
                throw std::runtime_error("device_piece_neighbours: more tests than an int counts");
            }
            summed(counts, first, n, s);
            return down(first + n, s, "the tests' number down");
        }

    }  // namespace

    PieceNeighbours device_piece_neighbours(const Interface& itf, const HeldPieces& held) {
        PieceNeighbours out;
        const std::size_t pieces = static_cast<std::size_t>(held.count);
        out.same.resize(pieces);
        out.across.resize(pieces);
        if (held.count == 0) {
            return out;
        }
        std::vector<NearFace> faces;
        int bins = 0;
        for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const PlaneCoords pc = itf.plane(c, f);
                const int nu = itf.face_nu[faces.size()], nv = itf.face_nv[faces.size()];
                faces.push_back(
                    {flat(pc.origin), flat(pc.eu), flat(pc.ev), length(pc.eu) + length(pc.ev), nu, nv, bins});
                bins += nu * nv;
            }
        }
        const cudaStream_t s = held.stream;
        PoolBlock given(s), work(s), test_block(s), pair_block(s), edge_test_block(s), edge_block(s), shared_block(s),
            key_block(s);
        Upload up;
        const std::size_t at_faces = up.place(faces);
        up.send(given, s, "the faces up");

        const std::size_t corners = static_cast<std::size_t>(held.corners);
        Layout l;
        const std::size_t at_keys = l.place<unsigned long long>(2 * pieces), at_start = l.place<int>(pieces + 1),
                          at_piece = l.place<int>(corners), at_polygon = l.place<int>(corners),
                          at_box = l.place<unsigned>(4 * pieces), at_ids = l.place<int>(2 * pieces),
                          at_bins = l.place<int>(2 * (static_cast<std::size_t>(bins) + 1)),
                          at_rows = l.place<int>(3 * (3 * pieces + 1)), at_count = l.place<int>(1);
        work.allocate(l.size);
        const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(work.data + at); };
        int *bin_count = ints(at_bins), *bin_start = bin_count + bins + 1, *ids = ints(at_ids), *count = ints(at_count);
        const NearArrays a{held.at,
                           reinterpret_cast<const NearFace*>(given.data + at_faces),
                           held.count,
                           held.corners,
                           ints(at_start),
                           ints(at_piece),
                           ints(at_polygon),
                           reinterpret_cast<unsigned*>(work.data + at_box),
                           bin_start,
                           ids + pieces,
                           numerics().neighbour_edge};
        empty(a.box, 4 * pieces * sizeof(unsigned), s);
        check(cudaMemset2DAsync(a.box, 4 * sizeof(unsigned), 0xFF, 2 * sizeof(unsigned), pieces, s),
              "the boxes emptied");
        place_corners(a, held.polygons, s);

        // The bins.
        unsigned long long* keys = reinterpret_cast<unsigned long long*>(work.data + at_keys);
        empty(bin_count, (static_cast<std::size_t>(bins) + 1) * sizeof(int), s);
        find_bins(a, keys, ids, bin_count, s);
        summed(bin_count, bin_start, bins, s);
        device_pieces::sort_pairs(keys, keys + pieces, ids, ids + pieces, held.count, bits_of(bins + 1LL), s);

        // The pairs whose boxes meet.
        const int row_count = 3 * held.count;
        const Spans rows{ints(at_rows), ints(at_rows) + row_count + 1, ints(at_rows) + 2 * (row_count + 1)};
        find_rows(a, rows, s);
        const int tests = spread(rows.count, rows.first, row_count, s);
        const std::size_t test_room = static_cast<std::size_t>(tests);
        Two* tested = room<Two>(test_block, 2 * test_room);
        char* flags = reinterpret_cast<char*>(tested + test_room);
        test_boxes(a, rows, tests, tested, flags, s);
        Two* pairs = room<Two>(pair_block, 2 * test_room);
        chosen(tested, flags, pairs, count, tests, s);
        const int pair_count = down(count, s, "the pairs' number down");
        if (pair_count == 0) {
            return out;
        }

        // Their edges near the other piece, and each of those against the other's edges.
        const std::size_t pair_room = static_cast<std::size_t>(pair_count);
        Layout sums;
        const std::size_t at_shared = sums.place<unsigned long long>(pair_room),
                          at_counts = sums.place<int>(pair_room + 1), at_firsts = sums.place<int>(pair_room + 1),
                          at_kept = sums.place<int>(pair_room), at_flags = sums.place<char>(pair_room);
        shared_block.allocate(sums.size);
        unsigned long long* shared = reinterpret_cast<unsigned long long*>(shared_block.data + at_shared);
        int *counts = reinterpret_cast<int*>(shared_block.data + at_counts),
            *firsts = reinterpret_cast<int*>(shared_block.data + at_firsts),
            *kept = reinterpret_cast<int*>(shared_block.data + at_kept);
        char* sharing = shared_block.data + at_flags;
        empty(shared, pair_room * sizeof(unsigned long long), s);
        count_edges(a, pairs, pair_count, counts, s);
        const int edge_tests = spread(counts, firsts, pair_count, s);
        const std::size_t edge_room = static_cast<std::size_t>(edge_tests);
        Two* edges_tested = room<Two>(edge_test_block, 2 * edge_room);
        char* edge_flags = reinterpret_cast<char*>(edges_tested + edge_room);
        test_edges(a, pairs, pair_count, firsts, edge_tests, edges_tested, edge_flags, s);
        Two* edges = room<Two>(edge_block, 2 * edge_room + 1);
        int* others = reinterpret_cast<int*>(edges + edge_room);
        chosen(edges_tested, edge_flags, edges, count, edge_tests, s);
        const int edge_count = down(count, s, "the edges' number down");
        if (edge_count > 0) {
            count_others(a, pairs, edges, edge_count, others, s);
            int* other_first = others + edge_count + 1;
            const int shares = spread(others, other_first, edge_count, s);
            share_edges(a, pairs, edges, edge_count, other_first, shares, shared, s);
        }
        mark_sharing(shared, pair_count, sharing, s);
        chosen_numbers(sharing, kept, count, pair_count, s);
        const int found = down(count, s, "the neighbours' number down");
        if (found == 0) {
            return out;
        }

        // In the order of the pieces, then those of its part before the others, then the neighbour's.
        const std::size_t n = static_cast<std::size_t>(found);
        const int piece_bits = bits_of(held.count);
        unsigned long long* near_keys = room<unsigned long long>(key_block, 3 * n);
        int* lengths = reinterpret_cast<int*>(near_keys + 2 * n);
        key_pairs(a, pairs, shared, kept, found, piece_bits, near_keys, lengths, s);
        device_pieces::sort_pairs(near_keys, near_keys + n, lengths, lengths + n, found, 2 * piece_bits + 1, s);
        std::vector<unsigned long long> key(n);
        std::vector<Real> length_of(n);
        static_assert(sizeof(Real) == sizeof(int), "the device's neighbours are found in single precision");
        check(cudaMemcpyAsync(key.data(), near_keys + n, n * sizeof(key[0]), cudaMemcpyDeviceToHost, s),
              "the neighbours down");
        check(cudaMemcpyAsync(length_of.data(), lengths + n, n * sizeof(Real), cudaMemcpyDeviceToHost, s),
              "the neighbours' lengths down");
        check(cudaGetLastError(), "the neighbours' kernels");
        held.wait();

        std::vector<std::size_t> first(2 * pieces + 1, 0);
        for (const unsigned long long k : key) {
            ++first[static_cast<std::size_t>(k >> piece_bits) + 1];
        }
        for (std::size_t i = 1; i < first.size(); ++i) {
            first[i] += first[i - 1];
        }
        const unsigned long long low = (1ULL << piece_bits) - 1;
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < 2 * pieces; ++i) {
            std::vector<Neighbour>& list = (i % 2 == 0 ? out.same : out.across)[i / 2];
            list.reserve(first[i + 1] - first[i]);
            for (std::size_t k = first[i]; k < first[i + 1]; ++k) {
                list.push_back({static_cast<int>(key[k] & low), length_of[k]});
            }
        }
        return out;
    }

}  // namespace bolt
