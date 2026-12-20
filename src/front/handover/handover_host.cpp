// The host's side of the hand-over on the device (device_handover.hpp): the pairs of frames its parts send light
// through, the kernels in order, the values down.
#include "bolt/frontend/triangles/optix/handover/device_handover.hpp"

#include <array>
#include <limits>
#include <map>
#include <stdexcept>

#include "../pieces/held_pieces.hpp"
#include "held_handover.hpp"
#include "bolt/core/numerics.hpp"
#include "handover_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_hand;
        using namespace device_steps;
        using device_walk::check;
        using device_walk::Layout;
        using device_walk::PoolBlock;

        // The parts and the patterns they send light by, one for all the parts of the same two frames.
        struct Ways {
            std::vector<HandPart> parts;
            std::vector<Pattern> patterns;
            std::vector<int> point_first{0}, face_squares;
            std::map<std::array<Real, 20>, int> known;
            long long bins = 0, rows = 0, points = 0;

            int pattern(const Frame& f, int Ks, const Frame& t, int Kr, int m) {
                const std::array<Real, 20> key{f.t1.x, f.t1.y, f.t1.z, f.t2.x, f.t2.y,   f.t2.z,  f.m.x,
                                               f.m.y,  f.m.z,  t.t1.x, t.t1.y, t.t1.z,   t.t2.x,  t.t2.y,
                                               t.t2.z, t.m.x,  t.m.y,  t.m.z,  Real(Ks), Real(Kr)};
                const auto [at, fresh] = known.try_emplace(key, static_cast<int>(patterns.size()));
                if (fresh) {
                    patterns.push_back({{flat(f.t1), flat(f.t2), flat(f.m)},
                                        {flat(t.t1), flat(t.t2), flat(t.m)},
                                        Ks,
                                        Kr,
                                        static_cast<int>(bins),
                                        static_cast<int>(rows),
                                        static_cast<int>(points)});
                    const long long sending = static_cast<long long>(Ks) * Ks;
                    bins += sending * Kr * Kr;
                    rows += sending;
                    points += sending * m * m;
                    if (bins > std::numeric_limits<int>::max() / 2 || points > std::numeric_limits<int>::max() / 2) {
                        throw std::runtime_error("device_hand_over: more direction squares than an int counts");
                    }
                    point_first.push_back(static_cast<int>(points));
                }
                return at->second;
            }
        };
        Ways ways_of(const Interface& itf, int m) {
            Ways w;
            for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
                w.face_squares.insert(w.face_squares.end(), static_cast<std::size_t>(itf.face_count(c)),
                                      itf.squares_of(c));
            }
            for (const Part& p : itf.parts) {
                HandPart h{itf.face_index(p.cell_a, p.face_a), {-1, -1}};
                if (p.shared) {
                    const Frame a = itf.regions[p.cell_a].frame(p.face_a), b = itf.regions[p.cell_b].frame(p.face_b);
                    const int Ka = itf.K_of(p.cell_a), Kb = itf.K_of(p.cell_b);
                    h.pattern[0] = w.pattern(a, Ka, b, Kb, m);
                    h.pattern[1] = w.pattern(b, Kb, a, Ka, m);
                }
                w.parts.push_back(h);
            }
            return w;
        }

    }  // namespace

    Triplets device_hand_over(const Interface& itf, const HeldPieces& held, int m,
                              std::shared_ptr<HeldHandOver>* kept) {
        Triplets out;
        if (kept) {
            kept->reset();
        }
        const Ways w = ways_of(itf, m);
        if (w.patterns.empty() || held.count == 0) {
            return out;
        }
        const auto made = std::make_shared<HeldHandOver>();
        const cudaStream_t s = made->own.stream;
        PoolBlock given(s), work(s);
        PoolBlock& value_block = made->block;
        Upload up;
        const std::size_t at_parts = up.place(w.parts), at_patterns = up.place(w.patterns),
                          at_points = up.place(w.point_first), at_squares = up.place(w.face_squares);
        up.send(given, s, "the parts' frames up");

        const std::size_t bins = static_cast<std::size_t>(w.bins), pieces = static_cast<std::size_t>(held.count);
        Layout l;
        const std::size_t at_quarters = l.place<int>(bins), at_held = l.place<int>(bins),
                          at_flags = l.place<char>(bins), at_rows = l.place<int>(static_cast<std::size_t>(w.rows) + 1),
                          at_count = l.place<int>(1), at_entries = l.place<int>(2 * (pieces + 1)),
                          at_values = l.place<int>(2 * (pieces + 1));
        work.allocate(l.size);
        const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(work.data + at); };
        HandArrays a{held.at,
                     held.count,
                     reinterpret_cast<const HandPart*>(given.data + at_parts),
                     reinterpret_cast<const Pattern*>(given.data + at_patterns),
                     reinterpret_cast<const int*>(given.data + at_squares),
                     reinterpret_cast<const int*>(given.data + at_points),
                     static_cast<int>(w.patterns.size()),
                     static_cast<int>(w.points),
                     static_cast<int>(w.bins),
                     static_cast<int>(w.rows),
                     m,
                     ints(at_quarters),
                     ints(at_held),
                     0,
                     ints(at_rows),
                     ints(at_entries) + pieces + 1,
                     ints(at_values) + pieces + 1,
                     numerics().square_boundary};
        empty(a.quarters, bins * sizeof(int), s);
        share_points(a, s);
        mark_bins(a, work.data + at_flags, s);
        chosen_numbers(work.data + at_flags, a.held, ints(at_count), a.bin_count, s);
        a.held_count = down(ints(at_count), s, "the shares' number down");
        find_rows(a, s);
        count_values(a, ints(at_entries), ints(at_values), s);
        if (sum_of(ints(at_values), held.count, s) > std::numeric_limits<int>::max() - 256) {
            throw std::runtime_error("device_hand_over: more values than an int counts");
        }
        summed(ints(at_entries), a.entry_first, held.count, s);
        summed(ints(at_values), a.value_first, held.count, s);
        const int count = down(a.value_first + held.count, s, "the values' number down");
        if (count == 0) {
            return out;
        }
        const std::size_t n = static_cast<std::size_t>(count);
        Layout v;
        const std::size_t at_row = v.place<int>(n), at_col = v.place<int>(n), at_val = v.place<Real>(n);
        value_block.allocate(v.size);
        write_values(a, count, reinterpret_cast<int*>(value_block.data + at_row),
                     reinterpret_cast<int*>(value_block.data + at_col),
                     reinterpret_cast<Real*>(value_block.data + at_val), s);
        check(cudaGetLastError(), "the hand-over's kernels");
        out.rows.resize(n);
        out.cols.resize(n);
        out.vals.resize(n);
        const auto bring = [&](auto& to, std::size_t at) {
            check(cudaMemcpyAsync(to.data(), value_block.data + at, n * sizeof(to[0]), cudaMemcpyDeviceToHost, s),
                  "the hand-over down");
        };
        bring(out.rows, at_row);
        bring(out.cols, at_col);
        bring(out.vals, at_val);
        check(cudaStreamSynchronize(s), "the hand-over down");
        if (kept) {
            made->count = count;
            made->rows = reinterpret_cast<const int*>(value_block.data + at_row);
            made->cols = reinterpret_cast<const int*>(value_block.data + at_col);
            made->vals = reinterpret_cast<const Real*>(value_block.data + at_val);
            *kept = made;
        }
        return out;
    }

}  // namespace bolt
