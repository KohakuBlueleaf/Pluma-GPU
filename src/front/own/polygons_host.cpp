// The host's side of the sections' polygons on the device (section_polygons.hpp): the rooms, the sums and the sorts
// between the kernels, the polygons brought back.
#include <limits>

#include "../device_steps.hpp"
#include "bolt/core/numerics.hpp"
#include "section_polygons.hpp"

namespace bolt::device_section {

    namespace {

        using device_steps::room;
        using device_steps::summed;
        using device_walk::check;
        using device_walk::PoolBlock;

        constexpr long long MOST = std::numeric_limits<int>::max() / 2;

        template <class T> void bring(std::vector<T>& to, const void* from, std::size_t count, cudaStream_t s) {
            to.resize(count);
            check(cudaMemcpyAsync(to.data(), from, count * sizeof(T), cudaMemcpyDeviceToHost, s),
                  "the sections' polygons down");
        }

    }  // namespace

    bool section_polygons(const Segments& segments, const std::vector<SectionFace>& faces,
                          const std::vector<JobFlat>& jobs, MadeSections& made, cudaStream_t s) {
        static_assert(sizeof(Vec2) == sizeof(V2), "the device writes the corners as the host reads them");
        using Key = unsigned long long;
        made.polygon_first.assign(jobs.size() + 1, 0);
        made.corner_first.assign(1, 0);
        if (segments.count == 0) {
            return true;
        }
        std::vector<int> face_of, outline_first{0};
        std::vector<V2> outline;
        for (const JobFlat& j : jobs) {
            face_of.push_back(j.plane);
        }
        for (const SectionFace& f : faces) {
            for (const Vec2 v : f.outline) {
                outline.push_back({v.x, v.y});
            }
            outline_first.push_back(static_cast<int>(outline.size()));
        }
        device_steps::Upload up;
        const std::size_t face_at = up.place(face_of), first_at = up.place(outline_first),
                          corner_at = up.place(outline);
        PoolBlock up_block(s);
        up.send(up_block, s, "the faces' outlines up");
        PolygonArrays a{};
        a.in = segments;
        a.outline = {reinterpret_cast<const int*>(up_block.data + face_at),
                     reinterpret_cast<const int*>(up_block.data + first_at),
                     reinterpret_cast<const V2*>(up_block.data + corner_at)};
        a.vertex_merge = numerics().polygon_vertex_merge;

        // The slabs: the different ends of each list.
        const int count = segments.count, ends = 2 * count;
        const std::size_t end_room = static_cast<std::size_t>(ends) + 1;
        PoolBlock end_key(s), end_sorted(s), end_id(s), end_order(s), mark(s), place(s), end(s), slab(s), cuts_of(s),
            cut_first(s);
        Key* keys = room<Key>(end_key, end_room);
        Key* sorted = room<Key>(end_sorted, end_room);
        int* ids = room<int>(end_id, end_room);
        end_keys(a, keys, ids, s);
        device_pieces::sort_pairs(keys, sorted, ids, room<int>(end_order, end_room), ends,
                                  32 + device_steps::bits_of(2 * static_cast<long long>(segments.jobs) + 1), s);
        a.end_keys = sorted;
        int* marks = room<int>(mark, end_room);
        int* places = room<int>(place, end_room);
        mark_ends(a, marks, s);
        summed(marks, places, ends, s);
        a.place = places;
        Key* different = room<Key>(end, end_room);
        take_ends(a, different, s);
        a.ends = different;

        // The segments over the slabs, by height in each.
        a.slab = room<int>(slab, static_cast<std::size_t>(count));
        int* covers = room<int>(cuts_of, static_cast<std::size_t>(count) + 1);
        int* cover_first = room<int>(cut_first, static_cast<std::size_t>(count) + 1);
        count_cuts(a, covers, s);
        summed(covers, cover_first, count, s);
        a.cut_first = cover_first;
        const long long cut_total = device_steps::sum_of(covers, count, s);
        if (cut_total == 0 || cut_total > MOST) {
            return cut_total == 0;
        }
        a.cut_count = static_cast<int>(cut_total);
        const std::size_t cut_room = static_cast<std::size_t>(a.cut_count) + 1;
        PoolBlock cut(s), cut_key(s), cut_sorted(s), cut_id(s), cut_order(s), turn(s), winding(s), kept(s), kept_at(s),
            shape(s), list_first(s), from(s), pair_count(s), pair_first(s);
        a.cuts = room<SlabCut>(cut, cut_room);
        Key* cut_keys = room<Key>(cut_key, cut_room);
        Key* cut_ordered = room<Key>(cut_sorted, cut_room);
        int* cut_ids = room<int>(cut_id, cut_room);
        int* order = room<int>(cut_order, cut_room);
        write_cuts(a, cut_keys, cut_ids, s);
        device_pieces::sort_pairs(cut_keys, cut_ordered, cut_ids, order, a.cut_count, 32 + device_steps::bits_of(ends),
                                  s);
        a.cut_keys = cut_ordered;
        a.order = order;
        int* turns = room<int>(turn, cut_room);
        int* windings = room<int>(winding, cut_room);
        take_turns(a, turns, s);
        summed(turns, windings, a.cut_count, s);
        a.winding = windings;

        // The trapezoids, and the pairs of one at +0 and one at -0 of a job that reach a common abscissa.
        int* keep = room<int>(kept, cut_room);
        int* keep_at = room<int>(kept_at, cut_room);
        mark_trapezoids(a, keep, s);
        summed(keep, keep_at, a.cut_count, s);
        a.kept_at = keep_at;
        a.trapezoids = room<Trapezoid>(shape, cut_room);
        a.list_first = room<int>(list_first, 2 * jobs.size() + 1);
        write_trapezoids(a, s);
        a.from = room<int>(from, cut_room);
        int* pairs_of = room<int>(pair_count, cut_room);
        int* pair_at = room<int>(pair_first, cut_room);
        count_pairs(a, pairs_of, s);
        summed(pairs_of, pair_at, a.cut_count, s);
        a.pair_first = pair_at;
        const long long pair_total = device_steps::sum_of(pairs_of, a.cut_count, s);
        if (pair_total == 0 || pair_total > MOST / 32) {
            return pair_total == 0;
        }

        // What the pairs share inside their faces.
        const int pairs = static_cast<int>(pair_total);
        const std::size_t pair_room = static_cast<std::size_t>(pairs) + 1;
        PoolBlock corners_of(s), corner_place(s), some(s), polygon_place(s), full(s), corner(s), corner_first(s),
            job_first(s);
        int* sizes = room<int>(corners_of, pair_room);
        int* size_at = room<int>(corner_place, pair_room);
        int* flags = room<int>(some, pair_room);
        int* number = room<int>(polygon_place, pair_room);
        int* over = room<int>(full, 1);
        device_steps::empty(over, sizeof(int), s);
        count_corners(a, pairs, sizes, flags, over, s);
        summed(sizes, size_at, pairs, s);
        summed(flags, number, pairs, s);
        int told[3];
        const int* from_device[3] = {over, size_at + pairs, number + pairs};
        for (int k = 0; k < 3; ++k) {
            check(cudaMemcpyAsync(told + k, from_device[k], sizeof(int), cudaMemcpyDeviceToHost, s),
                  "the polygons' counts down");
        }
        check(cudaStreamSynchronize(s), "the polygons counted");
        if (told[0] != 0) {
            return false;
        }
        const std::size_t corner_count = static_cast<std::size_t>(told[1]),
                          polygons = static_cast<std::size_t>(told[2]);
        V2* corner_to = room<V2>(corner, corner_count);
        int* first_to = room<int>(corner_first, polygons + 1);
        int* job_to = room<int>(job_first, jobs.size() + 1);
        write_polygons(a, pairs, size_at, number, corner_to, first_to, job_to, s);
        bring(made.polygon_first, job_to, jobs.size() + 1, s);
        bring(made.corner_first, first_to, polygons + 1, s);
        bring(made.corners, corner_to, corner_count, s);
        check(cudaStreamSynchronize(s), "the polygons made");
        made.corner_first.back() = static_cast<int>(corner_count);
        return true;
    }

}  // namespace bolt::device_section
