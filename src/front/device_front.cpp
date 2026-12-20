// The device's front end of a scene's line-built cells made once, from the scene to the sparse operators of the solve
// (the program build_field_gpu is its command line, read_scene front=device its frame's): the scene cut into cells with
// the steps of the ownership on the device, assembled with the empty space's table, hand-over and neighbours on the
// device, each cell's field part walked and posted on the device and the operators' shares and blocks made there
// (see device_front.hpp for the keys). The code is the program's, moved into the library; the diagnostics it has
// (cpu=1, post_check=1, ops=check, the other =check keys) are kept.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <exception>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <nvtx3/nvToolsExt.h>
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_front.hpp"
#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "bolt/frontend/triangles/optix/handover/device_handover.hpp"
#include "bolt/frontend/triangles/optix/neighbours/device_neighbours.hpp"
#include "bolt/frontend/triangles/optix/own/device_groups.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/frontend/triangles/optix/own/device_sections.hpp"
#include "bolt/frontend/triangles/optix/own/device_twice.hpp"
#include "bolt/frontend/triangles/optix/pieces/device_pieces.hpp"
#include "bolt/frontend/triangles/optix/supports/device_merge.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/triangles/optix/own/device_cut.hpp"
#include "bolt/frontend/triangles/optix/operators/device_operators.hpp"
#include "bolt/frontend/triangles/optix/post/device_fields.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"
#include "bolt/frontend/triangles/optix/walk/walk_structures.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/field_files.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real milliseconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t0).count();
    }

    // Where two products first differ (the exits, the losses, the lists of the hand-on and the beams), or "".
    std::string first_difference(const BuiltFieldPart& a, const BuiltFieldPart& b) {
        const auto same_colour = [](Colour x, Colour y) { return x.x == y.x && x.y == y.y && x.z == y.z; };
        if (a.exit_start != b.exit_start) {
            for (std::size_t e = 0; e + 1 < std::min(a.exit_start.size(), b.exit_start.size()); ++e) {
                if (a.exit_start[e + 1] - a.exit_start[e] != b.exit_start[e + 1] - b.exit_start[e]) {
                    return "the exits of in-entry " + std::to_string(e) + ": " +
                           std::to_string(a.exit_start[e + 1] - a.exit_start[e]) + " against " +
                           std::to_string(b.exit_start[e + 1] - b.exit_start[e]);
                }
            }
            return "the exits' starts";
        }
        for (std::size_t k = 0; k < a.exits.size(); ++k) {
            const BuiltExit& x = a.exits[k];
            const BuiltExit& y = b.exits[k];
            const std::string at = "exit " + std::to_string(k) + ": ";
            if (x.key != y.key) {
                return at + "key";
            }
            if (x.out != y.out || x.face != y.face) {
                return at + "out-entry " + std::to_string(x.out) + " against " + std::to_string(y.out);
            }
            if (x.st.x != y.st.x || x.st.y != y.st.y) {
                char text[160];
                std::snprintf(text, sizeof text, "st (%.9g %.9g) against (%.9g %.9g)", x.st.x, x.st.y, y.st.x, y.st.y);
                return at + text;
            }
            if (!same_colour(x.direction, y.direction)) {
                return at + "direction";
            }
            if (!same_colour(x.weight, y.weight) || x.start != y.start) {
                return at + "weight";
            }
            if (x.field_law != y.field_law) {
                return at + "field law";
            }
        }
        for (std::size_t e = 0; e < a.losses.absorbed.size(); ++e) {
            const std::string at = "in-entry " + std::to_string(e) + ": ";
            if (!same_colour(a.losses.absorbed[e], b.losses.absorbed[e])) {
                return at + "absorbed";
            }
            if (!same_colour(a.losses.cut[e], b.losses.cut[e])) {
                return at + "cut";
            }
            if (!same_colour(a.losses.lost[e], b.losses.lost[e])) {
                return at + "lost";
            }
            if (!same_colour(a.column_se[e], b.column_se[e])) {
                return at + "column error";
            }
        }
        if (a.rays != b.rays || a.answers != b.answers) {
            return "the lines or answers by in-entry";
        }
        if (a.hand_out != b.hand_out || a.hand_value != b.hand_value) {
            return "the hand-on lists";
        }
        if (a.in_spread != b.in_spread || a.beam_side != b.beam_side) {
            return "the spreads or beams";
        }
        return "";
    }

    // The host's post against the device's of the same walks: by field, the entries that differ (integers) or the
    // largest absolute and relative differences (reals).
    struct FieldDifference {
        long compared = 0, differ = 0;
        Real absolute = 0.0f, relative = 0.0f;
    };
    struct PostComparison {
        std::map<std::string, FieldDifference> fields;
    };

    void compare_integer(PostComparison& out, const std::string& name, long a, long b) {
        FieldDifference& d = out.fields[name];
        ++d.compared;
        d.differ += a != b ? 1 : 0;
    }

    void compare_real(PostComparison& out, const std::string& name, Real a, Real b) {
        FieldDifference& d = out.fields[name];
        ++d.compared;
        const Real gap = std::fabs(a - b), size = std::max(std::fabs(a), std::fabs(b));
        d.differ += a != b ? 1 : 0;
        d.absolute = std::max(d.absolute, gap);
        if (size > 0.0f) {
            d.relative = std::max(d.relative, gap / size);
        }
    }

    void compare_colour(PostComparison& out, const std::string& name, Colour a, Colour b) {
        compare_real(out, name, a.x, b.x);
        compare_real(out, name, a.y, b.y);
        compare_real(out, name, a.z, b.z);
    }

    void compare_post(const BuiltFieldPart& a, const BuiltFieldPart& b, PostComparison& out) {
        const auto integers = [&](const std::string& name, const auto& x, const auto& y) {
            compare_integer(out, name + " (length)", static_cast<long>(x.size()), static_cast<long>(y.size()));
            for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
                compare_integer(out, name, static_cast<long>(x[i]), static_cast<long>(y[i]));
            }
        };
        const auto reals = [&](const std::string& name, const std::vector<Real>& x, const std::vector<Real>& y) {
            compare_integer(out, name + " (length)", static_cast<long>(x.size()), static_cast<long>(y.size()));
            for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
                compare_real(out, name, x[i], y[i]);
            }
        };
        const auto colours = [&](const std::string& name, const std::vector<Colour>& x, const std::vector<Colour>& y) {
            compare_integer(out, name + " (length)", static_cast<long>(x.size()), static_cast<long>(y.size()));
            for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
                compare_colour(out, name, x[i], y[i]);
            }
        };
        integers("exit_start", a.exit_start, b.exit_start);
        integers("hand_start", a.hand_start, b.hand_start);
        integers("hand_out", a.hand_out, b.hand_out);
        integers("rays", a.rays, b.rays);
        integers("answers", a.answers, b.answers);
        integers("beam_side", a.beam_side, b.beam_side);
        integers("in_side", a.in_side, b.in_side);
        compare_integer(out, "slots", a.slots, b.slots);
        compare_integer(out, "totals", a.total_rays, b.total_rays);
        compare_integer(out, "totals", a.total_answers, b.total_answers);
        compare_integer(out, "totals", a.total_events, b.total_events);
        compare_integer(out, "totals", a.total_line_draws, b.total_line_draws);
        compare_integer(out, "exits (length)", static_cast<long>(a.exits.size()), static_cast<long>(b.exits.size()));
        for (std::size_t k = 0; k < std::min(a.exits.size(), b.exits.size()); ++k) {
            const BuiltExit& x = a.exits[k];
            const BuiltExit& y = b.exits[k];
            compare_integer(out, "exits order (key, out, face, field law)",
                            x.key == y.key && x.out == y.out && x.face == y.face && x.field_law == y.field_law ? 0 : 1,
                            0);
            compare_real(out, "exits st", x.st.x, y.st.x);
            compare_real(out, "exits st", x.st.y, y.st.y);
            compare_colour(out, "exits direction", x.direction, y.direction);
            compare_colour(out, "exits weight", x.weight, y.weight);
            compare_real(out, "exits start", x.start, y.start);
        }
        reals("hand_value", a.hand_value, b.hand_value);
        reals("in_spread", a.in_spread, b.in_spread);
        reals("in_spread_noise", a.in_spread_noise, b.in_spread_noise);
        reals("in_fine", a.in_fine, b.in_fine);
        reals("in_fine_noise", a.in_fine_noise, b.in_fine_noise);
        reals("in_holes", a.in_holes, b.in_holes);
        colours("column_se", a.column_se, b.column_se);
        colours("losses.absorbed", a.losses.absorbed, b.losses.absorbed);
        colours("losses.cut", a.losses.cut, b.losses.cut);
        colours("losses.lost", a.losses.lost, b.losses.lost);
        colours("losses.unresolved", a.losses.unresolved, b.losses.unresolved);
        compare_integer(out, "beam (length)", static_cast<long>(a.beam.size()), static_cast<long>(b.beam.size()));
        for (std::size_t k = 0; k < std::min(a.beam.size(), b.beam.size()); ++k) {
            compare_real(out, "beam.n_eff", a.beam[k].n_eff, b.beam[k].n_eff);
            compare_real(out, "beam.spread", a.beam[k].spread, b.beam[k].spread);
        }
    }

    void print_comparison(const PostComparison& c) {
        for (const auto& [name, d] : c.fields) {
            std::printf("  %-44s compared %10ld, differ %8ld, max abs %.3g, max rel %.3g\n", name.c_str(), d.compared,
                        d.differ, d.absolute, d.relative);
        }
    }

    // A run's stage times (run 0: the one run, printed as before; else "run N: " ahead).
    void print_times(long run, Real walks_ms, const DeviceWalkTimes& times, const DeviceFieldTimes& ft) {
        if (run > 0) {
            std::printf("run %ld: ", run);
        }
        std::printf("time (ms): device fields %.2f (prepare %.2f, device %.2f [allocate %.2f, "
                    "plan lines %.2f, draw lines %.2f, kernel %.2f], beside the walks: post slots %.2f, post arrays "
                    "%.2f, post upload %.2f; "
                    "post wait %.2f, sort %.2f, post kernels 1 %.2f, grids %.2f, post kernels 2 %.2f, product down "
                    "%.2f, by cell %.2f%s) | total %.2f\n",
                    walks_ms, times.prepare, times.device, times.allocate, times.plan, times.lines, times.walk,
                    ft.slots, ft.host_arrays, ft.upload, ft.prep_wait, ft.sort, ft.before_grids, ft.grids,
                    ft.after_grids, ft.product_download, ft.assemble, ft.outgrown ? ", grids outgrew their room" : "",
                    walks_ms);
    }

    // The sparse values of two scenes' operators, joined by cell, block, row and column (a place one of them does not
    // have counts as 0 there): the differences, and the largest of those of a column's sum.
    void print_operators_difference(const Operators& a, const Operators& b) {
        constexpr Real LARGE = 1e-3f;
        long values = 0, alone = 0, large = 0, columns = 0, columns_large = 0, unlike = 0;
        Real most = 0.0f, sum = 0.0f, column_most = 0.0f;
        for (std::size_t u = 0; u < a.parts.size(); ++u) {
            if (!a.parts[u] && !b.parts[u]) {
                continue;
            }
            if (!a.parts[u] || !b.parts[u] || a.parts[u]->blocks.size() != b.parts[u]->blocks.size()) {
                ++unlike;
                continue;
            }
            for (std::size_t k = 0; k < a.parts[u]->blocks.size(); ++k) {
                const Block &p = a.parts[u]->blocks[k], &q = b.parts[u]->blocks[k];
                const auto *x = std::get_if<SparseBlock>(&p.payload), *y = std::get_if<SparseBlock>(&q.payload);
                if (!x || !y || p.arrival != q.arrival || !(p.from == q.from) || !(p.to == q.to)) {
                    ++unlike;
                    continue;
                }
                struct Both {
                    Colour d;
                    int in = 0;
                };
                std::map<std::pair<int, int>, Both> at;
                for (std::size_t i = 0; i < x->vals.size(); ++i) {
                    Both& e = at[{x->cols[i], x->rows[i]}];
                    e.d = e.d + x->vals[i];
                    e.in |= 1;
                }
                for (std::size_t i = 0; i < y->vals.size(); ++i) {
                    Both& e = at[{y->cols[i], y->rows[i]}];
                    e.d = e.d - y->vals[i];
                    e.in |= 2;
                }
                const auto size = [](Colour d) { return std::max({std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)}); };
                std::map<int, Colour> column;
                for (const auto& [place, e] : at) {
                    most = std::max(most, size(e.d));
                    sum += size(e.d);
                    large += size(e.d) > LARGE ? 1 : 0;
                    alone += e.in != 3 ? 1 : 0;
                    ++values;
                    column[place.first] = column[place.first] + e.d;
                }
                for (const auto& [c, d] : column) {
                    ++columns;
                    columns_large += size(d) > LARGE ? 1 : 0;
                    column_most = std::max(column_most, size(d));
                }
            }
        }
        std::printf("operators against the host's: blocks unlike %ld; values %ld, in one only %ld, differ by at most "
                    "%.3e, in the mean %.3e, by more than %.0e %ld; columns' sums %ld, differ by at most %.3e, by more "
                    "than %.0e %ld\n",
                    unlike, values, alone, most, values > 0 ? sum / static_cast<Real>(values) : Real(0.0f), LARGE,
                    large, columns, column_most, LARGE, columns_large);
    }

    // The device's hand-over against the host's: the values that only one has, and the others' largest difference.
    void compare_triplets(const Triplets& want, const Triplets& made) {
        const auto sorted = [](const Triplets& t) {
            std::vector<std::pair<long long, Real>> v;
            for (std::size_t k = 0; k < t.vals.size(); ++k) {
                v.push_back({(static_cast<long long>(t.cols[k]) << 32) | t.rows[k], t.vals[k]});
            }
            std::sort(v.begin(), v.end());
            return v;
        };
        const auto a = sorted(want), b = sorted(made);
        std::size_t i = 0, j = 0;
        long long alone = 0, unlike = 0;
        Real largest = 0.0f, largest_alone = 0.0f;
        while (i < a.size() || j < b.size()) {
            if (j == b.size() || (i < a.size() && a[i].first < b[j].first)) {
                ++alone;
                largest_alone = std::max(largest_alone, a[i++].second);
            } else if (i == a.size() || b[j].first < a[i].first) {
                ++alone;
                largest_alone = std::max(largest_alone, b[j++].second);
            } else {
                unlike += a[i].second != b[j].second ? 1 : 0;
                largest = std::max(largest, std::abs(a[i++].second - b[j++].second));
            }
        }
        bool in_order = true;
        for (std::size_t k = 1; k < made.vals.size(); ++k) {
            in_order = in_order && (made.cols[k - 1] < made.cols[k] ||
                                    (made.cols[k - 1] == made.cols[k] && made.rows[k - 1] < made.rows[k]));
        }
        std::printf(
            "hand-over check: %zu values, the host's %zu; %lld of one alone (%.2e at most), %lld differ by %.2e "
            "at most; %s\n",
            b.size(), a.size(), alone, largest_alone, unlike, largest, in_order ? "in order" : "OUT OF ORDER");
    }

    // The device's pieces against the host's: their number and places, areas, twins, polygons, and what was dropped.
    void compare_pieces(const Interface& want, const Interface& made) {
        const auto polygons = [](const Interface& f) {
            std::size_t n = 0;
            for (const PositionPiece& p : f.pieces) {
                n += p.polygons.size();
            }
            return n;
        };
        const auto lost = [](const Interface& f) {
            Real a = 0.0f;
            for (const DroppedPiece& d : f.dropped) {
                a += d.area;
            }
            return a;
        };
        std::size_t places = 0, twins = 0;
        Real largest = 0.0f, centroid = 0.0f;
        const std::size_t n = std::min(want.pieces.size(), made.pieces.size());
        for (std::size_t p = 0; p < n; ++p) {
            const PositionPiece &x = want.pieces[p], &y = made.pieces[p];
            const bool same = x.cell == y.cell && x.face == y.face && x.part == y.part && x.iu == y.iu && x.iv == y.iv;
            places += same ? 0 : 1;
            twins += want.twin[p] == made.twin[p] ? 0 : 1;
            if (same) {
                largest = std::max(largest, std::abs(x.area - y.area) / x.area);
                centroid = std::max(centroid, std::abs(centroid_key(x.polygons) - centroid_key(y.polygons)));
            }
        }
        std::printf(
            "pieces check: %zu pieces, the host's %zu; %zu in another place, %zu with another twin; areas "
            "differ by %.2e at most, centroids' keys by %.2e; %zu polygons, the host's %zu; dropped %zu of area "
            "%.2e, the host's %zu of %.2e\n",
            made.pieces.size(), want.pieces.size(), places, twins, largest, centroid, polygons(made), polygons(want),
            made.dropped.size(), lost(made), want.dropped.size(), lost(want));
    }

}  // namespace

int bolt::device_front(const DeviceFrontOptions& options, DeviceFrontResult& result) {
    // Every kernel loaded while the device starts, beside the threads' own work: loaded at its first launch, each
    // stage waits for its kernels.
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    const auto word = [&](const char* k, const char* fallback) {
        const auto it = options.keys.find(k);
        return it == options.keys.end() ? std::string(fallback) : it->second;
    };
    const auto integer = [&](const char* k, long fallback) {
        const auto it = options.keys.find(k);
        return it == options.keys.end() ? fallback : std::stol(it->second);
    };
    const std::string name = options.name;
    const int width = options.width, height = options.height;
    const FieldBuildCounts defaults{};
    const int n = static_cast<int>(integer("n", 8)), K = static_cast<int>(integer("K", 4));
    const int lp = static_cast<int>(integer("lp", defaults.l_p)), ld = static_cast<int>(integer("ld", defaults.l_d));
    const std::uint64_t stream = static_cast<std::uint64_t>(integer("stream", 11) + 7919 * integer("batch", 0));
    const std::string share_name = word("share", "needed"), handon = word("handon", "none");
    const bool cpu = integer("cpu", 0) != 0;
    // device=0: the host builder alone (any material), its time and its walks' work, for comparison.
    const bool device = integer("device", 1) != 0;
    // The formula kind: the shared stages only (the cells are expressed by the host, which reads every piece).
    const bool formula_kind = options.kind && options.kind->formula;
    // table=host: the empty space's table made by the host, for comparison (device=0 as well).
    const std::string table_place = word("table", "device");
    if (table_place != "device" && table_place != "host") {
        std::fprintf(stderr, "build_field_gpu: table= is device or host\n");
        return 2;
    }
    // near=host: the pieces' neighbours made by the host; near=check: by both, compared value by value.
    const std::string near_place = word("near", "device");
    if (near_place != "device" && near_place != "host" && near_place != "check") {
        std::fprintf(stderr, "build_field_gpu: near= is device, host or check\n");
        return 2;
    }
    // group=host: the triangles' plane numbers made by the host; group=check: by both, compared.
    const std::string group_place = word("group", "device");
    if (group_place != "device" && group_place != "host" && group_place != "check") {
        std::fprintf(stderr, "build_field_gpu: group= is device, host or check\n");
        return 2;
    }
    // cut=host: the triangles cut by the threads here.
    const std::string cut_place = word("cut", "device");
    if (cut_place != "device" && cut_place != "host") {
        std::fprintf(stderr, "build_field_gpu: cut= is device or host\n");
        return 2;
    }
    // merge=host: the contact classes joined by the threads here; merge=check: on the device, its areas held
    // against the areas given.
    const std::string merge_place = word("merge", "device");
    if (merge_place != "device" && merge_place != "host" && merge_place != "check") {
        std::fprintf(stderr, "build_field_gpu: merge= is device, host or check\n");
        return 2;
    }
    // pieces=host: the parts' open supports, pieces and twins made by the threads here; pieces=check: on the
    // device, and held against the host's.
    const std::string pieces_place = word("pieces", "device");
    if (pieces_place != "device" && pieces_place != "host" && pieces_place != "check") {
        std::fprintf(stderr, "build_field_gpu: pieces= is device, host or check\n");
        return 2;
    }
    // hand=host: the hand-over made by the threads here; hand=check: by both, compared value by value.
    const std::string hand_place = word("hand", "device");
    if (hand_place != "device" && hand_place != "host" && hand_place != "check") {
        std::fprintf(stderr, "build_field_gpu: hand= is device, host or check\n");
        return 2;
    }
    // ops=host: the operators' shares and blocks made by the host; ops=check: by both, compared.
    const std::string ops_place = word("ops", "device");
    if (ops_place != "device" && ops_place != "host" && ops_place != "check") {
        std::fprintf(stderr, "build_field_gpu: ops= is device, host or check\n");
        return 2;
    }
    // twice=host: the search for a surface given twice by the threads here.
    const std::string twice_place = word("twice", "device");
    if (twice_place != "device" && twice_place != "host") {
        std::fprintf(stderr, "build_field_gpu: twice= is device or host\n");
        return 2;
    }
    // sections=host: the meshes indexed and cut by the threads here.
    const std::string section_place = word("sections", "device");
    if (section_place != "device" && section_place != "host") {
        std::fprintf(stderr, "build_field_gpu: sections= is device or host\n");
        return 2;
    }
    // keep=host: the cells' pieces made and held by the host.
    std::string keep_place = word("keep", "device");
    if (keep_place != "device" && keep_place != "host") {
        std::fprintf(stderr, "build_field_gpu: keep= is device or host\n");
        return 2;
    }
    if (formula_kind) {
        // The formula reads every piece: the cut's pieces come to the host.
        keep_place = "host";
    }
    const long repeat = integer("repeat", 1);
    if (repeat < 1) {
        std::fprintf(stderr, "build_field_gpu: repeat= is a count of at least 1\n");
        return 2;
    }
    // The hand-over's lattice and the empty space's table: read_scene's (hm=8, TABLE_S = 8).
    const int HANDOVER_M = options.handover_m, TABLE_S = options.table_s;
    const int table_rays = static_cast<int>(integer("trays", TABLE_RAYS_DEFAULT));

    // The device's start, then the table's and the walks' pipelines (of no scene), made on a thread of their own
    // beside the scene's setup on the host.
    const auto t_build = Clock::now();
    // The table's pipeline is wanted first, before the thread ends.
    std::unique_ptr<TablePipeline> table_pipeline;
    std::promise<void> table_ready;
    std::unique_ptr<WalkPipeline> pipeline;
    Real device_ms = 0.0f;
    std::exception_ptr device_error;
    std::thread starting;
    if (device) {
        starting = std::thread([&]() {
            try {
                nvtxRangePushA("setup: device start and walk pipeline (beside the scene's)");
                device_ms = device_start();
                table_pipeline = std::make_unique<TablePipeline>();
                table_ready.set_value();
                if (device_front_started_hook) {
                    device_front_started_hook();
                }
                if (!formula_kind) {
                    pipeline = std::make_unique<WalkPipeline>();
                }
                nvtxRangePop();
            } catch (...) {
                device_error = std::current_exception();
                if (!table_pipeline) {
                    table_ready.set_exception(device_error);
                }
            }
        });
    }
    struct Joined {
        std::thread& t;
        ~Joined() {
            if (t.joinable()) {
                t.join();
            }
        }
    } joined{starting};
    nvtxRangePushA("setup: scene, cells, assembly");
    auto t0 = Clock::now();
    std::shared_ptr<const Scene> scene = options.scene;
    const std::string materials = word("materials", "scene");
    if (!scene) {
        Scene loaded = load_scene(name, width, height);
        if (materials == "lambert") {
            // The proxy of the scene's geometry: every surface a Lambert one of its albedo, flat and opaque.
            for (Material& m : loaded.materials) {
                const Colour rho = m.rho, emitted = m.emitted;
                m = Material{};
                m.rho = rho;
                m.emitted = emitted;
            }
            for (Triangle& t : loaded.triangles) {
                t.normal = {};
            }
        } else if (materials != "scene") {
            std::fprintf(stderr, "build_field_gpu: materials= is scene or lambert\n");
            return 2;
        }
        scene = std::make_shared<const Scene>(std::move(loaded));
    }
    const long given_events = integer("events", 0);
    const int events = given_events > 0 ? static_cast<int>(given_events) : walk_cut(largest_albedo(*scene));
    KindChoice kind;
    if (options.kind) {
        kind = *options.kind;
    } else {
        kind.formula = false;
        kind.lattice.l_p = lp;
        kind.lattice.l_d = ld;
    }
    // The scene's triangles, sent up once for the ownership's steps on the device.
    DeviceTriangles triangles;
    PlaneGrouper grouper;
    if (device && group_place != "host") {
        grouper = [&](const Scene& sc, std::vector<int>& group) {
            const auto t1 = Clock::now();
            // Kept on the device where the steps that read them run there.
            const bool down =
                group_place == "check" || cut_place == "host" || keep_place == "host" || twice_place == "host";
            if (!device_plane_groups(sc, triangles, down ? &group : nullptr)) {
                std::printf("plane groups: the launches did not end, the host groups\n");
                return false;
            }
            std::printf("plane groups on the device: %.1f ms\n", milliseconds_since(t1));
            if (group_place == "check") {
                const std::vector<int> want = plane_groups(sc);
                long long differ = 0;
                for (std::size_t i = 0; i < want.size(); ++i) {
                    differ += want[i] != group[i] ? 1 : 0;
                }
                const int groups = want.empty() ? 0 : 1 + *std::max_element(want.begin(), want.end());
                std::printf("plane groups check: %zu triangles, %d groups, %lld differ\n", want.size(), groups, differ);
            }
            return true;
        };
    }
    CutMaker cutter;
    if (device && cut_place != "host") {
        cutter = [&](const CutScene& c, TriangleCut& cut) {
            const auto t1 = Clock::now();
            if (!device_cut(c, cut, triangles, nullptr, keep_place == "device")) {
                std::printf("cut: the device gives none, the host cuts\n");
                return false;
            }
            std::printf("cut on the device%s: %.1f ms\n", cut.keep ? ", the pieces kept there" : "",
                        milliseconds_since(t1));
            return true;
        };
    }
    TwiceCheck none_twice;
    if (device && twice_place != "host") {
        none_twice = [&](const Scene& sc, const std::vector<int>& plane) {
            const auto t1 = Clock::now();
            long long pairs = 0;
            const bool none = device_none_twice(sc, plane, triangles, &pairs);
            std::printf("surfaces given twice sought on the device: %lld pairs, %s, %.1f ms\n", pairs,
                        none ? "none" : "some", milliseconds_since(t1));
            return none;
        };
    }
    SectionMaker section_maker;
    if (device && section_place != "host") {
        section_maker = [&](const Scene& sc, const std::vector<SectionFace>& faces, MadeSections& made) {
            const auto t1 = Clock::now();
            const bool done = device_sections(sc, faces, triangles, made);
            std::printf("meshes' sections on the device: %zu jobs, %.1f ms\n", made.jobs.size(),
                        milliseconds_since(t1));
            return done;
        };
    }
    // Found while the triangles are packed for the device.
    TrianglesSize size_of;
    if (cutter) {
        size_of = [&](const Scene& sc) { return triangles.of(sc).size; };
    }
    UnifiedScene unified = unified_scene(scene, n, K, {}, kind, grouper, cutter, none_twice, section_maker, size_of);
    const Real cells_ms = milliseconds_since(t0);
    {
        std::uint64_t all = 0;
        for (const UnifiedCell& c : unified.cells) {
            all = all * 1099511628211ULL + c.declaration.content;
        }
        std::printf("content ids %016llx\n", static_cast<unsigned long long>(all));
    }
    // A table the device refuses (an interface beyond its kernels' room) is the host's.
    // The device's stays in its memory; the host's copy, which the operators alone read, comes down on a thread of
    // its own beside the walks.
    Real table_ms = 0.0f;
    std::optional<DeviceTable> table_there;
    EmptyTable table_down;
    std::exception_ptr down_error;
    std::thread bringing;
    const Joined brought{bringing};
    const EmptyTableMaker make_table = [&](const Interface& itf, int s, Real c) {
        const auto t1 = Clock::now();
        EmptyTable made;
        bool host = !device || table_place == "host";
        if (!host) {
            try {
                table_there.emplace(table_on_device(
                    itf, s, c,
                    [&]() -> const TablePipeline& {
                        const auto t2 = Clock::now();
                        table_ready.get_future().get();
                        std::printf("the table's pipeline: %.1f ms, waited for %.1f ms\n", table_pipeline->setup_ms(),
                                    milliseconds_since(t2));
                        return *table_pipeline;
                    },
                    nullptr, table_rays));
                bringing = std::thread([&]() {
                    try {
                        table_down = table_there->host();
                    } catch (...) {
                        down_error = std::current_exception();
                    }
                });
            } catch (const std::runtime_error& e) {
                std::fprintf(stderr, "build_field_gpu: %s; the host makes the table\n", e.what());
                host = true;
            }
        }
        if (host) {
            made = empty_table(itf, s, c);
        }
        table_ms = milliseconds_since(t1);
        return made;
    };
    ClassMerger merger;
    if (device && merge_place != "host") {
        merger = [&](const std::vector<ConvexSet*>& sets) {
            std::vector<Real> before;
            std::size_t given = 0;
            for (const ConvexSet* c : sets) {
                before.push_back(area(*c));
                given += c->size();
            }
            const auto t1 = Clock::now();
            if (!device_merge_classes(sets)) {
                std::printf("classes: the device joins none, the host does\n");
                return false;
            }
            const Real ms = milliseconds_since(t1);
            std::size_t left = 0;
            Real largest = 0.0f;
            for (std::size_t k = 0; k < sets.size(); ++k) {
                left += sets[k]->size();
                if (before[k] > 0.0f) {
                    largest = std::max(largest, std::abs(area(*sets[k]) - before[k]) / before[k]);
                }
            }
            std::printf("classes joined on the device: %zu sets, %zu to %zu polygons, %.1f ms\n", sets.size(), given,
                        left, ms);
            if (merge_place == "check") {
                std::printf("classes check: areas differ by %.2e at most\n", largest);
            }
            return true;
        };
    }
    // The pieces stay on the device with what they were made into.
    std::shared_ptr<HeldPieces> held_pieces;
    PieceMaker make_pieces;
    if (device && pieces_place != "host") {
        make_pieces = [&](Interface& itf, const std::vector<AssemblyCell>& cells,
                          const std::vector<std::vector<FaceCut>>& cuts) {
            const auto t1 = Clock::now();
            try {
                held_pieces = device_make_pieces(itf, cells, cuts);
            } catch (const std::runtime_error& e) {
                std::fprintf(stderr, "build_field_gpu: %s; the host makes the pieces\n", e.what());
                return false;
            }
            std::printf("pieces on the device: %zu of %zu parts, %.1f ms\n", itf.pieces.size(), itf.parts.size(),
                        milliseconds_since(t1));
            if (pieces_place == "check") {
                compare_pieces(build_interface(cells, merger), itf);
            }
            return true;
        };
    }
    // The pieces on the device, the host's put there once where it made them.
    std::mutex holding;
    const auto pieces_held = [&](const Interface& itf) -> const HeldPieces& {
        const std::lock_guard<std::mutex> one(holding);
        if (!held_pieces) {
            held_pieces = device_hold_pieces(itf);
        }
        return *held_pieces;
    };
    HandOverMaker make_hand;
    if (device && hand_place != "host") {
        make_hand = [&](const Interface& itf, int m) {
            const auto t1 = Clock::now();
            Triplets made = device_hand_over(itf, pieces_held(itf), m);
            std::printf("hand-over on the device: %zu values, %.1f ms beside the table\n", made.vals.size(),
                        milliseconds_since(t1));
            if (hand_place == "check") {
                compare_triplets(hand_over(itf, m), made);
            }
            return made;
        };
    }
    const NeighbourMaker make_near = [&](const Interface& itf) {
        const auto host_made = [&] { return PieceNeighbours{piece_neighbours(itf), piece_neighbours_across(itf)}; };
        const auto t1 = Clock::now();
        if (!device || near_place == "host") {
            return host_made();
        }
        PieceNeighbours made = device_piece_neighbours(itf, pieces_held(itf));
        std::printf("neighbours on the device: %.1f ms\n", milliseconds_since(t1));
        if (near_place == "check") {
            const PieceNeighbours want = host_made();
            // Members are compared exactly; of the lengths the largest relative difference.
            long long values = 0, differ = 0;
            Real largest = 0.0f;
            const auto compare = [&](const auto& x, const auto& y) {
                for (std::size_t p = 0; p < x.size(); ++p) {
                    values += static_cast<long long>(x[p].size());
                    bool same = x[p].size() == y[p].size();
                    for (std::size_t k = 0; same && k < x[p].size(); ++k) {
                        same = x[p][k].piece == y[p][k].piece;
                        if (same) {
                            largest = std::max(largest, std::abs(x[p][k].length - y[p][k].length) / x[p][k].length);
                        }
                    }
                    differ += same ? 0 : 1;
                }
            };
            compare(want.same, made.same);
            compare(want.across, made.across);
            std::printf("neighbours check: %lld neighbours, %lld lists differ in members, lengths by %.2e at most\n",
                        values, differ, largest);
        }
        return made;
    };
    AssembledScene assembled = assemble(unified.cells, HANDOVER_M, TABLE_S, options.table_c, options.retain_cover,
                                        make_table, make_near, merger, make_pieces, make_hand);
    const Real setup_ms = milliseconds_since(t0);
    nvtxRangePop();
    // The setup's line (with the walks' structures, once made: printed before the timed runs).
    Real waited_ms = 0.0f;
    const auto print_setup = [&](const WalkStructures* structures, const WalkInputs* inputs, const WalkRoom* room) {
        std::printf("scene %s: %zu regions, %zu triangles; lp %d ld %d events %d stream %llu; setup %.1f ms (scene "
                    "and cells %.1f, table %.1f, rest of the assembly %.1f)",
                    name.c_str(), scene->regions.size(), scene->triangles.size(), lp, ld, events,
                    static_cast<unsigned long long>(stream), setup_ms, cells_ms, table_ms,
                    setup_ms - cells_ms - table_ms);
        if (structures) {
            std::printf(", beside it device start %.1f ms and walk pipeline %.1f ms, %.1f MB (stack a thread: "
                        "raygen %u B, pipeline continuation %u B), waited for %.1f ms after it; walk structures "
                        "%.1f ms, %.1f MB",
                        device_ms, pipeline->setup_ms(), static_cast<Real>(pipeline->bytes()) / 1048576.0f,
                        pipeline->raygen_stack(), pipeline->continuation_stack(), waited_ms, structures->setup_ms(),
                        static_cast<Real>(structures->bytes()) / 1048576.0f);
        }
        if (inputs) {
            std::printf(", walk inputs %.1f ms, %.1f MB", inputs->setup_ms(),
                        static_cast<Real>(inputs->bytes()) / 1048576.0f);
        }
        if (room) {
            std::printf(", walk room %.1f ms, %.1f MB", room->ms, static_cast<Real>(room->bytes) / 1048576.0f);
        }
        std::printf("\n");
    };

    FieldBuildCounts counts;
    counts.l_p = lp;
    counts.l_d = ld;
    counts.max_events = events;
    counts.stream = stream;
    counts.share = share_name == "rays"     ? ShareSetting::ALL_RAYS
                   : share_name == "needed" ? ShareSetting::NEEDED
                                            : ShareSetting::ALL_FIELD;
    counts.hand_on = handon == "bound" ? HandOn::BOUND : handon == "point" ? HandOn::POINT_READER : HandOn::NONE;

    if (formula_kind) {
        // No line-built cell is walked: the table's host copy is brought, and the frame's host expresses the cells.
        print_setup(nullptr, nullptr, nullptr);
        if (bringing.joinable()) {
            bringing.join();
            if (down_error) {
                std::rethrow_exception(down_error);
            }
            assembled.table = std::move(table_down);
        }
        result.scene = scene;
        result.unified = std::move(unified);
        result.assembled = std::move(assembled);
        result.counts = counts;
        result.events = events;
        result.stream = stream;
        return 0;
    }

    // The cells, each content once (the framework's cache: FieldCache): `walked` the cells built, `same` the
    // cell each cell takes its product from.
    std::vector<std::size_t> walked;
    std::vector<std::size_t> same(unified.cells.size(), SIZE_MAX);
    {
        std::map<std::vector<std::uint64_t>, std::vector<std::pair<FieldKey, std::size_t>>> cache;
        for (std::size_t c = 0; c < scene->regions.size(); ++c) {
            const UnifiedCell& cell = unified.cells[c];
            const CellEntries& entries = assembled.cell_entries[c];
            if (!cell.rays.present() || entries.in_count() == 0) {
                continue;
            }
            FieldKey key = field_key(cell, entries, counts);
            auto& bucket = cache[key.words];
            for (const auto& [other, first] : bucket) {
                if (other == key) {
                    same[c] = first;
                    break;
                }
            }
            if (same[c] == SIZE_MAX) {
                same[c] = c;
                walked.push_back(c);
                bucket.emplace_back(std::move(key), c);
            }
        }
    }
    const long n_walked = static_cast<long>(walked.size());
    // The regions' arrays of every cell walked (the scene's: made once, as the walks' structures are).
    std::vector<RegionArrays> regions(walked.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < n_walked; ++i) {
        regions[static_cast<std::size_t>(i)] = unified.regions[walked[static_cast<std::size_t>(i)]].arrays();
    }
    if (!device) {
        print_setup(nullptr, nullptr, nullptr);
        nvtxRangePushA("host builder");
        t0 = Clock::now();
        std::vector<long> answers;
        long exits = 0, events = 0, entries = 0;
        for (const std::size_t c : walked) {
            const BuiltFieldPart b = build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false);
            for (const auto a : b.answers) {
                answers.push_back(static_cast<long>(a));
            }
            exits += static_cast<long>(b.exits.size());
            events += static_cast<long>(b.total_events);
            entries += assembled.cell_entries[c].in_count();
        }
        const Real host_ms = milliseconds_since(t0);
        nvtxRangePop();
        std::sort(answers.begin(), answers.end());
        long total = 0;
        for (const long a : answers) {
            total += a;
        }
        const auto at = [&](Real q) {
            return answers.empty() ? 0L : answers[static_cast<std::size_t>(q * static_cast<Real>(answers.size() - 1))];
        };
        std::printf("host only: cells built %ld, in-entries %ld, exits %ld, events %ld; answers an in-entry: mean "
                    "%.2f, median %ld, p90 %ld, p99 %ld, max %ld, total %ld; host builder %.2f ms\n",
                    n_walked, entries, exits, events,
                    answers.empty() ? 0.0f : static_cast<Real>(total) / static_cast<Real>(answers.size()), at(0.5f),
                    at(0.9f), at(0.99f), at(1.0f), total, host_ms);
        return 0;
    }
    for (std::size_t i = 0; i < walked.size(); ++i) {
        const std::string refusal = device_walk_refusal(regions[i]);
        if (!refusal.empty()) {
            std::fprintf(stderr, "build_field_gpu: the cell %s holds %s, which the device does not walk\n",
                         scene->regions[walked[i]].name.c_str(), refusal.c_str());
            return 3;
        }
    }
    // The walks of every cell in one launch.
    std::vector<DeviceWalkCell> jobs;
    for (std::size_t i = 0; i < walked.size(); ++i) {
        const std::size_t c = walked[i];
        jobs.push_back({&regions[i], &unified.cells[c].geometry, &assembled.cell_entries[c]});
    }
    // The device's start and the walks' pipeline waited for.
    nvtxRangePushA("setup: wait for the device's start");
    t0 = Clock::now();
    starting.join();
    if (device_error) {
        std::rethrow_exception(device_error);
    }
    waited_ms = milliseconds_since(t0);
    nvtxRangePop();
    // On a thread of their own (the device builds them) the walks' OptiX structures, made once from the cells'
    // regions (the same pieces every run), and the device's memory of a run's walks and post, set aside from the
    // device's pool once, beside the walks' inputs.
    std::unique_ptr<WalkStructures> made_structures;
    WalkRoom room;
    std::exception_ptr structures_error;
    std::thread building([&]() {
        try {
            nvtxRangePushA("setup: walk structures");
            made_structures = std::make_unique<WalkStructures>(*pipeline, jobs);
            nvtxRangePop();
            nvtxRangePushA("setup: walk room");
            room = reserve_device_fields(jobs, *made_structures, counts);
            nvtxRangePop();
        } catch (...) {
            structures_error = std::current_exception();
        }
    });
    const Joined built_structures{building};
    // The walks' inputs of the scene (the regions, entry pieces, faces, materials, textures, tables), made once.
    nvtxRangePushA("setup: walk inputs");
    const WalkInputs inputs(jobs);
    nvtxRangePop();
    building.join();
    if (structures_error) {
        std::rethrow_exception(structures_error);
    }
    const WalkStructures& structures = *made_structures;
    print_setup(&structures, &inputs, &room);
    // The setup's time on the wall: from the program's start to the runs.
    const Real setup_wall_ms = milliseconds_since(t_build);
    Real build_wall_ms = 0.0f;
    DeviceWalkTimes times;
    DeviceFieldTimes field_times;
    // post_check=1: the walks downloaded as well, and the host's post of the same walks compared with the
    // device's, field by field.
    const bool post_check = integer("post_check", 0) != 0;
    std::vector<FieldWalks> walks;
    std::vector<BuiltFieldPart> made;
    std::shared_ptr<DeviceProduct> kept;
    Real walks_ms = 0.0f;
    // The runs before the last: their times printed, their products dropped.
    for (long run = 1; run <= repeat; ++run) {
        times = DeviceWalkTimes{};
        field_times = DeviceFieldTimes{};
        walks.clear();
        t0 = Clock::now();
        nvtxRangePushA("device fields");
        made = device_fields(jobs, structures, inputs, counts, &times, &field_times,
                             post_check && run == repeat ? &walks : nullptr, ops_place == "host" ? nullptr : &kept);
        walks_ms = milliseconds_since(t0);
        nvtxRangePop();
        if (run == 1) {
            build_wall_ms = milliseconds_since(t_build);
        }
        if (run < repeat) {
            print_times(run, walks_ms, times, field_times);
        }
    }
    std::printf("one build on the wall: setup %.1f ms + run 1 %.1f ms = "
                "%.1f ms\n",
                setup_wall_ms, build_wall_ms - setup_wall_ms, build_wall_ms);
    std::vector<std::shared_ptr<const BuiltFieldPart>> built(unified.cells.size()), host_built(unified.cells.size());
    // The builds' exits come down on a thread of their own, joined when first read.
    std::vector<BuiltFieldPart*> receiving;
    std::vector<const BuiltFieldPart*> in_order;
    for (std::size_t i = 0; i < walked.size(); ++i) {
        auto b = std::make_shared<BuiltFieldPart>(std::move(made[i]));
        receiving.push_back(b.get());
        in_order.push_back(b.get());
        built[walked[i]] = std::move(b);
    }
    std::thread exits_down;
    std::exception_ptr exits_error;
    const Joined joined_exits{exits_down};
    const auto exits_complete = [&]() {
        if (exits_down.joinable()) {
            exits_down.join();
        }
        if (exits_error) {
            std::rethrow_exception(exits_error);
        }
    };
    std::unique_ptr<OperatorMaker> maker;
    if (kept) {
        exits_down = std::thread([&]() {
            try {
                bring_exits(*kept, receiving);
            } catch (...) {
                exits_error = std::current_exception();
            }
        });
        maker = device_operator_maker(kept, in_order, exits_complete, table_there ? &*table_there : nullptr);
        if (cpu || post_check) {
            exits_complete();
        }
    }
    if (post_check) {
        nvtxRangePushA("host post");
        t0 = Clock::now();
        std::vector<std::shared_ptr<const BuiltFieldPart>> host_post(walked.size());
        for (std::size_t i = 0; i < walked.size(); ++i) {
            const std::size_t c = walked[i];
            host_post[i] = std::make_shared<const BuiltFieldPart>(
                build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false, walks[i]));
        }
        const Real host_post_ms = milliseconds_since(t0);
        nvtxRangePop();
        PostComparison comparison;
        for (std::size_t i = 0; i < walked.size(); ++i) {
            compare_post(*host_post[i], *built[walked[i]], comparison);
        }
        std::printf("post check (the host's post of the same walks, %.2f ms, against the device's):\n", host_post_ms);
        print_comparison(comparison);
    }
    // The work of the threads: answers (segments) by in-entry, in the launch's order (cell after cell), and by
    // warp the share of its threads' time that is work (mean over its threads / the longest of them).
    {
        const DeviceFacts f = device_facts();
        std::vector<long> answers;
        for (const std::size_t c : walked) {
            answers.insert(answers.end(), built[c].get()->answers.begin(), built[c].get()->answers.end());
        }
        std::vector<long> sorted = answers;
        std::sort(sorted.begin(), sorted.end());
        const auto at = [&](Real q) {
            return sorted.empty() ? 0L : sorted[static_cast<std::size_t>(q * static_cast<Real>(sorted.size() - 1))];
        };
        long total = 0;
        for (const long a : answers) {
            total += a;
        }
        Real efficiency = 0.0f;
        long warps = 0;
        for (std::size_t w0 = 0; w0 < answers.size(); w0 += static_cast<std::size_t>(f.warp)) {
            const std::size_t w1 = std::min(answers.size(), w0 + static_cast<std::size_t>(f.warp));
            long most = 0, sum = 0;
            for (std::size_t i = w0; i < w1; ++i) {
                most = std::max(most, answers[i]);
                sum += answers[i];
            }
            if (most > 0) {
                efficiency += static_cast<Real>(sum) / static_cast<Real>(most * static_cast<long>(f.warp));
            }
            ++warps;
        }
        std::printf("device: %d SMs, an SM at most %d threads and %d registers, warp %d\n", f.sms, f.threads_per_sm,
                    f.registers_per_sm, f.warp);
        std::printf("threads: %zu (warps %ld); answers an in-entry: mean %.2f, median %ld, p90 %ld, p99 %ld, max "
                    "%ld; warp efficiency %.1f%%\n",
                    answers.size(), warps,
                    answers.empty() ? 0.0f : static_cast<Real>(total) / static_cast<Real>(answers.size()), at(0.5f),
                    at(0.9f), at(0.99f), at(1.0f), warps ? 100.0f * efficiency / warps : 0.0f);
    }
    Real cpu_ms = 0.0f;
    long differ = 0, lines_total = 0, entries_total = 0;
    if (cpu) {
        for (long run = 1; run <= repeat; ++run) {
            nvtxRangePushA("host builder");
            t0 = Clock::now();
            for (const std::size_t c : walked) {
                host_built[c] = std::make_shared<const BuiltFieldPart>(
                    build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false));
            }
            cpu_ms = milliseconds_since(t0);
            nvtxRangePop();
            if (run < repeat) {
                std::printf("run %ld: host builder %.2f ms\n", run, cpu_ms);
            }
        }
        for (const std::size_t c : walked) {
            const std::string where = first_difference(*host_built[c], *built[c]);
            if (!where.empty()) {
                ++differ;
                std::printf("cell %s differs from the host's first at %s\n", scene->regions[c].name.c_str(),
                            where.c_str());
            }
        }
    }
    for (std::size_t c = 0; c < same.size(); ++c) {
        if (same[c] != SIZE_MAX) {
            built[c] = built[same[c]];
            host_built[c] = host_built[same[c]];
        }
    }
    // The operators of the solve from the device's product (the landing rule, the ray shares, the sparse blocks);
    // with cpu=1 those of the host's as well, value by value.
    {
        t0 = Clock::now();
        if (bringing.joinable()) {
            bringing.join();
            if (down_error) {
                std::rethrow_exception(down_error);
            }
            assembled.table = std::move(table_down);
        }
        const Real brought_ms = milliseconds_since(t0);
        std::vector<UnifiedCell> host_cells;
        AssembledScene host_scene;
        if (cpu) {
            host_cells = unified.cells;
            host_scene = assembled;
        }
        std::vector<UnifiedCell> check_cells;
        AssembledScene check_scene;
        if (ops_place == "check") {
            check_cells = unified.cells;
            check_scene = assembled;
        }
        t0 = Clock::now();
        nvtxRangePushA("operators");
        Operators& ops = result.ops;
        ops = prepare_operators(unified.cells, assembled, counts, {}, nullptr, nullptr, &built, maker.get());
        nvtxRangePop();
        const Real operators_ms = milliseconds_since(t0);
        std::printf("the table waited for %.1f ms; operators %.1f ms, built here %ld cells; from the scene to the "
                    "operators "
                    "on the wall: %.1f ms\n",
                    brought_ms, operators_ms, ops.builds, build_wall_ms + brought_ms + operators_ms);
        if (ops_place == "check") {
            const Operators host = prepare_operators(check_cells, check_scene, counts, {}, nullptr, nullptr, &built);
            print_operators_difference(host, ops);
            if (host.channels && ops.channels) {
                long long lists = 0, unlike = 0;
                for (std::size_t g = 0; g < host.spread.size(); ++g) {
                    const auto a = host.channels->list(static_cast<int>(g));
                    const auto b = ops.channels->list(static_cast<int>(g));
                    ++lists;
                    unlike += std::equal(a.first, a.second, b.first, b.second) ? 0 : 1;
                }
                std::printf("channels check: %lld entries, %lld lists unlike, listed %ld against %ld\n", lists, unlike,
                            host.channels->listed_faces(), ops.channels->listed_faces());
            }
            long long fine_exits = 0, fine_unlike = 0;
            for (std::size_t u = 0; u < std::max(host.exit_fine.size(), ops.exit_fine.size()); ++u) {
                const std::vector<Real> none;
                const std::vector<Real>& a = u < host.exit_fine.size() ? host.exit_fine[u] : none;
                const std::vector<Real>& b = u < ops.exit_fine.size() ? ops.exit_fine[u] : none;
                for (std::size_t k = 0; k < std::max(a.size(), b.size()); ++k) {
                    const Real x = k < a.size() ? a[k] : Real(0), y = k < b.size() ? b[k] : Real(0);
                    fine_exits += x > Real(0) ? 1 : 0;
                    fine_unlike += x != y ? 1 : 0;
                }
            }
            std::printf("landing check: %lld lines on fine content, %lld exits unlike\n", fine_exits, fine_unlike);
            Real spread = 0.0f, share = 0.0f;
            long long sizes = 0;
            for (std::size_t g = 0; g < host.spread.size(); ++g) {
                spread = std::max(spread, std::fabs(host.spread[g] - ops.spread[g]));
            }
            for (std::size_t u = 0; u < host.shares.r.size(); ++u) {
                sizes += host.shares.r[u].size() != ops.shares.r[u].size() ? 1 : 0;
                for (std::size_t i = 0; i < std::min(host.shares.r[u].size(), ops.shares.r[u].size()); ++i) {
                    share = std::max(share, std::fabs(host.shares.r[u][i] - ops.shares.r[u][i]));
                }
            }
            std::printf("operators check: spreads differ by at most %.3e, shares by %.3e, cells of unlike share "
                        "counts %lld\n",
                        spread, share, sizes);
            const auto most = [](const std::vector<Real>& a, const std::vector<Real>& b) {
                Real d = a.size() == b.size() ? Real(0) : Real(1);
                for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                    d = std::max(d, std::fabs(a[i] - b[i]));
                }
                return d;
            };
            Real moment = 0.0f;
            for (std::size_t g = 0;
                 g < std::min(check_scene.table.lines_moment.size(), assembled.table.lines_moment.size()); ++g) {
                for (std::size_t i = 0; i < 4; ++i) {
                    moment = std::max(
                        moment, std::fabs(check_scene.table.lines_moment[g][i] - assembled.table.lines_moment[g][i]));
                }
            }
            std::printf("table check: values differ by at most %.3e, retained %.3e, sink %.3e, lines' moments "
                        "%.3e\n",
                        most(check_scene.table.G.vals, assembled.table.G.vals),
                        most(check_scene.table.retained, assembled.table.retained),
                        most(check_scene.table.sink, assembled.table.sink), moment);
        }
        if (cpu) {
            print_operators_difference(
                prepare_operators(host_cells, host_scene, counts, {}, nullptr, nullptr, &host_built), ops);
        }
    }
    for (std::size_t i = 0; i < walked.size(); ++i) {
        lines_total += built[walked[i]]->total_rays;
        entries_total += assembled.cell_entries[walked[i]].in_count();
    }
    const long walked_cells = n_walked;
    std::printf("cells built %ld, in-entries %ld, lines %ld, exits %ld; launches of walks %d, the first by %d threads, "
                "lines a launch queued at most %ld; device memory %.1f MB\n",
                walked_cells, entries_total, lines_total, times.exits, times.launches, times.threads, times.queued_most,
                static_cast<Real>(times.device_bytes) / 1048576.0f);
    print_times(repeat > 1 ? repeat : 0, walks_ms, times, field_times);
    std::printf("device memory: the walks %.1f MB; walks and post %.1f MB, of which the post %.1f MB\n",
                static_cast<Real>(field_times.walk_device_bytes) / 1048576.0f,
                static_cast<Real>(times.device_bytes) / 1048576.0f,
                static_cast<Real>(field_times.device_bytes) / 1048576.0f);
    if (cpu) {
        std::printf("host builder %.2f ms; cells whose product differs from the host's: %ld of %ld\n", cpu_ms, differ,
                    walked_cells);
    }
    result.scene = scene;
    result.unified = std::move(unified);
    result.assembled = std::move(assembled);
    result.built = std::move(built);
    result.host_built = std::move(host_built);
    result.counts = counts;
    result.events = events;
    result.stream = stream;
    return 0;
}
