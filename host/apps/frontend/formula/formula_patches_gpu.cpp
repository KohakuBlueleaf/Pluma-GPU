// The patches of the formula kind's cells (frontend/formula/formula_patches.cpp, part A of the shape) made by the host
// and by the device, cell by cell, compared element by element, and timed (docs: formula-2). The scene is cut into
// cells and assembled on the host as the frame does (S0 to S7); then every formula cell's part A is made by (1) the
// original builder's code (patch_legacy.cpp, verbatim), (2) the host's refactored routine that shares its clips with
// the device (shape_a_host) and (3) the device (patch_kernels.cu), and for each cell and in all it is printed how many
// fragments, polygons, areas, centroids, signs, fragment-to-patch maps, patches, graphs and surfaces are equal bit for
// bit and the largest difference of the others. Exit 0 when every cell is equal (check=1), 1 when not, 77 when no
// device is present. Usage: formula_patches_gpu [--numerics=FILE] SCENE [key=value ...]   keys: n K lp ld (the cells'
// counts), check legacy repeat cells.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <omp.h>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "src/front/cells/formula/patch_device.hpp"
#include "patch_legacy.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;
using namespace bolt::detail;
using bolt::formula_device::SweepStats;
using bolt::formula_device::Timings;

namespace {

    using Clock = std::chrono::steady_clock;

    void dw_context_start() {
        cudaFree(nullptr);
    }

    float seconds_since(Clock::time_point t) {
        return std::chrono::duration<float>(Clock::now() - t).count();
    }

    bool same_bits(float a, float b) {
        return std::memcmp(&a, &b, sizeof a) == 0;
    }

    // What the sweeps' threads did (BOLT_PATCH_STATS=1): the members scanned along x and the pairs that reach the edge
    // test, a thread a member, a warp 32 threads in a row; lanes' use = sum over 32 times the largest, per warp.
    void print_stats(const Timings& t) {
        if (!t.have_stats) {
            return;
        }
        static const char* names[2] = {"patches' sweep", "surfaces' sweep"};
        for (int m = 0; m < 2; ++m) {
            const SweepStats& x = t.stats[m];
            if (x.threads == 0) {
                continue;
            }
            std::printf("%s: %llu threads, %llu warps; scanned %llu (mean %.1f), past the boxes %llu, edge tests %llu "
                        "(mean %.2f), edges found %llu; lanes' use: scanning %.1f of 32, edge tests %.1f of 32\n",
                        names[m], x.threads, x.warps, x.iter, static_cast<double>(x.iter) / x.threads, x.bbox, x.calls,
                        static_cast<double>(x.calls) / x.threads, x.hits,
                        32.0 * x.iter / std::max<unsigned long long>(1, x.warp_iter_max32),
                        32.0 * x.calls / std::max<unsigned long long>(1, x.warp_calls_max32));
            for (int k = 0; k < 2; ++k) {
                const unsigned long long* h = k == 0 ? x.hist_iter : x.hist_calls;
                std::printf("  %s a thread, by count + 1 in [2^b, 2^(b+1)):", k == 0 ? "scanned" : "edge tests");
                for (int b = 0; b < 32; ++b) {
                    if (h[b] != 0) {
                        std::printf(" %d:%llu", b, h[b]);
                    }
                }
                std::printf("\n");
            }
        }
    }

    // What differs between two part A's of one cell.
    struct Tally {
        long cells = 0, cells_equal = 0;
        long fragments = 0, fragment_count_differs = 0;
        long piece_entry_equal = 0, polygon_equal = 0, polygon_total = 0;
        long values = 0, values_equal = 0;
        float largest = 0.0f;
        long signs_equal = 0, patch_map_equal = 0, boxes_equal = 0;
        long patches = 0, patch_count_differs = 0, patches_equal = 0;
        long crossing_equal = 0, pieces = 0;
        long adjacent_equal = 0, surface_equal = 0, dropped_equal = 0;
    };

    void note(Tally& t, float a, float b) {
        ++t.values;
        if (same_bits(a, b)) {
            ++t.values_equal;
        } else {
            t.largest = std::max(t.largest, std::fabs(a - b));
        }
    }

    // Compares `want` (the host's) with `got`; returns whether the cell is equal in every element. `name` and `verbose`
    // say where it is not.
    bool compare(const std::string& name, const ShapeA& want, const ShapeA& got, std::size_t piece_count, Tally& t,
                 bool verbose) {
        const PatchShape& a = want.shape;
        const PatchShape& b = got.shape;
        ++t.cells;
        bool all = true;
        const auto fail = [&](const char* what, long where) {
            all = false;
            if (verbose) {
                std::printf("    %s: %s differs at %ld\n", name.c_str(), what, where);
            }
        };
        t.pieces += static_cast<long>(piece_count);
        if (a.fragments.size() != b.fragments.size()) {
            ++t.fragment_count_differs;
            fail("the number of fragments", static_cast<long>(b.fragments.size()));
            t.fragments += static_cast<long>(a.fragments.size());
        } else {
            t.fragments += static_cast<long>(a.fragments.size());
            long bad_patch = 0;
            for (std::size_t i = 0; i < a.fragments.size(); ++i) {
                const Fragment& x = a.fragments[i];
                const Fragment& y = b.fragments[i];
                bool poly_ok = x.poly.size() == y.poly.size() && x.st.size() == y.st.size();
                if (x.piece == y.piece && x.entry_piece == y.entry_piece) {
                    ++t.piece_entry_equal;
                } else {
                    fail("the piece or entry piece of a fragment", static_cast<long>(i));
                }
                ++t.polygon_total;
                if (poly_ok) {
                    bool exact = true;
                    for (std::size_t v = 0; v < x.poly.size(); ++v) {
                        const float xs[3] = {x.poly[v].x, x.poly[v].y, x.poly[v].z},
                                    ys[3] = {y.poly[v].x, y.poly[v].y, y.poly[v].z};
                        for (int k = 0; k < 3; ++k) {
                            note(t, xs[k], ys[k]);
                            exact = exact && same_bits(xs[k], ys[k]);
                        }
                    }
                    for (std::size_t v = 0; v < x.st.size(); ++v) {
                        note(t, x.st[v].x, y.st[v].x);
                        note(t, x.st[v].y, y.st[v].y);
                        exact = exact && same_bits(x.st[v].x, y.st[v].x) && same_bits(x.st[v].y, y.st[v].y);
                    }
                    t.polygon_equal += exact ? 1 : 0;
                    if (!exact) {
                        fail("a fragment's polygon", static_cast<long>(i));
                    }
                } else {
                    fail("the corners of a fragment", static_cast<long>(i));
                }
                note(t, x.area, y.area);
                note(t, x.centroid.x, y.centroid.x);
                note(t, x.centroid.y, y.centroid.y);
                note(t, x.centroid.z, y.centroid.z);
                if (!same_bits(x.area, y.area) || !same_bits(x.centroid.x, y.centroid.x) ||
                    !same_bits(x.centroid.y, y.centroid.y) || !same_bits(x.centroid.z, y.centroid.z)) {
                    fail("an area or centroid", static_cast<long>(i));
                }
                if (want.box_signs.size() != got.box_signs.size() || want.box_signs[i] == got.box_signs[i]) {
                    ++t.boxes_equal;
                } else {
                    fail("the box of a fragment", static_cast<long>(i));
                }
                if (a.signs[i] == b.signs[i]) {
                    ++t.signs_equal;
                } else {
                    fail("the signs of a fragment", static_cast<long>(i));
                }
                if (x.patch == y.patch) {
                    ++t.patch_map_equal;
                } else {
                    ++bad_patch;
                    if (bad_patch <= 3) {
                        fail("the patch of a fragment", static_cast<long>(i));
                    }
                }
            }
        }
        t.patches += static_cast<long>(a.patches.size());
        if (a.patches.size() != b.patches.size()) {
            ++t.patch_count_differs;
            fail("the number of patches", static_cast<long>(b.patches.size()));
        } else {
            for (std::size_t q = 0; q < a.patches.size(); ++q) {
                if (a.patches[q].side == b.patches[q].side && a.patches[q].fragments == b.patches[q].fragments) {
                    ++t.patches_equal;
                } else {
                    fail("a patch", static_cast<long>(q));
                }
            }
            if (a.adjacent == b.adjacent) {
                ++t.adjacent_equal;
            } else {
                fail("the graph of the patches", 0);
            }
            if (want.surface == got.surface) {
                ++t.surface_equal;
            } else {
                fail("the connected surfaces", 0);
            }
        }
        if (a.crossing == b.crossing) {
            ++t.crossing_equal;
        } else {
            fail("the planes that cross the pieces", 0);
        }
        if (a.dropped_slivers == b.dropped_slivers) {
            ++t.dropped_equal;
        } else {
            fail("the dropped slivers", b.dropped_slivers);
        }
        if (a.planes.size() != b.planes.size()) {
            fail("the planes", 0);
        }
        t.cells_equal += all ? 1 : 0;
        return all;
    }

    void print_tally(const char* what, const Tally& t) {
        std::printf("%s: cells %ld equal %ld | fragments %ld (count differs in %ld cells), piece and entry piece equal "
                    "%ld; polygons exact %ld of %ld; "
                    "numbers (corners, st, areas, centroids) bit for bit %ld of %ld, the largest difference of the "
                    "others %.3e; signs equal %ld, boxes equal %ld; "
                    "fragment-to-patch map equal %ld of %ld; patches %ld (count differs in %ld cells) equal %ld; "
                    "planes crossing lists equal in %ld cells; "
                    "graph equal in %ld, surfaces in %ld, dropped slivers in %ld\n",
                    what, t.cells, t.cells_equal, t.fragments, t.fragment_count_differs, t.piece_entry_equal,
                    t.polygon_equal, t.polygon_total, t.values_equal, t.values, t.largest, t.signs_equal, t.boxes_equal,
                    t.patch_map_equal, t.fragments, t.patches, t.patch_count_differs, t.patches_equal, t.crossing_equal,
                    t.adjacent_equal, t.surface_equal, t.dropped_equal);
    }

    // Why two part A's differ in their patches: the fragments whose patch (named by its least fragment) differs, and
    // among them the pairs that one of the two joined and the other did not, with the test of the pair in both orders
    // (the host's sweep tests a pair in one order: share_edge is not symmetric) and whether the two fragments tie in
    // the least corner along x (the order of a tie is the sort's).
    void explain(const std::string& name, const std::vector<Piece>& pieces, const ShapeA& original,
                 const ShapeA& refactored) {
        const auto labels = [](const ShapeA& a) {
            std::vector<std::array<int, 2>> label(a.shape.fragments.size(), {-1, -1});
            for (const Patch& p : a.shape.patches) {
                for (const int f : p.fragments) {
                    label[static_cast<std::size_t>(f)][p.side > 0 ? 0 : 1] = p.fragments.front();
                }
            }
            return label;
        };
        const auto lo = labels(original), hi = labels(refactored);
        std::vector<std::size_t> differ;
        for (std::size_t f = 0; f < lo.size(); ++f) {
            if (lo[f] != hi[f]) {
                differ.push_back(f);
            }
        }
        std::printf("    %s: %zu fragments are in another patch; looking at the pairs among them that share an edge in "
                    "one order and not in the other\n",
                    name.c_str(), differ.size());
        const Real edge = numerics().component_edge;
        const auto poly_of = [&](std::size_t f) {
            return reinterpret_cast<const patch_clip::V3*>(original.shape.fragments[f].poly.data());
        };
        int shown = 0;
        for (std::size_t i = 0; i < differ.size() && shown < 6; ++i) {
            for (std::size_t j = i + 1; j < differ.size() && shown < 6; ++j) {
                const Fragment& a = original.shape.fragments[differ[i]];
                const Fragment& b = original.shape.fragments[differ[j]];
                const patch_clip::V3 na{a.normal.x, a.normal.y, a.normal.z}, nb{b.normal.x, b.normal.y, b.normal.z};
                const int ca = static_cast<int>(a.poly.size()), cb = static_cast<int>(b.poly.size());
                const float reach = edge * std::max(patch_clip::poly_extent(poly_of(differ[i]), ca),
                                                    patch_clip::poly_extent(poly_of(differ[j]), cb));
                const bool ab = patch_clip::share_edge(poly_of(differ[i]), ca, poly_of(differ[j]), cb, reach, reach);
                const bool ba = patch_clip::share_edge(poly_of(differ[j]), cb, poly_of(differ[i]), ca, reach, reach);
                (void)na;
                (void)nb;
                if (ab != ba) {
                    float ax = a.poly[0].x, bx = b.poly[0].x;
                    for (const Vec3& v : a.poly) {
                        ax = std::min(ax, v.x);
                    }
                    for (const Vec3& v : b.poly) {
                        bx = std::min(bx, v.x);
                    }
                    ++shown;
                    std::printf("      fragments %zu and %zu (pieces %d, %d): share_edge(a, b) %d, share_edge(b, a) "
                                "%d; least x %.9g and %.9g (%s); "
                                "patch of a: original %d refactored %d, of b: original %d refactored %d\n",
                                differ[i], differ[j], a.piece, b.piece, ab ? 1 : 0, ba ? 1 : 0, ax, bx,
                                ax == bx ? "tie" : "no tie", lo[differ[i]][0], hi[differ[i]][0], lo[differ[j]][0],
                                hi[differ[j]][0]);
                }
            }
        }
        (void)pieces;
    }

    int program_main(int argc, char** argv) {
        bolt::numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(
                argc, argv,
                {"SCENE [key=value ...]",
                 1,
                 {"n", "K", "lp", "ld", "check", "legacy", "repeat", "cells", "quiet", "device_only", "prefill_only"}},
                &taken)) {
            return 2;
        }
        if (taken.positional.size() != 1) {
            std::fprintf(stderr, "usage: formula_patches_gpu [--numerics=FILE] SCENE [key=value ...]\n");
            return 2;
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("formula_patches_gpu: no device: skipped\n");
            return 77;
        }
        const auto integer = [&](const char* k, long fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? fallback : std::stol(it->second);
        };
        const std::string name = taken.positional[0];
        const int n = static_cast<int>(integer("n", 8)), K = static_cast<int>(integer("K", 4));
        const bool check = integer("check", 1) != 0, with_legacy = integer("legacy", 1) != 0,
                   quiet = integer("quiet", 0) != 0;
        const long repeat = std::max(1L, integer("repeat", 3));

        // S0 to S7 on the host as the frame does.
        const auto t_load = Clock::now();
        Scene loaded = load_scene(name, 480, 270);
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(std::move(loaded));
        KindChoice kind;
        kind.formula = true;
        kind.lattice.l_p = static_cast<int>(integer("lp", 1));
        kind.lattice.l_d = static_cast<int>(integer("ld", 1));
        kind.lattice.order = 2;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const float seconds_cells = seconds_since(t_load);
        const auto t_assemble = Clock::now();
        AssembledScene assembled = assemble(unified.cells, 8, 8, 0.5f, false);
        const float seconds_assemble = seconds_since(t_assemble);

        std::vector<PrefillCell> list;
        std::vector<std::size_t> index;
        formula_patch_cells(unified.cells, assembled.cell_entries, &list, &index);
        const long limit = integer("cells", 0);
        if (limit > 0 && static_cast<long>(list.size()) > limit) {
            list.resize(static_cast<std::size_t>(limit));
            index.resize(static_cast<std::size_t>(limit));
        }
        const std::size_t cells = list.size();
        long pieces_total = 0;
        for (const PrefillCell& c : list) {
            pieces_total += static_cast<long>(c.pieces->size());
        }
        std::printf("scene %s: %zu regions, %zu triangles, %zu formula cells, %ld pieces (cells and assembly on the "
                    "host %.2f s + %.2f s)\n",
                    name.c_str(), scene->regions.size(), scene->triangles.size(), cells, pieces_total, seconds_cells,
                    seconds_assemble);
        const auto cell_name = [&](std::size_t i) {
            const std::size_t u = index[i];
            return u < scene->regions.size() ? scene->regions[u].name : std::string("cell ") + std::to_string(u);
        };

        if (integer("prefill_only", 0) != 0) {
            // The prefill as the frame makes it, call after call: the first call is the cold one (the card's context is
            // made first, as the frame's earlier stages make it), the others warm; every lap of each.
            dw_context_start();
            for (long r = 0; r < repeat; ++r) {
                DevicePatchReport rep;
                std::unique_ptr<PatchMaker> m = make_device_patch_maker(&rep);
                const auto t0 = Clock::now();
                std::shared_ptr<PatchPrefill> prefill =
                    formula_prefill_patches(unified.cells, assembled.cell_entries, *m);
                const float wall = seconds_since(t0);
                const PrefillReport& pr = prefill->report;
                std::printf("call %ld (%s): prefill %.3f s = keys %.3f + shapes by hash %.3f + requests %.3f + maker "
                            "%.3f (pack %.3f, device %.3f, unpack %.3f = cells %.3f + fragments %.3f + lookups %.3f) + "
                            "finish %.3f + put %.3f\n",
                            r, r == 0 ? "cold" : "warm", wall, pr.seconds_keys, pr.seconds_dedupe, pr.seconds_requests,
                            pr.seconds_maker, rep.seconds_pack, rep.seconds_device, rep.seconds_unpack,
                            rep.seconds_unpack_cells, rep.seconds_unpack_fragments, rep.seconds_unpack_tasks,
                            pr.seconds_finish, pr.seconds_put);
                std::printf("  device laps (ms), wall of the call %.2f, peak %.1f MB:", rep.device.wall_ms,
                            rep.device.peak_bytes / 1048576.0f);
                for (const auto& [part, ms] : rep.device.parts) {
                    std::printf(" [%s %.2f]", part.c_str(), ms);
                }
                std::printf("\n");
                if (r == 0) {
                    print_stats(rep.device);
                }
                prefill.reset();
            }
            return 0;
        }
        if (integer("device_only", 0) != 0) {
            // Only the device's call, repeated (for a profile): no host part A, no comparison.
            std::vector<std::vector<Plane3>> only_planes(cells);
            std::vector<ShapeRequest> only(cells);
            for (std::size_t i = 0; i < cells; ++i) {
                only_planes[i] = shape_planes(*list[i].geometry);
                only[i] = {list[i].pieces, list[i].geometry, list[i].entries, &only_planes[i]};
            }
            DevicePatchReport rep;
            std::unique_ptr<PatchMaker> m = make_device_patch_maker(&rep);
            for (long r = 0; r < repeat; ++r) {
                const auto t0 = Clock::now();
                const std::vector<std::unique_ptr<ShapeA>> made = m->make(only);
                std::printf("call %ld: %.3f s (pack %.3f, device %.3f, unpack %.3f); fragments %ld, members %ld, edges "
                            "%ld, memory peak %.1f MB\n",
                            r, seconds_since(t0), rep.seconds_pack, rep.seconds_device, rep.seconds_unpack,
                            rep.device.fragments, rep.device.members, rep.device.edges,
                            rep.device.peak_bytes / 1048576.0f);
            }
            return 0;
        }
        // The host's part A, a cell after the cell before (the original and the refactored), and the host's rest of the
        // shape.
        std::vector<std::vector<Plane3>> planes(cells);
        std::vector<std::unique_ptr<ShapeA>> host(cells), original(cells);
        std::vector<float> host_seconds(cells, 0.0f), legacy_seconds(cells, 0.0f), finish_seconds(cells, 0.0f);
        std::vector<ShapeAStats> stats(cells);
        FinishLaps laps;
        for (std::size_t i = 0; i < cells; ++i) {
            const PrefillCell& c = list[i];
            const auto t0 = Clock::now();
            planes[i] = shape_planes(*c.geometry);
            host[i] = shape_a_host(*c.pieces, *c.geometry, *c.entries, planes[i], &stats[i]);
            host_seconds[i] = seconds_since(t0);
            if (with_legacy) {
                const auto t1 = Clock::now();
                original[i] = legacy_shape_a(*c.pieces, *c.geometry, *c.entries);
                legacy_seconds[i] = seconds_since(t1);
            }
            ShapeA copy = *host[i];
            long probes = 0;
            FinishLaps one;
            const auto t2 = Clock::now();
            shape_finish(*c.pieces, *c.geometry, *c.entries, c.with_boxes, probes, std::move(copy), &one);
            finish_seconds[i] = seconds_since(t2);
            for (int k = 0; k < 8; ++k) {
                laps.seconds[k] += one.seconds[k];
            }
        }
        float host_total = 0.0f, legacy_total = 0.0f, finish_total = 0.0f;
        for (std::size_t i = 0; i < cells; ++i) {
            host_total += host_seconds[i];
            legacy_total += legacy_seconds[i];
            finish_total += finish_seconds[i];
        }
        // The host's part A over the cells in parallel (a thread a cell, dynamic: the schedule of the best the host's
        // own threads can do).
        float host_parallel = 0.0f;
        {
            const auto t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < static_cast<long>(cells); ++i) {
                const PrefillCell& c = list[static_cast<std::size_t>(i)];
                const std::vector<Plane3> p = shape_planes(*c.geometry);
                const std::unique_ptr<ShapeA> a = shape_a_host(*c.pieces, *c.geometry, *c.entries, p, nullptr);
                (void)a;
            }
            host_parallel = seconds_since(t0);
        }
        // The host's whole shape (part A and the rest) in the builder's own schedule (prepare_operators): the cells
        // with the most in-entries one after another, the others in parallel.
        float host_default = 0.0f;
        {
            long total_in = 0;
            for (const PrefillCell& c : list) {
                total_in += c.entries->in_count();
            }
            const long threads = std::max(1, omp_get_max_threads());
            std::vector<std::size_t> large, small;
            for (std::size_t i = 0; i < cells; ++i) {
                (static_cast<long>(list[i].entries->in_count()) * threads > total_in ? large : small).push_back(i);
            }
            const auto make_one = [&](std::size_t i) {
                const PrefillCell& c = list[i];
                const std::vector<Plane3> p = shape_planes(*c.geometry);
                std::unique_ptr<ShapeA> a = shape_a_host(*c.pieces, *c.geometry, *c.entries, p, nullptr);
                long probes = 0;
                shape_finish(*c.pieces, *c.geometry, *c.entries, c.with_boxes, probes, std::move(*a), nullptr);
            };
            const auto t0 = Clock::now();
            for (const std::size_t i : large) {
                make_one(i);
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (long k = 0; k < static_cast<long>(small.size()); ++k) {
                make_one(small[static_cast<std::size_t>(k)]);
            }
            host_default = seconds_since(t0);
        }
        long legacy_pieces = 0, legacy_pairs = 0;
        int most_crossing = 0;
        long most_fragments = 0;
        for (const ShapeAStats& s : stats) {
            legacy_pieces += s.legacy_pieces;
            legacy_pairs += s.legacy_pairs;
            most_crossing = std::max(most_crossing, s.most_crossing);
            most_fragments = std::max(most_fragments, s.most_fragments);
        }

        // The cache's keys: the flat version over all the cells' pieces (all threads), the one-cell version, and the
        // first version's, held against each other element by element (words and values) and by hash.
        long keys_equal = 0;
        float keys_flat_seconds = 0.0f, keys_reference_seconds = 0.0f, keys_one_seconds = 0.0f;
        {
            auto t0 = Clock::now();
            const std::vector<ShapeKey> flat = shape_keys(*scene, list);
            keys_flat_seconds = seconds_since(t0);
            std::vector<ShapeKey> reference;
            t0 = Clock::now();
            for (const PrefillCell& c : list) {
                reference.push_back(shape_key_reference(*scene, *c.pieces, *c.geometry, *c.entries, c.with_boxes));
            }
            keys_reference_seconds = seconds_since(t0);
            t0 = Clock::now();
            std::vector<ShapeKey> one;
            for (const PrefillCell& c : list) {
                one.push_back(shape_key(*scene, *c.pieces, *c.geometry, *c.entries, c.with_boxes));
            }
            keys_one_seconds = seconds_since(t0);
            for (std::size_t i = 0; i < cells; ++i) {
                keys_equal += same_shape_key(flat[i], reference[i]) && same_shape_key(one[i], reference[i]) ? 1 : 0;
            }
        }

        // The device's part A for all the cells in one call.
        DevicePatchReport report;
        std::unique_ptr<PatchMaker> maker = make_device_patch_maker(&report, true);
        std::vector<ShapeRequest> requests(cells);
        for (std::size_t i = 0; i < cells; ++i) {
            requests[i] = {list[i].pieces, list[i].geometry, list[i].entries, &planes[i]};
        }
        std::vector<std::unique_ptr<ShapeA>> device;
        std::vector<float> wall_pack, wall_device, wall_unpack, wall_all;
        DevicePatchReport first_report;
        long calls_differ = 0;
        for (long r = 0; r < repeat; ++r) {
            const auto t0 = Clock::now();
            device = maker->make(requests);
            wall_all.push_back(seconds_since(t0));
            if (r + 1 < repeat) {
                // Every call must give the same product: each is held against the host's part A (the last call is the
                // one printed below).
                Tally again;
                for (std::size_t i = 0; i < cells; ++i) {
                    if (!device[i] ||
                        !compare(cell_name(i), *host[i], *device[i], list[i].pieces->size(), again, false)) {
                        ++calls_differ;
                        break;
                    }
                }
            }
            wall_pack.push_back(report.seconds_pack);
            wall_device.push_back(report.seconds_device);
            wall_unpack.push_back(report.seconds_unpack);
            if (r == 0) {
                first_report = report;
            }
        }
        const auto median = [](std::vector<float> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        // The comparison.
        Tally host_vs_device, host_vs_legacy;
        long declined = 0;
        std::size_t equal_cells = 0;
        for (std::size_t i = 0; i < cells; ++i) {
            const std::size_t pieces = list[i].pieces->size();
            const long fragments = static_cast<long>(host[i]->shape.fragments.size());
            bool equal_device = false, equal_legacy = true;
            if (!device[i]) {
                ++declined;
                std::printf("  %-24s pieces %7zu fragments %8ld: the device declined it (the host makes it)\n",
                            cell_name(i).c_str(), pieces, fragments);
            } else {
                equal_device = compare(cell_name(i), *host[i], *device[i], pieces, host_vs_device, !quiet);
            }
            if (with_legacy) {
                equal_legacy = compare(cell_name(i), *original[i], *host[i], pieces, host_vs_legacy, !quiet);
                if (!equal_legacy) {
                    explain(cell_name(i), *list[i].pieces, *original[i], *host[i]);
                }
            }
            equal_cells += equal_device && equal_legacy ? 1 : 0;
            if (!quiet) {
                std::printf("  %-24s pieces %7zu fragments %8ld patches %6zu | host %8.4f s (original %8.4f s) finish "
                            "%8.4f s | host=device %s host=original %s\n",
                            cell_name(i).c_str(), pieces, fragments, host[i]->shape.patches.size(), host_seconds[i],
                            legacy_seconds[i], finish_seconds[i],
                            equal_device ? "EQUAL" : (device[i] ? "DIFFERENT" : "declined"),
                            with_legacy ? (equal_legacy ? "EQUAL" : "DIFFERENT") : "-");
            }
        }
        print_tally("HOST vs DEVICE", host_vs_device);
        if (with_legacy) {
            print_tally("ORIGINAL vs HOST", host_vs_legacy);
        }
        std::printf("host part A: refactored %zu cells one after another %.3f s, in parallel (24 threads, dynamic) "
                    "%.3f s, the original code %.3f s; pieces made with the "
                    "original vectors %ld, pairs %ld, the most planes crossing a piece %d (room %d), the most "
                    "fragments of a piece %ld\n",
                    cells, host_total, host_parallel, legacy_total, legacy_pieces, legacy_pairs, most_crossing,
                    patch_clip::MAX_CROSSING, most_fragments);
        std::printf("host whole shape (part A and the rest) in the builder's schedule (large cells one after another, "
                    "the others in parallel): %.3f s\n",
                    host_default);
        std::printf("host rest of the shape (shape_finish): %.3f s one after another (sliver merge %.3f, frames %.3f, "
                    "centroids/reaches/hulls %.3f, supports %.3f, "
                    "light rows' supports %.3f, boxes %.3f)\n",
                    finish_total, laps.seconds[0], laps.seconds[1], laps.seconds[2], laps.seconds[3], laps.seconds[4],
                    laps.seconds[5]);
        std::printf("device part A (median of %ld calls): pack %.3f s, device %.3f s, unpack %.3f s, whole call %.3f "
                    "s; fragments %ld, members %ld, pairs "
                    "%ld, edges %ld, component rounds %ld, device memory peak %.1f MB; the first call (card and pool "
                    "started) %.3f s\n",
                    repeat, median(wall_pack), median(wall_device), median(wall_unpack), median(wall_all),
                    first_report.device.fragments, first_report.device.members, first_report.device.pairs,
                    first_report.device.edges, first_report.device.rounds, first_report.device.peak_bytes / 1048576.0f,
                    wall_all[0]);
        std::printf("surfaces' pass (first call): %ld patch pairs whose boxes meet, %ld of %ld members went to the "
                    "sweep, %ld pairs of patches left once each of %ld edges\n",
                    first_report.device.patch_pairs, first_report.device.candidates, first_report.device.members,
                    first_report.device.pairs_unique, first_report.device.edges);
        std::printf("cache keys over %zu cells: %ld equal to the first version's; all threads %.3f s, one cell at a "
                    "time %.3f s, the first version %.3f s\n",
                    cells, keys_equal, keys_flat_seconds, keys_one_seconds, keys_reference_seconds);
        print_stats(first_report.device);
        std::printf("device parts (ms, last call):");
        for (const auto& [part, ms] : report.device.parts) {
            std::printf(" [%s %.2f]", part.c_str(), ms);
        }
        std::printf("\n");
        // The prefill as a frame would use it: the maker, then the host's rest of the shape a thread a shape.
        {
            std::unique_ptr<PatchMaker> maker2 = make_device_patch_maker(nullptr);
            const auto t0 = Clock::now();
            const std::shared_ptr<PatchPrefill> prefill =
                formula_prefill_patches(unified.cells, assembled.cell_entries, *maker2);
            const float wall = seconds_since(t0);
            const PrefillReport& pr = prefill->report;
            std::printf("prefill (formula_prefill_patches): %.3f s for %ld cells, %ld different shapes, made by the "
                        "device %ld, declined %ld; maker %.3f s, host's rest "
                        "%.3f s wall in parallel (sum of the parts: sliver merge %.3f, frames %.3f, "
                        "centroids/reaches/hulls %.3f, supports %.3f, light rows' "
                        "supports %.3f, boxes %.3f)\n",
                        wall, pr.cells, pr.shapes, pr.made_by_maker, pr.declined, pr.seconds_maker, pr.seconds_finish,
                        pr.laps.seconds[0], pr.laps.seconds[1], pr.laps.seconds[2], pr.laps.seconds[3],
                        pr.laps.seconds[4], pr.laps.seconds[5]);
            std::printf("prefill split: keys %.3f s, shapes by hash %.3f s, requests %.3f s, maker %.3f s, finish "
                        "%.3f s, put in the cache %.3f s\n",
                        pr.seconds_keys, pr.seconds_dedupe, pr.seconds_requests, pr.seconds_maker, pr.seconds_finish,
                        pr.seconds_put);
        }
        const bool equal = equal_cells == cells && declined == 0 && keys_equal == static_cast<long>(cells);
        std::printf("RESULT %s %s: %zu cells, %zu equal in every element, %ld declined; calls of the device (of %ld) "
                    "that differ from the host's: %ld; keys equal %ld\n",
                    name.c_str(), equal ? "EQUAL" : "DIFFERENT", cells, equal_cells, declined, repeat, calls_differ,
                    keys_equal);
        return check && (!equal || calls_differ > 0) ? 1 : 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
