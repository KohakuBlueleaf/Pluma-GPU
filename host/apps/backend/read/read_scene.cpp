// The read of a scene by carriers (docs/implementation.md 7, 7.1): the scene by name (the kit's
// or the scenes' of scene/scenes.hpp) is cut into cells by the front end, the frame solves the
// field, and the camera is read by look-up (the camera's pencil, rows, the reconstruction, the
// emission term of a pushed event by the lamp end's maps or connections) or by lines (the earlier read),
// with beside the picture the size each class of its error is predicted to have, per pixel.
// Usage: read_scene [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]
// Keys: the table in apps/common/read_keys.hpp (key_table) is the one list: the parser, the refusal of an unknown key,
// the usage text and the keys printed on the `counts:` and the SUMMARY lines all read it, each key with its default as
// parsed. An unknown key, an integer key that is not an integer and a key with no effect in the chosen read are
// refused. `read_scene` with no argument prints the usage.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/compare.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/field_files.hpp"

#include "../../common/read_frame.hpp"
#include "../../common/stage_replay.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"
#include "solve_repeat.hpp"
#include "../../../src/backend/read/read2.hpp"

using namespace bolt;
using namespace bolt::setup;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT [key=value ...]", 3, bolt::setup::key_names()},
                                     &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    say_begin("read_scene: the keys");
    const ReadKeys rk = make_read_keys(keys);
    if (positional.size() != 3) {
        print_usage(stderr, argv[0], "SCENE WIDTH HEIGHT", rk.table);
        return 2;
    }
    if (!check_read_keys(rk, stderr, argv[0], "SCENE WIDTH HEIGHT")) {
        return 2;
    }
    long width_value = 0, height_value = 0;
    if (!parse_integer(positional[1], &width_value) || !parse_integer(positional[2], &height_value) ||
        width_value < 1 || height_value < 1) {
        std::fprintf(stderr, "WIDTH and HEIGHT are integers of 1 or more\n");
        return 2;
    }
    const std::string name = positional[0];
    const int width = static_cast<int>(width_value);
    const int height = static_cast<int>(height_value);
    const auto key = [&](const char* k) { return rk.key(k); };
    const auto word = [&](const char* k) { return rk.word(k); };
    const std::string read = word("read");
    const std::string arrival = word("arrival");
    const std::string cammap = word("cammap");
    const std::string share_name = word("share");
    const bool lookup = read == "lookup";
    // recon=0: one value an entry; 1 (default): the reconstruction with the limited linear extrapolation at a
    // part's edge; 2: the reconstruction with the edge held (the comparison).
    const int recon_value = static_cast<int>(key("recon"));
    const bool recon = recon_value != 0;
    const int lat = static_cast<int>(key("lat")), reps = static_cast<int>(key("reps"));
    const int samples = static_cast<int>(key("samples"));
    const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
    const int lp = static_cast<int>(key("lp")), ld = static_cast<int>(key("ld"));
    const long lamp_lines = key("lamp");
    const int lamp_d = static_cast<int>(key("lampd"));
    const long batch = key("batch");
    const std::string out_dir = word("out");
    std::filesystem::create_directories(out_dir);
    const std::string tag = keys.count("tag") ? "_" + keys["tag"] : "";
    const std::string stem = std::filesystem::path(name).stem().string() + (key("arrangement") ? "_arr" : "");
    const std::string base = out_dir + "/" + stem + "_" + read +
                             (lookup ? "_" + arrival +
                                           (recon_value == 1   ? ""
                                            : recon_value == 0 ? "_norecon"
                                                               : "_held")
                                     : "") +
                             tag + (keys.count("batch") ? "_b" + std::to_string(batch) : "");

    // The frame (docs/implementation.md 7): built once from the keys, in place.
    const auto kept_dump = replay::begin_dump(replay::StageId::KEPT, rk);
    const auto read_dump = replay::begin_dump(replay::StageId::READ, rk);
    QueryLedger ledger(key("cost") != 0);
    report_read_selection(rk);
    say_begin("read_scene: the frame");
    ReadFrame rf;
    const int repetitions = solve_repetitions();
    if (repetitions > 1) {
        FrameCounts counts;
        std::printf("SOLVE_REPEAT sample=1 of=%d\n", repetitions);
        build_read_frame(rf, name, width, height, rk, false, false, &counts);
        if (rf.solved) {
            repeat_solves(*rf.frame, counts, repetitions);
        }
    } else {
        build_read_frame(rf, name, width, height, rk);
    }
    if (const char* path = std::getenv("BOLT_SOLVE_U_OUT"); path && *path && std::strcmp(path, "0")) {
        if (!rf.solved)
            throw std::runtime_error("field export requires a solved frame");
        const auto& u = rf.frame->solution().u;
        std::vector<Real> rgb;
        rgb.reserve(3 * u.size());
        for (const auto& value : u)
            rgb.insert(rgb.end(), {value.x, value.y, value.z});
        write_npy(path, rgb, {u.size(), 3});
    }
    if (!kept_dump.empty()) {
        replay::capture(kept_dump, replay::StageId::KEPT, name, rk, rf);
    }
    ledger.report(rf.solved ? "frame_end" : "assembly");
    say_begin("read_scene: the reader's inputs and options");
    const auto inputs_start = Clock::now();
    const CarryCamera& camera = rf.camera;
    const bool solved = rf.solved;
    const std::unique_ptr<FrameResult>& frame = rf.frame;
    const std::string& effective = rf.effective;
    const Real frame_seconds = rf.frame_seconds;
    if (!word("field").empty()) {
        // The builder's product of each cell, written for a comparison (compare_field) or a later stage.
        if (!frame || !frame->products.has(product::OPERATORS)) {
            std::fprintf(stderr, "read_scene: field= needs the frame's builder (no frame was run)\n");
            return 2;
        }
        FieldFilesHeader header;
        header.scene = name;
        header.kind = word("kind");
        header.share = share_name;
        header.hand_on = word("handon");
        header.counts.l_p = lp;
        header.counts.l_d = ld;
        header.counts.max_events = rf.events;
        header.counts.stream = rf.stream;
        const std::vector<CellEntries>& entries = frame->scene().cell_entries;
        for (std::size_t c = 0; c < entries.size(); ++c) {
            header.names.push_back(rf.cell_name(c));
            header.in_counts.push_back(entries[c].in_count());
            header.out_counts.push_back(entries[c].out_count());
        }
        write_built_fields(word("field"), header, frame->operators().parts, frame->operators().built);
        std::printf("the builder's product: %s/field.json\n", word("field").c_str());
    }
    const Carrier& carrier = rf.carrier();
    const ReadInputs inputs = make_read_inputs(rf, rk, true);
    ReadOptions options;
    try {
        options = make_read_options(rf, rk);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "read_scene: %s\n", e.what());
        return 4;
    }
    Reader reader(carrier, inputs, options);
    const std::size_t cell_count = static_cast<std::size_t>(carrier.count());
    const auto cell_name = [&](std::size_t c) { return rf.cell_name(c); };
    if (solved && key("diag") != 0 && frame->products.has(product::KEPT_RELATION)) {
        // Where the light that lands as a row on a private unknown of a cell comes from the relation G
        // (formulation 9.1: field light that a cell's answer keeps on lines, then written in a row), by
        // cell: its flux, against the flux the cell's private unknowns leave.
        const EntryRelation& relation = frame->products.get<EntryRelation>(product::KEPT_RELATION);
        const FieldSolution& sol = frame->solution();
        const EntryNumbering& num = frame->scene().numbering;
        std::vector<Colour> landed(static_cast<std::size_t>(num.unknown_count), Colour{});
        // The relation's rows start at any unknown: an in-entry (its in-field) or a private unknown
        // (its solved value).
        for (int in = 0; in < relation.unknowns; ++in) {
            const Colour source = in < relation.entries ? sol.in_field[static_cast<std::size_t>(in)]
                                                        : sol.u[static_cast<std::size_t>(in)];
            for (int k = relation.row_start[static_cast<std::size_t>(in)];
                 k < relation.row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                const std::size_t out = static_cast<std::size_t>(relation.row_out[static_cast<std::size_t>(k)]);
                landed[out] = landed[out] + relation.row_weight[static_cast<std::size_t>(k)] * source;
            }
        }
        std::printf("the relation G lands on private unknowns (cell: flux landed on its private unknowns / flux its "
                    "private unknowns leave; and on out-entries):\n");
        for (std::size_t c = 0; c < frame->cells().size(); ++c) {
            Colour on_private{}, leaves{}, on_entries{};
            if (c < num.private_first.size()) {
                for (std::size_t set = 0; set < frame->cells()[c].field.sets.size(); ++set) {
                    for (int i = 0; i < frame->cells()[c].field.sets[set].count; ++i) {
                        const std::size_t g = static_cast<std::size_t>(num.private_first[c][set] + i);
                        on_private = on_private + landed[g];
                        leaves = leaves + sol.u[g];
                    }
                }
            }
            for (const int g : num.out_global[c]) {
                on_entries = on_entries + landed[static_cast<std::size_t>(g)];
            }
            const Real a = on_private.x + on_private.y + on_private.z, b = leaves.x + leaves.y + leaves.z;
            // The surface the cell's content shows: its largest face (a slab's inner side), in the world.
            Real face_area = 0.0;
            for (std::size_t f = 0; f < frame->cells()[c].geometry.faces.size(); ++f) {
                face_area = std::max(face_area, area(frame->cells()[c].geometry.faces[f].polygon) *
                                                    frame->cells()[c].geometry.faces[f].scale());
            }
            if (b > 0.0 || a > 0.0) {
                std::printf("  cell %zu (%s): %.5g / %.5g = %.4f; on out-entries %.5g; largest face %.4g, so landed "
                            "as radiance (flux / (pi area), mean of the channels) %.4e\n",
                            c, cell_name(c).c_str(), a, b, b > 0.0 ? a / b : 0.0,
                            on_entries.x + on_entries.y + on_entries.z, face_area,
                            face_area > 0.0 ? a / 3.0 / (PI * face_area) : 0.0);
            }
        }
    }


    std::vector<Real> mean, error, span, delta, sumsq, part_value, part_carried;
    std::vector<std::uint8_t> path;
    std::vector<int> first_cell;
    long long camera_raster_points = 0;
    ledger.report("reader_setup");
    say_begin("the read: the gather's build");
    auto t0 = Clock::now();
    reader.build_gather(camera);
    ledger.report("gather_build");
    ReadStats stats, repeat_work;
    long lines = 0, repeated = 0;
    say_begin("the read: the picture");
    const auto picture_start = Clock::now();
    if (lookup) {
        LookupPicture pic = lookup_render(reader, carrier, camera, lat, reps,
                                          cammap == "lines" ? PencilMode::LINES : PencilMode::RASTER);
        ledger.report("pixel");
        mean = pic.mean;
        error = pic.error;
        span = pic.span;
        part_value = pic.value;
        part_carried = pic.carried;
        delta = pic.delta;
        path = pic.path;
        first_cell = pic.cell;
        stats = pic.stats;
        lines = pic.lines;
        repeated = pic.repeated_lines;
        repeat_work = pic.repeated_stats;
        const PencilCounts& m = pic.map_counts;
        camera_raster_points = m.points_tested + m.face_points_tested;
        std::printf("camera's map by %s on a %d x %d lattice (%d lines a pixel): points %ld; by raster: "
                    "triangles %ld (set aside %ld), points tested %ld covered %ld, face triangles %ld, "
                    "merged lines %ld; by lines: answers %ld, empty stretches %ld, cells crossed %ld\n",
                    cammap.c_str(), width * lat, height * lat, lat * lat, m.lattice_points, m.triangles_submitted,
                    m.triangles_set_aside, m.points_tested, m.points_covered, m.face_triangles, m.merged_lines,
                    m.answers, m.empty_stretches, m.cells_crossed);
        if (key("compare") != 0) {
            CarryCamera fine = camera;
            fine.width = width * lat;
            fine.height = height * lat;
            PencilCounts counts;
            const PencilMap other = make_map(carrier, camera_pencil(fine),
                                             cammap == "lines" ? PencilMode::RASTER : PencilMode::LINES, &counts, true);
            const MapComparison c =
                cammap == "lines" ? compare_maps(other, pic.map, false) : compare_maps(pic.map, other, false);
            std::printf("camera's map, raster against lines, entry by entry: %ld points, agree %ld, tied "
                        "%ld, band %ld, unexplained %ld, sides wrong %ld\n",
                        c.points, c.agree, c.tied, c.band, c.unexplained, c.side_wrong);
        }
    } else {
        const ReadPicture pic = read_render(reader, camera, samples);
        ledger.report("pixel");
        mean = pic.mean;
        error = pic.error;
        sumsq = pic.sumsq;
        part_value = pic.value;
        part_carried = pic.carried;
        span.assign(mean.size(), 0.0);
        delta.assign(mean.size(), 0.0);
        stats = pic.stats;
        lines = static_cast<long>(width) * height * samples;
    }
    const ObservationBuild observation = options.observation ? options.observation->build_cost() : ObservationBuild{};
    const Real read_seconds = seconds_since(t0) + Real(observation.seconds);
    if (read2::enabled() || read2::flag("BOLT_READ2_PROFILE")) {
        const auto end = Clock::now();
        double lamp = 0, maps = 0;
        if (frame)
            for (const auto& cost : frame->costs) {
                if (cost.name == "lamp end")
                    lamp = double(cost.seconds) * 1000;
                if (cost.name == "read maps")
                    maps = double(cost.seconds) * 1000;
            }
        using Ms = std::chrono::duration<double, std::milli>;
        std::printf(
            "READ2_MS lamp=%.3f maps=%.3f inputs=%.3f gather=%.3f picture=%.3f total=%.3f "
            "device_views=%ld host_views=%ld device_observations=%ld camera=%.3f sampling=%.3f correction=%.3f\n",
            lamp, maps, Ms(t0 - inputs_start).count(), Ms(picture_start - t0).count(), Ms(end - picture_start).count(),
            lamp + maps + Ms(end - inputs_start).count(), read2::device_views, read2::host_views,
            read2::device_observations, read2::camera_ms, read2::sampling_ms, read2::correction_ms);
    }
    if (read2::checking()) {
        read2::reference = true;
        Reader host(carrier, inputs, options);
        host.build_gather(camera);
        const auto ref =
            lookup_render(host, carrier, camera, lat, reps, cammap == "lines" ? PencilMode::LINES : PencilMode::RASTER);
        read2::reference = false;
        double worst = 0, diff = 0, mass = 0;
        bool valid = lookup && ref.mean.size() == mean.size() && ref.path == path && ref.cell == first_cell;
        if (valid)
            for (std::size_t i = 0; i < mean.size(); ++i) {
                const double error = std::abs(double(mean[i]) - double(ref.mean[i]));
                valid = valid && std::isfinite(error);
                worst = std::max(worst, error);
                mass += std::abs(double(ref.mean[i]));
                diff += error;
            }
        const double rel = valid && mass > 0 ? diff / mass : (valid && diff == 0 ? 0 : INFINITY);
        const double limit = mean.empty() ? 0 : (mass / mean.size()) * 1e-4;
        valid = valid && rel < 1e-6 && worst <= limit && !read2::map_errors && !read2::lamp_errors;
        std::printf("READ2_CHECK %s worst_abs=%.12g relL1=%.12g limit=%.12g map_errors=%ld lamp_errors=%ld\n",
                    valid ? "PASS" : "FAIL", worst, rel, limit, read2::map_errors, read2::lamp_errors);
        if (!valid)
            return 5;
    }
    if (const char* profile = std::getenv("BOLT_STAGE_TIMES"); profile && *profile == '1' && rf.frame) {
        for (const auto& cost : rf.frame->costs) {
            if (cost.name == "kept relation")
                std::printf("STAGE_TIMES kept_s=%.6f read_s=%.6f\n", double(cost.seconds), double(read_seconds));
        }
    }
    if (!read_dump.empty()) {
        replay::capture(read_dump, replay::StageId::READ, name, rk, rf, mean);
    }
    if (options.observation) {
        const auto used = stats.observation_used + repeat_work.observation_used;
        const auto fallback = stats.observation_fallback + repeat_work.observation_fallback;
        std::printf("DIRECT candidates=%ld used=%ld fallback=%ld primary=%ld repeated=%ld\n",
                    stats.observation_candidates + repeat_work.observation_candidates, used, fallback, lines, repeated);
        const bool first_ok = report_direct_samples("PRIMARY", stats, lines);
        const bool repeat_ok = report_direct_samples("REPEAT", repeat_work, repeated);
        if (!stats.observation_used || !first_ok || !repeat_ok) {
            std::fprintf(stderr, "direct read unavailable or incomplete; not a direct result\n");
            return 4;
        }
    }
    const long pixels = static_cast<long>(width) * height;
    std::printf("read %s %dx%d: %.1f s (frame %.1f s); camera lines %ld (%.2f a pixel), repetitions of "
                "lines with random parts %ld\n",
                read.c_str(), width, height, read_seconds, frame_seconds, lines,
                static_cast<Real>(lines) / static_cast<Real>(pixels), repeated);
    std::printf("  look-up events %ld (row entries %ld, %.1f a event); events with no row read by lines "
                "%ld; camera lines ended on faces %ld; walked from the camera %ld; chain lines %ld; "
                "lattice lines %ld; reads of the field by the rule %ld (refused %ld)\n",
                stats.lookup_events, stats.row_entries,
                stats.lookup_events > 0 ? static_cast<Real>(stats.row_entries) / stats.lookup_events : 0.0,
                stats.fallback_events, stats.table_reads, stats.walked_from_camera, stats.chain_lines,
                stats.lattice_lines, stats.reads, stats.refused);
    if (stats.map_unsure > 0) {
        std::string why;
        for (std::size_t k = 0; k < stats.map_reasons.size(); ++k) {
            if (stats.map_reasons[k] > 0) {
                why += std::string(why.empty() ? "" : ", ") + unsure_name(static_cast<Unsure>(k)) + " " +
                       std::to_string(stats.map_reasons[k]);
            }
        }
        std::printf("  the look-ups the map was not sure of, by reason: %s\n", why.c_str());
    }
    std::printf("  arrival at rows: by the lamp end's maps %ld events (%ld look-ups: seen %ld hidden %ld, "
                "%ld not sure and resolved by a line), by connections %ld made (%ld blocked)\n",
                stats.arrival_map, stats.map_asked, stats.map_seen, stats.map_hidden, stats.map_unsure,
                stats.connections, stats.blocked);
    std::printf("  not read, counted: rows of segments read %ld, row items with no product %ld, faces no out-entry "
                "holds %ld, fragments with no event at their surface %ld; lines ended on a cell with no ray part %ld; "
                "medium boxes: made %ld (SPACE), stored values read %ld (PIXEL), node lines of boxes on a marked "
                "fragment %ld\n",
                stats.segment_rows, stats.row_item_missing, stats.face_unheld, reader.gather_stats().gather_missed,
                stats.field_only_ends, reader.gather_stats().box_made, stats.box_reads,
                reader.gather_stats().box_marked);
    {
        // The area lamps' direct term, by the form asked (dform): a pixel's bins summed, cut by the form's own
        // geometry, undecided (taken by lines) and the lines sent.
        const DirectCounts d = reader.direct_counts();
        std::printf("  direct term of the area lamps (dform=%s): a pixel: bins summed %.2f, cut %.2f, undecided %.2f, "
                    "lines sent %.2f\n",
                    word("dform").c_str(), static_cast<Real>(d.summed) / pixels, static_cast<Real>(d.cut) / pixels,
                    static_cast<Real>(d.undecided) / pixels, static_cast<Real>(d.lines) / pixels);
    }
    if (stats.unresolved_lines > 0) {
        const Real n_pixels = static_cast<Real>(width) * static_cast<Real>(height);
        std::printf(
            "  lines ended by a cell's work budget (trapped in glass): %ld, carrying a pixel weight of "
            "(%.4g, %.4g, %.4g) a pixel (their flux: the picture's missing light is this weight times the light "
            "they would have found)\n",
            stats.unresolved_lines, stats.unresolved_weight.x / n_pixels, stats.unresolved_weight.y / n_pixels,
            stats.unresolved_weight.z / n_pixels);
    }
    if (reader.gather_stats().box_made > 0) {
        std::printf(
            "  medium boxes as gather nodes: made %ld (SPACE), numbers stored %ld (3 an isotropic box, 3 x the "
            "lattice's nodes a box of squares), node lines of boxes on a marked fragment %ld; PIXEL: stored values "
            "read %ld, in-scatter evaluations on gather lines %ld\n",
            reader.gather_stats().box_made, reader.gather_stats().box_values, reader.gather_stats().box_marked,
            stats.box_reads, stats.scatter_evals);
    }
    if (stats.patch_lit + stats.patch_shadow + stats.patch_mixed > 0) {
        std::printf("  per-patch list: (event, pencil) pairs answered by it: wholly lit %ld, wholly in shadow %ld; "
                    "looked up (a change across the patch or no list) %ld; the lists' own probes %ld look-ups\n",
                    stats.patch_lit, stats.patch_shadow, stats.patch_mixed, stats.patch_probes);
        std::printf("  map-only uncertain centre probes (no line): %ld\n", stats.patch_unsure);
    }
    std::printf("  what ended the lines (counts of the run): cut by weight %ld, cut by count (events %ld or steps %ld "
                "budget) %ld, "
                "ended by a cell's work budget %ld, ended on a cell with no ray part %ld; answers asked %ld (reader's "
                "own light's lines %ld), "
                "stretches through the empty space %ld, connections %ld (blocked %ld)\n",
                stats.cut_by_weight, static_cast<long>(options.max_events), static_cast<long>(options.max_steps),
                stats.cut_by_count, stats.unresolved_lines, stats.field_only_ends, stats.steps, stats.bare_steps,
                stats.empty_stretches, stats.connections, stats.blocked);
    std::printf("  lines walked a pixel by path: camera lines walked from the camera %.3f, chain lines "
                "%.3f, connections %.3f, reader lattice lines %.3f; row entries a pixel %.1f\n",
                static_cast<Real>(stats.walked_from_camera) / pixels, static_cast<Real>(stats.chain_lines) / pixels,
                static_cast<Real>(stats.connections) / pixels, static_cast<Real>(stats.lattice_lines) / pixels,
                static_cast<Real>(stats.row_entries) / pixels);
    if (lookup) {
        std::printf("  the cells by path (lookup events / events read by lines / camera lines ended on "
                    "faces):\n");
        for (std::size_t c = 0; c < cell_count; ++c) {
            const long lk = c < stats.lookup_by_cell.size() ? stats.lookup_by_cell[c] : 0;
            const long fb = c < stats.fallback_by_cell.size() ? stats.fallback_by_cell[c] : 0;
            const long fc2 = c < stats.face_by_cell.size() ? stats.face_by_cell[c] : 0;
            if (lk + fb + fc2 > 0) {
                std::printf("    cell %zu (%s): %ld / %ld / %ld\n", c, cell_name(c).c_str(), lk, fb, fc2);
            }
        }
    }

    say_begin("the files");
    // The files.
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3};
    const std::vector<std::size_t> shape2{static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    write_picture(base, width, height, mean);
    write_npy(base + "_error.npy", error, shape);
    write_picture(base + "_a", width, height, span);
    write_npy(base + "_delta.npy", delta, shape);
    if (!sumsq.empty()) {
        write_npy(base + "_sumsq.npy", sumsq, shape);
        std::ofstream(base + "_samples.txt") << samples << "\n";
    }
    write_npy(base + "_value.npy", part_value, shape);
    write_npy(base + "_carried.npy", part_carried, shape);
    if (lookup) {
        std::vector<Real> cells_of(static_cast<std::size_t>(pixels)), bits(static_cast<std::size_t>(pixels));
        for (std::size_t p = 0; p < cells_of.size(); ++p) {
            cells_of[p] = first_cell[p];
            bits[p] = path[p];
        }
        write_npy(base + "_cell.npy", cells_of, shape2);
        write_npy(base + "_path.npy", bits, shape2);
    }
    const auto average = [&](const std::vector<Real>& v) {
        Real t = 0.0;
        for (const Real x : v) {
            t += x;
        }
        return v.empty() ? Real(0.0) : t / static_cast<Real>(v.size());
    };
    {
        const Real v = average(part_value), c = average(part_carried), m = average(mean);
        std::printf("parts of the picture (means): emission %.6f, line-carried arrival %.6f, field-carried (the rest) "
                    "%.6f, total %.6f\n",
                    v, c, m - v - c, m);
    }
    // The cost of the picture, by class, as counts (docs/implementation.md 6): the frame's rows and the read's. The
    // line SEGMENTS are every segment the read makes, each once (read_segments): the cells' answers, the stretches
    // through the empty space, every connection and the maps' look-ups resolved by a line, SPACE (the gather's
    // build: once a frame) apart from PIXEL (the pixels' walks); `combined` adds the classes as counts (segments +
    // geometric operations + multiply-adds).
    say_begin("the cost of the picture, by class");
    ReadCost read_cost;
    // Charge every executed repetition, but only one camera pencil.
    stats.add(repeat_work);
    print_spatial_work(stdout, stats);
    if (options.gather == GatherMode::ANGULAR) {
        std::printf("angular events=%lld pilots=%lld domains=%lld lines=%lld products=%lld projected=%lld\n",
                    stats.angular_events, stats.angular_pilots, stats.angular_domains, stats.angular_lines,
                    stats.angular_products, stats.angular_projected);
        std::printf("angular pixel geometry: plans=%lld source-wall pairs=%lld source edges=%lld candidate cones=%lld "
                    "splits=%lld projected edges=%lld\n",
                    stats.angular_prepares, stats.angular_pairs, stats.angular_edges, stats.angular_cuts,
                    stats.angular_splits, stats.angular_masses);
    }
    std::printf("  sharp branch sampling (pixels, all repetitions): %ld trials, %ld skipped; weight cuts %ld\n",
                stats.branch_trials, stats.branch_skips, stats.cut_by_weight);
    read_cost.stats = stats;
    read_cost.built = reader.gather_stats();
    read_cost.observation = observation;
    read_cost.primary_lines = lines;
    read_cost.camera_tests = camera_raster_points;
    read_cost.pixels = static_cast<long>(width) * height;
    read_cost.seconds = read_seconds;
    const StageCost read_row_cost = read_row(read_cost);
    long long seg_frame = 0, geo = 0, mad = 0, stored = 0, draws = 0, raster_points = camera_raster_points;
    if (solved) {
        for (const StageCost& c : frame->costs) {
            seg_frame += c.segments;
            geo += c.geometric_total();
            mad += c.multiply_adds;
            stored += c.stored_values;
            draws += c.draws;
            for (const NamedCount& g : c.geometric) {
                if (g.name.find("lattice points tested") != std::string::npos) {
                    raster_points += g.count;
                }
            }
        }
    }
    const ReadSegments read_seg = read_segments(read_cost);
    const long long seg_read = read_seg.total();
    geo += read_row_cost.geometric_total();
    mad += read_row_cost.multiply_adds;
    stored += read_row_cost.stored_values;
    const long long combined = seg_frame + seg_read + geo + mad;
    {
        std::ofstream cost_file(base + "_cost.txt");
        cost_file << "solve " << word("solve") << "\nreader " << word("reader") << "\norder " << key("order")
                  << "\norder_source " << (rk.given("order") ? "explicit" : "reader_default") << "\n";
        cost_file << "segments_frame " << seg_frame << "\nsegments_read " << seg_read << "\nsegments_read_space "
                  << read_seg.space << "\nsegments_read_pixel " << read_seg.pixel << "\ngeometric " << geo
                  << "\nmultiply_adds " << mad << "\nstored " << stored << "\ncombined " << combined << "\ndraws "
                  << draws + read_row_cost.draws << "\nraster_points " << raster_points << "\ngather_raster_cells "
                  << reader.gather_stats().gather_raster_cells << "\ngather_fragments "
                  << reader.gather_stats().gather_fragments << "\ngather_answers "
                  << reader.gather_stats().gather_answers << "\ngather_marked " << reader.gather_stats().gather_marked
                  << "\ngather_events " << stats.gather_events << "\ngather_lookups " << stats.gather_lookups
                  << "\ngather_fallback_lines " << stats.gather_fallback_lines << "\nunresolved_lines "
                  << stats.unresolved_lines << "\nunresolved_weight_x " << stats.unresolved_weight.x
                  << "\nunresolved_weight_y " << stats.unresolved_weight.y << "\nunresolved_weight_z "
                  << stats.unresolved_weight.z << "\nbox_made " << reader.gather_stats().box_made << "\nbox_reads "
                  << stats.box_reads << "\nbox_marked " << reader.gather_stats().box_marked << "\ngather_cut "
                  << stats.gather_cut << "\ngather_undecided " << stats.gather_undecided << "\ngather_sub_lines "
                  << stats.gather_sub_lines << "\ngather_fine_lookups " << stats.gather_fine_lookups
                  << "\ndirect_summed " << reader.direct_counts().summed << "\ndirect_cut "
                  << reader.direct_counts().cut << "\ndirect_undecided " << reader.direct_counts().undecided
                  << "\ndirect_lines " << reader.direct_counts().lines << "\ngather_unknown " << stats.gather_unknown
                  << "\ngather_nodes_made " << stats.gather_nodes_made << "\ngather_node_lookups "
                  << stats.gather_node_lookups << "\ngather_node_events " << stats.gather_node_events
                  << "\ngather_node_misses " << stats.gather_node_misses << "\nbox_made "
                  << reader.gather_stats().box_made << "\nbox_values " << reader.gather_stats().box_values
                  << "\nbox_reads " << stats.box_reads << "\nscatter_evals " << stats.scatter_evals << "\nmap_lookups "
                  << stats.map_asked << "\npixels " << pixels << "\nframe_seconds " << frame_seconds
                  << "\nread_seconds " << read_seconds << "\nmaterialize_seconds " << observation.seconds << "\n";
    }
    // The gather's cost by class, SPACE against PIXEL (docs/implementation.md 7.1): the rasters made once for the
    // frame (cells, fragments, fragment answers: rows read once a fragment) and what a pixel costs (look-ups: one a
    // node in its hemisphere, and the lines taken from the event where a node lands on a fragment that is not a
    // terminal or on nothing); the segments of the wide part are zero by construction.
    if (reader.gather_active()) {
        const ReadStats& gs = reader.gather_stats();
        std::printf(
            "gather: SPACE: lattice of %zu directions, rasters %lld cells (%d a side), %lld fragments, "
            "%lld fragment answers (%lld marked, not terminals); PIXEL: %.1f events gathered, %.1f look-ups, "
            "%.2f fall-back lines a pixel; %lld events whose cell could not say its density; NODES: SPACE %lld "
            "made (%lld look-ups) on %zu patches, PIXEL %.2f interpolations a pixel, %lld events with no nodes; "
            "FORM: %.2f nodes cut, %.2f undecided, %.2f sub-lines, %.2f finer look-ups a pixel\n",
            reader.gather_nodes(), static_cast<long long>(gs.gather_raster_cells), reader.gather_cells(),
            static_cast<long long>(gs.gather_fragments), static_cast<long long>(gs.gather_answers),
            static_cast<long long>(gs.gather_marked), static_cast<Real>(stats.gather_events) / pixels,
            static_cast<Real>(stats.gather_lookups) / pixels, static_cast<Real>(stats.gather_fallback_lines) / pixels,
            static_cast<long long>(stats.gather_unknown), static_cast<long long>(stats.gather_nodes_made),
            static_cast<long long>(stats.gather_node_lookups), reader.patch_count(),
            static_cast<Real>(stats.gather_node_events) / pixels, static_cast<long long>(stats.gather_node_misses),
            static_cast<Real>(stats.gather_cut) / pixels, static_cast<Real>(stats.gather_undecided) / pixels,
            static_cast<Real>(stats.gather_sub_lines) / pixels, static_cast<Real>(stats.gather_fine_lookups) / pixels);
    }
    const Real mean_all = average(mean), mean_a = average(span), mean_b = average(error);
    if (rf.scene) {
        print_toy_measured(name, rf.scene->camera, mean);
    }
    std::printf("picture: mean pixel %.6f -> %s.npy; (a) the reconstruction's difference: mean span %.3e (signed "
                "delta %+.3e); in-run width %.3e; cost: segments %lld (frame %lld, read %lld), geometric %lld, "
                "multiply-adds %lld, combined %lld\n",
                mean_all, base.c_str(), mean_a, average(delta), mean_b, seg_frame + seg_read, seg_frame, seg_read, geo,
                mad, combined);

    // Against a reference (one run: the statistics of 9.4 need R runs, read_stats).
    Real mean_abs = -1.0, mean_diff = 0.0;
    if (keys.count("ref")) {
        const std::vector<Real> ref = read_npy_f8(keys["ref"] + ".npy");
        const std::vector<Real> ref_error = read_npy_f8(keys["ref"] + "_error.npy");
        if (ref.size() != mean.size() || ref_error.size() != mean.size()) {
            std::fprintf(stderr, "the reference %s has %zu values, the picture %zu\n", keys["ref"].c_str(), ref.size(),
                         mean.size());
            return 2;
        }
        std::vector<Real> diff(mean.size());
        Real abs_sum = 0.0, sum = 0.0;
        for (std::size_t k = 0; k < mean.size(); ++k) {
            diff[k] = mean[k] - ref[k];
            abs_sum += std::fabs(diff[k]);
            sum += diff[k];
        }
        mean_abs = abs_sum / static_cast<Real>(mean.size());
        mean_diff = sum / static_cast<Real>(mean.size());
        write_npy(base + "_diff.npy", diff, shape);
        const PictureComparison c = compare_pictures({width, height, mean, error}, {width, height, ref, ref_error}, 8);
        std::printf("against the reference %s: mean deviation %+.3e (%+.2f se; %+.3f %% of the mean %.5f), "
                    "mean |difference| %.3e; blocks of 8 x 8 beyond 3 se: "
                    "%d of %d\n",
                    keys["ref"].c_str(), c.deviation, c.z, 100.0 * c.relative, c.truth_mean, mean_abs, c.beyond3,
                    c.blocks);
    }
    // The one line of the run.
    std::printf("SUMMARY scene=%s read=%s arrival=%s recon=%d size=%dx%d lat=%d reps=%d n=%d K=%d lp=%d ld=%d "
                "lamp=%ld lampd=%d share=%s batch=%ld frame_s=%.1f read_s=%.1f lines=%ld row_entries=%ld "
                "mean=%.5f span=%.3e width=%.3e segments=%lld combined=%lld keys: %s",
                name.c_str(), read.c_str(), lookup ? arrival.c_str() : "-", recon ? 1 : 0, width, height, lat, reps, n,
                K, lp, ld, lamp_lines, lamp_d, share_name.c_str(), batch, frame_seconds, read_seconds, lines,
                stats.row_entries, mean_all, mean_a, mean_b, seg_frame + seg_read, combined, effective.c_str());
    if (mean_abs >= 0.0) {
        std::printf(" ref=%s mean_abs_diff=%.3e mean_diff=%+.3e", keys["ref"].c_str(), mean_abs, mean_diff);
    }
    std::printf("\n");
    if (solved) {
        // The cost of every frame by class, with the read (docs/implementation.md 6).
        print_cost_classes(stdout, *frame, &read_cost);
    } else {
        // Pure ray limit: no field frame, but every camera and secondary
        // launch still counts. Cross-cell stretches are reported separately.
        const long long issued = stats.read_launches() + read_cost.built.read_launches();
        std::printf("RAY LIMIT: primary %lld outgoing %lld connect %ld TOTAL %lld PIXELS %ld\n", stats.primary_walks,
                    stats.outgoing_walks, stats.connections, issued, read_cost.pixels);
    }
    ledger.report("diagnostics");
    if (key("cost") != 0) {
        const auto& b = read_cost.built;
        const auto work = [](const char* stage, const ReadStats& s) {
            std::printf("READ_WORK stage=%s dispatch=%lld events=%ld steps=%ld bare_steps=%ld empty_stretches=%ld "
                        "entries=%ld tables=%ld rows=%ld row_items=%ld lamp_maps=%ld gather=%ld gather_nodes=%ld "
                        "angular_lines=%lld products=%lld pairs=%lld edges=%lld cuts=%lld splits=%lld masses=%lld\n",
                        stage, s.read_launches(), s.camera_events + s.reader_events, s.steps, s.bare_steps,
                        s.empty_stretches, s.reads, s.table_reads, s.row_reads + s.lookup_events + s.segment_rows,
                        s.row_entries, s.map_asked, s.gather_lookups, s.gather_node_lookups, s.angular_lines,
                        s.angular_products, s.angular_pairs, s.angular_edges, s.angular_cuts, s.angular_splits,
                        s.angular_masses);
        };
        work("gather_build", b);
        work("pixel", stats);
        if (options.shell > 1) {
            const auto shell = [](const char* side, const ReadStats::ShellWork& w) {
                std::printf("SHELL side=%s locate=%lld valid=%lld trials=%lld skipped=%lld\n", side, w.locate, w.valid,
                            w.trials, w.skipped);
            };
            shell("in", stats.shell_in);
            shell("out", stats.shell_out);
        }
        std::printf("READ_COUNTS pixels=%ld primary=%ld repeats=%ld lattice=%ld chain=%ld "
                    "gather_cells=%ld fragments=%ld answers=%ld marked=%ld "
                    "gather_lookups=%ld fallback=%ld projected=%lld\n",
                    read_cost.pixels, lines, repeated, stats.lattice_lines, stats.chain_lines, b.gather_raster_cells,
                    b.gather_fragments, b.gather_answers, b.gather_marked, stats.gather_lookups,
                    stats.gather_fallback_lines, stats.angular_projected);
    }
    if (solved && key("cost") != 0) {
        print_cost_table(stdout, *frame);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
