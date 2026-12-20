// The frame of a read program (docs/implementation.md 7): the scene cut into cells, assembled and solved once (or,
// with read=lines and e=0, assembled and bound for path tracing by the cells), and the read's inputs and options made
// from the keys (read_keys.hpp). Header only: every program is built twice (one real type each) from its own source.
#pragma once
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <malloc.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/angular.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/pencil/lookup.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#ifdef BOLT_WITH_GPU_BUILDER
#include "bolt/frontend/triangles/optix/device_front.hpp"
#include "formula_stage.hpp"
#endif
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/scene/toy_scenes.hpp"
#include "camera_key.hpp"
#include "../../src/geometry/load_check.hpp"
#include "progress.hpp"
#include "read_keys.hpp"
#include "region_resolution.hpp"
#include "toy_expected.hpp"

namespace bolt::setup {

    // The formula stage's hold kept by a replay (bound frame) until the replay lets it go.
    inline std::shared_ptr<void>& deferred_formula_hold() {
        static std::shared_ptr<void> hold;
        return hold;
    }


    // The empty space's table is made with this many sub-directions a side; nothing in the program reads the
    // count back (the table's rule is the adaptive one of the cells), so it is not a key.
    constexpr int TABLE_S = 8;

    // The cells' blocks as they are after the builder: how many, the sparse values counted and hashed bit by bit (the
    // pattern and the values of every block of every cell, in order), so that two frames can be said to have the same
    // operators.
    inline std::string operators_fingerprint(const Operators& ops) {
        std::uint64_t hash = 1469598103934665603ULL, unordered = 0;
        const auto mix = [&](std::uint64_t v) { hash = (hash ^ v) * 1099511628211ULL; };
        long blocks = 0, nonzeros = 0, other = 0;
        for (const std::shared_ptr<const FieldPart>& part : ops.parts) {
            if (!part) {
                continue;
            }
            for (const Block& block : part->blocks) {
                ++blocks;
                const SparseBlock* sparse = std::get_if<SparseBlock>(&block.payload);
                if (sparse == nullptr) {
                    ++other;
                    continue;
                }
                nonzeros += static_cast<long>(sparse->vals.size());
                for (std::size_t k = 0; k < sparse->vals.size(); ++k) {
                    // The same, each entry alone (summed: the order of the entries does not enter).
                    std::uint64_t one = 1469598103934665603ULL ^ static_cast<std::uint64_t>(blocks);
                    const auto mix_one = [&](std::uint64_t v) { one = (one ^ v) * 1099511628211ULL; };
                    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(sparse->rows[k])));
                    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(sparse->cols[k])));
                    mix_one(static_cast<std::uint64_t>(static_cast<std::uint32_t>(sparse->rows[k])));
                    mix_one(static_cast<std::uint64_t>(static_cast<std::uint32_t>(sparse->cols[k])));
                    for (const Real v : {sparse->vals[k].x, sparse->vals[k].y, sparse->vals[k].z}) {
                        std::uint32_t bits;
                        std::memcpy(&bits, &v, sizeof bits);
                        mix(bits);
                        mix_one(bits);
                    }
                    unordered += one;
                }
            }
        }
        char text[260];
        std::snprintf(
            text, sizeof text,
            "OPERATORS blocks %ld (%ld not sparse), sparse values %ld, hash %016llx, hash of the entries alone %016llx",
            blocks, other, nonzeros, static_cast<unsigned long long>(hash), static_cast<unsigned long long>(unordered));
        return text;
    }

    // The frame of a run: the cells' scene, the camera, the frame solved once (or, with read=lines and e=0, the
    // cells assembled and bound, with no solve) and what the read needs of it. Built in place by
    // build_read_frame and never moved (the read's inputs point into it).
    struct ReadFrame {
        ReadFrame() = default;
        ReadFrame(const ReadFrame&) = delete;
        ReadFrame& operator=(const ReadFrame&) = delete;

        std::shared_ptr<const Scene> scene;
        CarryCamera camera;
        std::vector<UnifiedCell> cells;  // the cells when no frame was run (e = 0, read=lines)
        std::size_t region_count = 0;
        std::unique_ptr<FrameResult> frame;
        std::unique_ptr<AssembledScene> assembled;
        std::unique_ptr<Carrier> bare_carrier;
        FieldSolution empty_solution;
        bool solved = false, lookup = true;
        int events = 0, steps = 0;
        std::uint64_t stream = 0;
        std::string effective;
        Real frame_seconds = 0.0;

        const Carrier& carrier() const { return solved ? frame->carrier() : *bare_carrier; }
        std::string cell_name(std::size_t c) const {
            if (!scene) {
                return "cell " + std::to_string(c);
            }
            return c < region_count ? scene->regions[c].name : std::string("empty space");
        }
    };

    // The wall clock at a place of the frame's making (seconds since the epoch), for the stage table (tools/e2e_stages.py).
    // Called when the front end has made the cells (the shared stages' end): a program may begin device start-up of its own then (BOLT_PREPARE_AT=shared).
    inline std::function<void()>& after_shared_stages_hook() {
        static std::function<void()> hook;
        return hook;
    }

    // The frame's index in a process that renders several (BOLT_E2E_FRAMES, scope_replay): frame f turns the camera by f times BOLT_E2E_TURN_DEG degrees about its
    // up axis, so that nothing of a frame is reused that a new camera would not allow.
    inline int& e2e_frame_index() {
        static int index = 0;
        return index;
    }

    inline void turn_camera_for_frame(Scene& scene) {
        const int f = e2e_frame_index();
        if (f <= 0)
            return;
        const char* text = std::getenv("BOLT_E2E_TURN_DEG");
        const float a = (text ? std::strtof(text, nullptr) : 3.0f) * float(f) * 3.14159265f / 180.0f, cs = std::cos(a), sn = std::sin(a);
        Camera& c = scene.camera;
        const Vec3 forward = normalize(Vec3{c.forward.x * cs + c.right.x * sn, c.forward.y * cs + c.right.y * sn, c.forward.z * cs + c.right.z * sn});
        c.forward = forward;
        c.right = normalize(cross(forward, c.up));
        c.up = cross(c.right, forward);
    }

    inline void e2e_clock(const char* what) {
        std::printf("SCOPE_CLOCK %s %.4f\n", what,
                    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        std::fflush(stdout);
    }

    // Replay needs the same bound cells, options and map stages, without a solve.
    struct BoundSetup {
        FrameCounts counts;
        std::vector<Stage> stages;
    };

    // Builds the frame of the keys (docs/implementation.md 7): the one frame every read of a run is made on.
    inline void build_read_frame(ReadFrame& rf, const std::string& name, int width, int height, const ReadKeys& rk,
                                 bool retain_paths = false, bool want_flight = false,
                                 FrameCounts* measured_counts = nullptr, BoundSetup* bound = nullptr) {
        const std::map<std::string, std::string>& keys = rk.keys;
        const auto key = [&](const char* k) { return rk.key(k); };
        const auto real = [&](const char* k) { return rk.real(k); };
        const auto word = [&](const char* k) { return rk.word(k); };
        const bool lookup = word("read") == "lookup";
        const Real e = static_cast<Real>(real("e"));
        const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
        const int hm = static_cast<int>(key("hm"));
        const Real table_c = real("tc");
        const int lp = static_cast<int>(key("lp")), ld = static_cast<int>(key("ld"));
        const long lamp_lines = key("lamp");
        const int lamp_d = static_cast<int>(key("lampd"));
        const int rounds = static_cast<int>(key("rounds"));
        const long batch = key("batch");
        const std::uint64_t stream = static_cast<std::uint64_t>(key("stream") + 7919 * batch);
        const std::string share_name = word("share");
        // sources=rays: the comparison setting (the lamp side's SOURCES_RAYS, the empty space's sources as rays, the
        // emitter points refined by their pilot).
        const bool rays = word("sources") == "rays";
        const ShareSetting share = share_name == "rays"     ? ShareSetting::ALL_RAYS
                                   : share_name == "needed" ? ShareSetting::NEEDED
                                                            : ShareSetting::ALL_FIELD;
        // The cells: a scene of the kit or of scenes.hpp cut by the front end, or (arrangement=1)
        // a hand-written arrangement of the unified cells (handmade/arrangements.hpp: a cell with a
        // row on a product, a cell that gives the field only, ...).
        say_begin("the scene: load and cut into cells");
        auto t0 = Clock::now();
        const bool arrangement = key("arrangement") != 0;
        const bool device_front = word("front") == "device";
        // BOLT_FRAME_HEAP=trim keeps the allocator's own policy (to measure what the next lines make of the stages).
        const char* heap_policy = std::getenv("BOLT_FRAME_HEAP");
        if (device_front && !(heap_policy != nullptr && std::strcmp(heap_policy, "trim") == 0)) {
            // The device front's host containers are made and filled stage after stage (the cut's tables, tau's tables,
            // the operators): memory that is freed stays in the process, so that the next container finds pages already
            // made (a first touch costs a page fault a page, and a block of 32 MB or more is given back at its free).
            mallopt(M_MMAP_THRESHOLD, 32 * 1024 * 1024);
            mallopt(M_TRIM_THRESHOLD, std::numeric_limits<int>::max());
            mallopt(M_TOP_PAD, 256 * 1024 * 1024);
        }
        const bool kind_is_formula = word("kind") != "lines";
#ifdef BOLT_WITH_GPU_BUILDER
        std::unique_ptr<DeviceFrontResult> device;
        const auto device_front_status = [](const DeviceFrontOptions& o, DeviceFrontResult& r) {
            return bolt::device_front(o, r);
        };
#endif
        std::shared_ptr<const Scene>& scene = rf.scene;
        CarryCamera& camera = rf.camera;
        std::vector<UnifiedCell>& cells = rf.cells;
        std::size_t& region_count = rf.region_count;
        int events = static_cast<int>(key("events")), steps = static_cast<int>(key("steps"));
        if (arrangement) {
            ArrangementCounts counts;
            counts.n = n;
            counts.K = K;
            counts.passage = {lp, ld, 4, stream};
            counts.handover_m = hm;
            counts.table_s = TABLE_S;
            Arrangement a = make_arrangement(name, width, height, counts);
            camera = a.camera;
            for (HandmadeCell& h : a.cells) {
                cells.push_back(std::move(h.cell));
            }
            region_count = cells.size();
            events = events > 0 ? events : 64;
            steps = steps > 0 ? steps : 4 * events;
        } else {
            load::Session load_time;
            Scene loaded = load_scene(name, width, height);
            if (keys.count("cam")) {
                apply_camera_key(loaded, keys.at("cam"), width, height);
            }
            turn_camera_for_frame(loaded);
            scene = std::make_shared<const Scene>(std::move(loaded));
            e2e_clock("scene_made");
            events = events > 0 ? events : walk_cut(largest_albedo(*scene));
            steps = steps > 0 ? steps : 4 * events;
            KindChoice kind;
            kind.formula = word("kind") != "lines";
            kind.sky_d = static_cast<int>(key("skyd"));
            kind.lattice.l_p = lp;
            kind.lattice.l_d = ld;
            kind.lattice.l_u = static_cast<int>(key("lu"));
            kind.lattice.emitter_points = static_cast<int>(key("ep"));
            kind.lattice.report = key("breport") != 0;
            kind.lattice.balance_sweeps = static_cast<int>(key("bsweeps"));
            kind.lattice.fine_reference = static_cast<int>(key("bfine"));
            kind.lattice.certify = key("certify") != 0;
            kind.sources_as_rays = rays;
            // The deposit of the formula kind's lines (FormulaCounts::deposit): the setting by its names.
            using DepositSetting = decltype(kind.lattice.deposit);
            const std::string deposit = word("deposit");
            kind.lattice.deposit = deposit == "hit"       ? DepositSetting::HIT
                                   : deposit == "weights" ? DepositSetting::WEIGHTS
                                                          : DepositSetting::FOOTPRINT;
            kind.lattice.order = static_cast<int>(key("order"));
            kind.lattice.direction_tent = key("tent") != 0;
            const auto grid = key("nk") ? balanced_counts(*scene, n, K) : std::vector<CellCounts>{};
            UnifiedScene unified;
            if (device_front) {
#ifdef BOLT_WITH_GPU_BUILDER
                // The device's front end makes the cells, the assembly and the operators at once; the frame binds them.
                DeviceFrontOptions o;
                o.name = name;
                o.width = width;
                o.height = height;
                o.scene = scene;
                o.kind = kind;
                o.handover_m = hm;
                o.table_s = TABLE_S;
                o.table_c = table_c;
                o.retain_cover = retain_paths || word("reader") == "direct";
                o.keys = {{"n", std::to_string(n)},
                          {"K", std::to_string(K)},
                          {"lp", std::to_string(lp)},
                          {"ld", std::to_string(ld)},
                          {"events", std::to_string(events)},
                          {"stream", std::to_string(key("stream"))},
                          {"batch", std::to_string(batch)},
                          {"share", share_name},
                          {"handon", word("handon")},
                          {"table", word("table")},
                          {"trays", std::to_string(key("trays"))}};
                device = std::make_unique<DeviceFrontResult>();
                if (device_front_status(o, *device) != 0) {
                    throw std::runtime_error("the device's front end did not make the cells");
                }
                unified = std::move(device->unified);
#else
                throw std::runtime_error("front=device needs a build with the GPU builder (BOLT_WITH_GPU_BUILDER)");
#endif
            } else {
                unified = unified_scene(scene, n, K, grid, kind);
            }
            e2e_clock("front_made");
            if (after_shared_stages_hook()) {
                after_shared_stages_hook()();
            }
            load_time.finish();
            std::string kinds;
            for (const std::string& k : unified.kinds) {
                kinds += (kinds.empty() ? "" : ", ") + k;
            }
            std::printf("kinds of the regions' cells: %s\n", kinds.c_str());
            camera = unified.camera;
            region_count = scene->regions.size();
            cells = std::move(unified.cells);
        }
        const std::string effective = rk.effective(events, steps, stream);
        std::printf("counts: %s\n", effective.c_str());
        const Real cells_s = seconds_since(t0);
        if (scene) {
            print_toy_expected(name);
            std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n", scene->name.c_str(),
                        scene->regions.size(), scene->triangles.size(), scene->materials.size(), seconds_since(t0));
        } else {
            std::printf("arrangement %s: %zu cells, %.1f s\n", name.c_str(), cells.size(), seconds_since(t0));
        }

        // The back end up to the solved field. With read=lines and e=0 nothing is solved: the read
        // follows every line (path tracing through the cells).
        const bool solved = lookup || e != 0.0;
        std::unique_ptr<FrameResult>& frame = rf.frame;
        std::unique_ptr<AssembledScene>& assembled = rf.assembled;
        std::unique_ptr<Carrier>& bare_carrier = rf.bare_carrier;
        FieldSolution& empty_solution = rf.empty_solution;
        t0 = Clock::now();
        if (solved) {
            LampCounts lamp;
            lamp.lines = lamp_lines;
            lamp.direction_side = lamp_d;
            lamp.max_events = events;
            lamp.max_steps = steps;
            lamp.sequence_length = 4;
            lamp.field_sources = rays ? SOURCES_RAYS : SOURCES_AS_DECLARED;
            lamp.stream = stream;
            lamp.share = share;
            lamp.event_share = static_cast<Real>(real("eshare"));
            lamp.event_depth = static_cast<int>(key("edepth"));
            FrameCounts fc;
            fc.want_flight = lamp.want_flight = want_flight || word("reader") == "flight";
            fc.handover_m = hm;
            fc.table_s = TABLE_S;
            fc.table_c = table_c;
            fc.builder.l_p = lp;
            fc.builder.l_d = ld;
            fc.builder.max_events = events;
            fc.builder.stream = stream;
            fc.builder.share = share;
            // The hand-on of the exits, one setting for the builder and the solve (the solve reads the builder's).
            const std::string handon = word("handon");
            fc.builder.hand_on = handon == "bound"   ? HandOn::BOUND
                                 : handon == "point" ? HandOn::POINT_READER
                                                     : HandOn::NONE;
            fc.on_begin = [](const std::string& stage) { say_begin(("the frame's stage " + stage).c_str()); };
            fc.solve.max_rounds = rounds;
            fc.solve.compressed = word("solve") == "compressed";
            fc.order = static_cast<int>(key("order"));
            fc.retain_paths = retain_paths || word("reader") == "direct";
            // The lamp end may launch a finite source by its lines, except where the light must stay a
            // right-hand side (the paths kept for the direct read, the comparison setting, a hand-written
            // arrangement, the lines kind, an explicit share).
            lamp.area_first_flight = lookup && !fc.retain_paths && !arrangement && !rays && word("kind") == "formula" &&
                                     share == ShareSetting::NEEDED;
            fc.emitter.join = static_cast<Real>(key("ejoin")) / 100.0;
            fc.emitter.max_points = static_cast<int>(key("emax"));
            if (const char* sm = std::getenv("BOLT_SOLVE_STORAGE")) {
                if (std::strcmp(sm, "dense") == 0)
                    fc.storage.format = BlockFormat::DENSE;
                else if (std::strcmp(sm, "low_rank") == 0)
                    fc.storage.format = BlockFormat::LOW_RANK;
                else if (std::strcmp(sm, "sparse") == 0)
                    fc.storage.format = BlockFormat::SPARSE;
            }
            if (const char* st = std::getenv("BOLT_SOLVE_STORAGE_TOL")) {
                if (st[0] != '\0')
                    fc.storage.tolerance = static_cast<Real>(std::atof(st));
            }
            fc.emitter.pilot = rays;
            say_begin("the frame: assembly, builder, the stages, the loop");
            std::vector<Stage> stages = standard_stages(lamp);
            if (word("gather") == "split" && rk.key("leaves") > 0) {
                append_angular_stages(stages);
                append_projection_stages(stages, static_cast<int>(rk.key("leaves")), true);
            } else if (word("gather") == "angular") {
                append_angular_stages(stages);
                if (rk.key("push") == 2 && rk.key("leaves") > 0) {
                    append_projection_stages(stages, static_cast<int>(rk.key("leaves")));
                }
            }
            Real shared_s = cells_s, express_s = 0.0;
            // What the host's own stage (S8) made of its three parts, by the cells' seconds summed (formula_ledger),
            // and what the driver made of them on the device (its walls).
            formula_ledger_reset();
            std::string stage_text, laps_text;
            if (device_front) {
#ifdef BOLT_WITH_GPU_BUILDER
                // The line-built kind's operators come with the product; the formula kind's are expressed here by the
                // host, as run_frame's builder does (the product holds the shared stages only).
                const auto t_express = Clock::now();
                Operators operators = std::move(device->ops);
                FormulaStageTimes stage;
                std::shared_ptr<void> held;
                Real prepare_s = 0.0;
                if (kind_is_formula) {
                    FormulaStageParts parts;
                    std::string error;
                    if (!parse_formula_stage_parts(word("formula"), &parts, &error)) {
                        throw std::runtime_error(error);
                    }
                    // The carrier and the channels need the cells' geometry and the assembly's entries alone: they are made on a thread of their own beside the formula
                    // stage (the binding of the frame took them after it: 0.8 s in reading_room) and handed to the frame as the operators' own.
                    std::future<std::pair<std::shared_ptr<Carrier>, std::shared_ptr<Channels>>> bind_prep =
                        std::async(std::launch::async, [&cells, &assembled = device->assembled] {
                            std::vector<const UnifiedCell*> pointers;
                            for (const UnifiedCell& c : cells) {
                                pointers.push_back(&c);
                            }
                            auto carrier = std::make_shared<Carrier>(pointers);
                            auto channels = std::make_shared<Channels>(*carrier, assembled);
                            return std::make_pair(carrier, channels);
                        });
                    held = formula_stage(cells, device->assembled.cell_entries, parts, &stage);
                    const auto t_prepare = Clock::now();
                    operators = prepare_operators(cells, device->assembled, fc.builder, fc.storage);
                    prepare_s = seconds_since(t_prepare);
                    auto bind_made = bind_prep.get();
                    if (!operators.carrier && !operators.channels) {
                        operators.carrier = std::move(bind_made.first);
                        operators.channels = std::move(bind_made.second);
                    }
                }
                e2e_clock("formula_end");
                // What run_frame does after its builder: the cells with a field part and no ray part (or that give the
                // field only) take the framework's table ray part on the assembly's entries.
                for (std::size_t c = 0; c < cells.size(); ++c) {
                    UnifiedCell& cell = cells[c];
                    if (cell.geometry.has_region() &&
                        (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                        cell.rays = rays_from_field(cell, device->assembled.cell_entries[c]);
                    }
                }
                e2e_clock("rays_end");
                express_s = seconds_since(t_express);
                if (bound) {
                    // A replay runs the stages itself: the frame is bound to what the device made, nothing is solved.
                    *bound = {fc, std::move(stages)};
                    frame = std::make_unique<FrameResult>(
                        bind_frame_bound(std::move(cells), std::move(device->assembled), std::move(operators), fc));
                } else {
                    const auto warm = gpu::warm_frame();
                    frame = std::make_unique<FrameResult>(run_frame_bound(std::move(cells), std::move(device->assembled),
                                                                          std::move(operators), fc, stages));
                    if (measured_counts) {
                        *measured_counts = fc;
                    }
                }
                if (kind_is_formula) {
                    // The stage's page-locked memory was given back on a thread of its own beside the read: joined
                    // here, where the frame has ended (a replay that runs the stages itself keeps the hold to the end of its scope, where the
                    // thread is long done: the join took 0.2 s of the binding in reading_room).
                    const auto t_join = Clock::now();
                    if (bound) {
                        deferred_formula_hold() = std::move(held);
                    }
                    held.reset();
                    const Real joined_s = seconds_since(t_join);
                    char text[1200];
                    std::snprintf(
                        text, sizeof text,
                        "; formula=%s: the driver %.3f s (patches %.3f by %s, tau %.3f by %s, operator %.3f by %s, "
                        "between %.3f [the reserve %.3f on its thread, waited %.3f; the device's memory given back "
                        "%.3f, the page-locked on its thread %.3f, waited %.3f at the frame's end]; the device pool's "
                        "high marks: used %.0f MiB, reserved %.0f MiB), prepare_operators %.3f s",
                        word("formula").c_str(), stage.total, stage.patches, stage.patches_by.c_str(), stage.tau,
                        stage.tau_by.c_str(), stage.op, stage.op_by.c_str(),
                        stage.total - stage.patches - stage.tau - stage.op, stage.reserve, stage.reserve_wait,
                        stage.release, stage.release_wall ? *stage.release_wall : 0.0f, joined_s, stage.pool_used_high,
                        stage.pool_reserved_high, prepare_s);
                    stage_text = text;
                    stage.laps.push_back({"stage.release_thread", stage.release_wall ? *stage.release_wall : 0.0f});
                    stage.laps.push_back({"stage.release_waited", joined_s});
                    laps_text = "STAGE LAPS (s) reserve=" + stage.reserve_mode + ":";
                    for (const auto& lap : stage.laps) {
                        // (a lap's name can be long: it is never cut, or its number is lost)
                        char value[32];
                        std::snprintf(value, sizeof value, "=%.3f", lap.second);
                        laps_text += " " + lap.first + value;
                    }
                }
#endif
            } else {
                if (bound) {
                    *bound = {fc, std::move(stages)};
                    frame = std::make_unique<FrameResult>(bind_frame(std::move(cells), fc));
                } else {
                    const auto warm = gpu::warm_frame();
                    frame = std::make_unique<FrameResult>(run_frame(std::move(cells), fc, stages));
                    if (measured_counts) {
                        *measured_counts = fc;
                    }
                }
                for (const StageCost& row : frame->costs) {
                    if (row.name == "assembly") {
                        shared_s += row.seconds;
                    } else if (row.name == "builder" || row.name == "channels") {
                        express_s += row.seconds;
                    }
                }
            }
            const FormulaLedger ledger = formula_ledger();
            std::printf(
                "FRONT front=%s kind=%s: shared stages (scene to the assembly's end) %.3f s, the cells' own stage "
                "(builder and channels) %.3f s, together %.3f s%s; the host's cells (%ld formula cells, seconds summed "
                "over "
                "them): patches %.3f, tau %.3f, operator %.3f, the whole of the longest %.3f\n",
                device_front ? "device" : "host", word("kind").c_str(), shared_s, express_s, shared_s + express_s,
                stage_text.c_str(), ledger.cells, ledger.seconds_patches, ledger.seconds_tau, ledger.seconds_operator,
                ledger.seconds_cell_worst);
            if (!laps_text.empty()) {
                std::printf("%s\n", laps_text.c_str());
            }
            std::printf("%s\n", operators_fingerprint(frame->operators()).c_str());
            if (frame->emitter_report.pieces > 0) {
                std::printf("emitter points: %ld pieces, %ld refined by their pilot, points %ld -> %ld, pilot lattice "
                            "points %ld; by count p:",
                            frame->emitter_report.pieces, frame->emitter_report.refined,
                            frame->emitter_report.points_before, frame->emitter_report.points_after,
                            frame->emitter_report.pilot_points);
                for (const auto& e : frame->emitter_report.by_count) {
                    std::printf(" p=%d x%ld", e.first, e.second);
                }
                std::printf("\n");
            }
            if (!bound) {
                std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                            frame->cells().size(), frame->scene().numbering.entry_count, frame->seconds,
                            frame->solution().rounds, frame->solution().last_change);
            }
        } else {
            // Path tracing by the cells: the assembly (the entries the cells are bound to) and the binding the
            // frame does (a cell with a region and no ray part, or that gives the field part only, has the
            // framework's table ray part on its entries); no builder runs: nothing is made to be thrown away.
            say_begin("e = 0: assembly and binding (no builder, no solve)");
            assembled = std::make_unique<AssembledScene>(assemble(cells, hm, TABLE_S, table_c));
            for (std::size_t c = 0; c < cells.size(); ++c) {
                UnifiedCell& cell = cells[c];
                if (cell.geometry.has_region() &&
                    (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                    cell.rays = rays_from_field(cell, assembled->cell_entries[c]);
                }
            }
            std::vector<const UnifiedCell*> pointers;
            for (const UnifiedCell& c : cells) {
                pointers.push_back(&c);
            }
            bare_carrier = std::make_unique<Carrier>(pointers);
            empty_solution.u.assign(static_cast<std::size_t>(assembled->numbering.unknown_count), Colour{});
            empty_solution.xu = empty_solution.u;
            empty_solution.in_field = empty_solution.u;
            empty_solution.products.resize(cells.size());
            std::printf("e = 0, read=lines: the lamp side, the builder and the solve are not run (%.1f s)\n",
                        seconds_since(t0));
        }
        rf.solved = solved;
        rf.lookup = lookup;
        rf.events = events;
        rf.steps = steps;
        rf.stream = stream;
        rf.effective = effective;
        rf.frame_seconds = seconds_since(t0);
    }

    // The read's inputs on the frame: the solved field, the lamps' maps and the carriers of the sources, and the
    // reader's patch split and edge handling from the keys. `print` lists the lamps' maps.
    inline ReadInputs make_read_inputs(const ReadFrame& rf, const ReadKeys& rk, bool print) {
        ReadInputs inputs;
        const bool solved = rf.solved;
        inputs.scene = solved ? &rf.frame->scene() : rf.assembled.get();
        inputs.edge = rk.key("edge") != 0;
        inputs.patch_split = static_cast<int>(rk.key("patch"));
        inputs.solution = solved ? &rf.frame->solution() : &rf.empty_solution;
        if (solved && rf.frame->products.has(product::CHANNELS)) {
            inputs.channels = &rf.frame->products.get<Channels>(product::CHANNELS);
        }
        if (solved && rk.word("reader") == "flight" && rk.real("eshare") == 0 &&
            rf.frame->products.has(product::KEPT_RELATION)) {
            inputs.flight_relation = &rf.frame->products.get<EntryRelation>(product::KEPT_RELATION);
        }
        if (solved && rf.frame->products.has("angular_field")) {
            inputs.angular = &rf.frame->products.get<AngularField>("angular_field");
            if (rk.word("gather") == "split" && rk.key("leaves") > 0 && rf.frame->products.has("split_projection")) {
                inputs.split = rf.frame->products.get<std::shared_ptr<const SplitProjection>>("split_projection").get();
            }
            if (rf.frame->products.has("projection")) {
                inputs.projection =
                    rf.frame->products.get<std::shared_ptr<const AngularProjection>>("projection").get();
            }
        }
        if (solved) {
            // (The read no longer looks at the sources' carriers: every source with `toward` is taken at a pushed
            // event whatever form its light enters the solve by, so ReadInputs::source_in_field is not filled.)
            if (rf.frame->products.has(product::LIGHT_MAPS)) {
                for (const LampSide::LightMap& l :
                     rf.frame->products.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS)) {
                    inputs.light_maps.push_back({l.cell, &l.map});
                    if (print) {
                        std::printf("light map of cell %d: by %s, %zu view(s) of %d x %d, %zu lattice cells kept\n",
                                    l.cell, l.map.mode == PencilMode::RASTER ? "raster" : "lines",
                                    l.map.pencil.views.size(),
                                    l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].width,
                                    l.map.pencil.views.empty() ? 0 : l.map.pencil.views[0].height,
                                    l.map.cells.empty() ? std::size_t(0)
                                                        : static_cast<std::size_t>(l.map.cells[0].width) *
                                                              static_cast<std::size_t>(l.map.cells[0].height));
                    }
                }
            }
        }
        return inputs;
    }

    inline bool report_direct_samples(const char* group, const ReadStats& stats, long count) {
        const auto tried = stats.observation_candidates;
        const auto used = stats.observation_used;
        const auto fallback = stats.observation_fallback;
        std::printf("DIRECT_%s calls=%ld ineligible=%ld rejected=%ld used=%ld fallback=%ld\n", group, count,
                    count - tried, tried - used, used, fallback);
        return used <= tried && tried <= count && used + fallback == count;
    }

    // The read's options from the keys on the frame's resolved walk counts and stream.
    inline ReadOptions make_read_options(const ReadFrame& rf, const ReadKeys& rk) {
        const std::string arrival = rk.word("arrival");
        const int recon_value = static_cast<int>(rk.key("recon"));
        ReadOptions options;
        const std::string reader = rk.word("reader");
        options.strategy = reader == "flight"   ? ReadStrategy::FLIGHT
                           : reader == "field"  ? ReadStrategy::FIELD
                           : reader == "hybrid" ? ReadStrategy::HYBRID
                                                : ReadStrategy::RAY;
        options.flight_lines = rk.key("chart") == 1;
        options.chart_read = rk.key("chart") != 0;
        options.spatial = rk.key("spatial") != 0;
        options.e = static_cast<Real>(rk.real("e"));
        options.g = static_cast<int>(rk.key("g"));
        options.g_direct = static_cast<int>(rk.key("gd"));
        options.g_direct_surface = static_cast<int>(rk.key("gs"));
        options.sky_draws = static_cast<int>(rk.key("skyn"));
        options.push = static_cast<int>(rk.key("push"));
        const std::string gather = rk.word("gather");
        options.gather = gather == "split"     ? GatherMode::SPLIT
                         : gather == "shared"  ? GatherMode::SHARED
                         : gather == "angular" ? GatherMode::ANGULAR
                         : gather == "raster"  ? GatherMode::RASTER
                         : gather == "rank"    ? GatherMode::RANK
                                               : GatherMode::LINES;
        options.shell = static_cast<int>(rk.key("shell"));
        options.spacing = static_cast<int>(rk.key("spacing"));
        options.exchange = rk.key("exchange") != 0;
        options.lobes = static_cast<int>(rk.key("lobes"));
        options.gather_k = static_cast<int>(rk.key("gk"));
        const std::string gform = rk.word("gform");
        options.gather_form = gform == "share"    ? GatherForm::SHARE
                              : gform == "levels" ? GatherForm::LEVELS
                              : gform == "lines"  ? GatherForm::LINES
                                                  : GatherForm::POINT;
        options.gather_detect = rk.word("gdetect") == "value" ? GatherDetect::VALUE : GatherDetect::MAP;
        options.gather_m = static_cast<int>(rk.key("gm"));
        direct_form_from_name(rk.word("dform"), &options.direct.form);
        options.direct.lines = static_cast<int>(rk.key("dm"));
        options.direct.queries = static_cast<int>(rk.key("dq"));
        options.gather_cells = static_cast<int>(rk.key("gr"));
        options.nodes = static_cast<int>(rk.key("nodes"));
        options.max_events = rf.events;
        options.max_read_events = static_cast<int>(rk.key("me"));
        options.max_steps = rf.steps;
        options.stream = rf.stream;
        options.arrival = arrival == "map" ? ArrivalMode::MAP : ArrivalMode::CONNECT;
        options.reconstruct = recon_value != 0;
        options.edge = recon_value == 2 ? Reconstruction::EdgeMode::HELD : Reconstruction::EdgeMode::EXTRAPOLATED;
        if (reader == "direct") {
            if (!rf.solved) {
                throw std::invalid_argument("direct needs a retained solution");
            }
            options.observation = make_observation(*rf.frame);
            if (!options.observation) {
                throw std::runtime_error("direct observation unavailable");
            }
        }
        options.skip_ray_only = false;
        return options;
    }

}  // namespace bolt::setup
