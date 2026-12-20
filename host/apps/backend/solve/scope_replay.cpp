// Opt-in scope benchmark. Bind cells once, keeping their opaque callbacks alive.
#include "../../../src/backend/frame/deposit.hpp"
#include "../../common/entry.hpp"
#ifdef BOLT_CUDA_DEPOSIT
#include <cuda_runtime_api.h>
#endif
#include "../../common/read_frame.hpp"
#include "src/solve/loop/cublas_lazy.hpp"
#include "../../../src/backend/read/read2.hpp"
#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/core/snapshot.hpp"
#include "bolt/io/npy.hpp"
#include "snapshot_inputs.hpp"
#include <filesystem>
#include <future>
#include <omp.h>
#include <optional>
#ifdef BOLT_CUDA_DEPOSIT
#include "bolt/backend/solve/cuda_solver.hpp"
#include "correction_probe.hpp"
#include "moment_binding.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"
#include "bolt/backend/solve/device_relation.hpp"
#include "bolt/unified/kept_arena.cuh"
#ifdef BOLT_HAS_KEPT_ARENA
#include "bolt/backend/lamp/scene_tables.hpp"
#endif
#include "bolt/unified/answer_export.hpp"
#include "bolt/core/solve_fast.hpp"
#endif

#ifdef BOLT_EXPORT_BCU
#include "tree_hook.hpp"  // the container writer of bolt_cuda (export/)
#endif

using namespace bolt;
using namespace bolt::setup;
using Clock = std::chrono::steady_clock;

static long long stamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

#ifdef BOLT_CUDA_DEPOSIT
static int mixed_apply_fixture() {
    AssembledScene scene;
    auto& num = scene.numbering;
    num.entry_count = 4;
    num.unknown_count = 7;
    num.in_global = {{1, 0}};
    num.out_global = {{3, 2}};
    num.private_first = {{4}};
    Transport transport;
    transport.H.start.resize(num.entry_count + 1);

    const SetId in{SetKind::IN}, out{SetKind::OUT}, local{SetKind::PRIVATE};
    const Colour a{0.25f, 0.5f, 0.125f}, b{0.5f, 0.125f, 0.25f}, c{0.125f, 0.25f, 0.5f};
    FieldPart part;
    part.sets = {{"fixture", 3}};
    part.blocks = {
        {in, local, Arrival::MIXED, DenseBlock{{{{0, 1, 1}, {1, 0}, {a, b, c, a, b, c}}}}},
        {local, out, Arrival::MIXED,
         LowRankBlock{{{{1, 0}, {2, 0, 1}, 1, {a, c}, {b, a, c}}}, {{{1}, {0, 1}, {b, c}}}}},
        {in, out, Arrival::MIXED, DenseBlock{{{{1}, {0, 1}, {a, c}}}}},
        {in, out, Arrival::KEPT, DenseBlock{{{{1}, {0}, {b}}}}},
    };
    auto relation =
        make_relation(num.entry_count, num.unknown_count, {{0, 5, a}}, std::vector<Colour>(num.unknown_count),
                      std::vector<Colour>(num.unknown_count), {1}, {});
    relation.exit_scale = {1.f, 1.f, 0.5f, 0.25f};
    const std::vector<Colour> x{{1, 2, 3}, {2, 1, 4}, {3, 4, 1}, {4, 1, 2}, {1, 3, 2}, {2, 4, 1}, {3, 2, 4}};
    double maximum = 0;
    for (bool sparse : {false, true}) {
        if (sparse)
            part.blocks.push_back({in, out, Arrival::MIXED, SparseBlock{{1, 0}, {1, 0}, {b, c}, {}}});
        Operators ops;
        ops.parts = {std::make_shared<FieldPart>(part)};
        auto context = gpu::make_context();
        gpu::stream_operators(*context, ops, scene, &relation, [&]() -> const Transport& { return transport; }, true);
        std::vector<Colour> actual(x.size());
        gpu::bound_solver(*context).apply(reinterpret_cast<const float*>(x.data()),
                                          reinterpret_cast<float*>(actual.data()), true, nullptr);
        const auto expected = apply(ops, scene, x, FORMAT_ALL, &relation);
        for (size_t i = 0; i < x.size(); ++i) {
            const auto error = actual[i] - expected[i];
            if (!std::isfinite(error.x) || !std::isfinite(error.y) || !std::isfinite(error.z))
                throw std::runtime_error("mixed apply fixture produced nonfinite output");
            maximum =
                std::max({maximum, double(std::fabs(error.x)), double(std::fabs(error.y)), double(std::fabs(error.z))});
        }
    }
    std::printf("MIXED_APPLY_FIXTURE cases=2 rgb_values=%zu max_abs=%.9g\n", 6 * x.size(), maximum);
    return maximum <= 2e-6 ? 0 : 1;
}

// The picture's CPU consumers read both host orientations; the scope's consumers read the device view.
static void download_picture_relation(EntryRelation& r) {
    const auto start = stamp();
    if (auto send = std::move(r.publish_auxiliary)) {
        r.publish_auxiliary = nullptr;
        send(r);
    }
    size_t bytes = 0;
    auto fill = [&](const auto& handle, bool target, auto& indices, auto& weights) {
        if (!handle || !handle->nnz || !indices.empty())
            return;
        const auto view = target ? handle->by_target : handle->by_source;
        if (!handle->download || !view.index || !view.rgb)
            throw std::logic_error("missing picture CSR");
        indices.resize(handle->nnz);
        weights.resize(handle->nnz);
        handle->download(view, handle->nnz, indices.data(), reinterpret_cast<float*>(weights.data()));
        bytes += indices.size() * (sizeof(int) + sizeof(Colour));
    };
    fill(r.device_g, false, r.row_out, r.row_weight);
    fill(r.device_g, true, r.col_in, r.col_weight);
    fill(r.device_crossings, false, r.cross_entry, r.cross_weight);
    fill(r.device_incidents, true, r.inc_in, r.inc_weight);
    std::printf("PICTURE_RELATION_DOWNLOAD bytes=%zu ms=%.3f\n", bytes, (stamp() - start) / 1e6);
}
#endif

// The wall clock at a place of the program (seconds since the epoch), so that a run's stages can be laid end to end against its wall (tools/e2e_stages.py).
static void clock_mark(const char* what) {
    std::printf("SCOPE_CLOCK %s %.4f\n", what,
                std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
    std::fflush(stdout);
}

// BOLT_E2E_FRAMES=N: the process renders the frame N times (the camera turned a few degrees each time, read_frame.hpp), nothing kept from one frame to the next but
// what the process holds (the context, the modules, the pools): a frame ends where the single frame would leave the process (the exporter's _Exit), here by an
// exception that ends the frame's scope and releases what it held; the last frame leaves as before.
struct FrameDone {};
static int e2e_frame = 0, e2e_frames = 1;
namespace std {
    [[noreturn]] inline void e2e_frame_exit(int code) {
        std::printf("FRAME_END %d %.4f\n", e2e_frame,
                    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        std::fflush(nullptr);
        if (e2e_frame + 1 < e2e_frames)
            throw FrameDone{};
        ::_Exit(code);
    }
}  // namespace std
#define _Exit e2e_frame_exit

static int frame_program(int argc, char** argv) {
    clock_mark("main");
#ifdef BOLT_CUDA_DEPOSIT
    if (argc == 2 && std::string(argv[1]) == "--mixed-apply-fixture")
        return mixed_apply_fixture();
#endif
#ifdef BOLT_SCOPE_SOURCE_ID
    if (argc == 2 && std::string(argv[1]) == "--source-id") {
        std::puts(BOLT_SCOPE_SOURCE_ID);
        return 0;
    }
#endif
#ifdef BOLT_SCOPE_REVISION
    std::printf("SCOPE_BUILD revision=%s", BOLT_SCOPE_REVISION);
    for (const char* key :
         {"BOLT_SCOPE_FIXED", "BOLT_SCOPE_FIELD", "BOLT_GPU_CHANNELS", "BOLT_CHANNELS_CUSTOM_SCAN", "BOLT_KEPT4_CACHE",
          "BOLT_KEPT4_DEVICE_G", "BOLT_FIELD_MOMENTS", "BOLT_FIELD_WARM", "BOLT_FIELD_FIXED_LAMP",
          "BOLT_FIELD_CACHE_REJECTION", "BOLT_GPU_RAW_CSR", "BOLT_GPU_FINE_ROUNDS", "BOLT_GPU_CORRECTION_ROUNDS"}) {
        if (const auto* value = std::getenv(key))
            std::printf(" %s=%s", key, value);
    }
    std::printf("\n");
    std::fflush(stdout);
#endif
    if (argc == 6 && std::string(argv[1]) == "--snapshot-key") {
        // What the snapshot store's results depend on (tools/scope.py --snapshot hashes it into the directory's
        // name): the producers' sources and flags, the settings they read as set now, the threads and the frame.
        std::printf("format=%u\nsources=%s files=%d\nthreads=%d\nframe=%s %s %s %s\n", snapshot::FORMAT,
                    BOLT_SNAPSHOT_SOURCES, BOLT_SNAPSHOT_SOURCE_COUNT, omp_get_max_threads(), argv[2], argv[3], argv[4],
                    argv[5]);
        for (const char* name : BOLT_SNAPSHOT_SETTINGS) {
            if (const char* value = std::getenv(name))
                std::printf("setting %s=%s\n", name, value);
        }
        return 0;
    }
    constexpr auto revision = "fbd8b618a5fc4196481a90311d9803883e29b737";
    if (argc == 2 && std::string(argv[1]) == "--revision") {
        std::puts(revision);
        return 0;
    }
    if (argc == 6 && std::string(argv[1]) == "--ppm") {
        const int w = std::stoi(argv[2]), h = std::stoi(argv[3]);
        const auto rgb = read_npy_f8(argv[4]);
        if (rgb.size() != size_t(w) * h * 3)
            throw std::runtime_error("reference size");
        write_picture(argv[5], w, h, rgb);
        return 0;
    }
    std::puts("SCOPE_BUILD commit=fbd8b618a5fc4196481a90311d9803883e29b737");
    if (argc < 7)
        throw std::invalid_argument("scope_replay SCENE W H MODE PASSES OUTDIR_OR_DASH [key=value ...]");
    const std::string mode = argv[4], out = argv[6];
    const int passes = std::stoi(argv[5]);
    if (passes < 1 || (mode != "standard" && mode != "compressed"))
        throw std::invalid_argument("bad mode or passes");
    std::printf("SCOPE_VARIANT revision=%s", revision);
    for (const char* name :
         {"BOLT_GPU_FAST",          "BOLT_SCOPE_FIXED",     "BOLT_SCOPE_FIELD",     "BOLT_GPU_SOLVE_EXACT",
          "BOLT_GPU_RAW_CSR",       "BOLT_GPU_FINE_ROUNDS", "BOLT_FIELD_WARM",      "BOLT_GPU_CORRECTION_ROUNDS",
          "BOLT_FIELD_FIXED_LAMP",  "BOLT_FIELD_MOMENTS",   "BOLT_FIELD_PROBE",     "BOLT_GPU_STAGE_H",
          "BOLT_DEVICE_MOMENTS",    "BOLT_MOMENTS_EARLY",   "BOLT_CORRECTION_FUSE", "BOLT_CORRECTION_FULL",
          "BOLT_CORRECTION_STREAM", "BOLT_CORRECTION_PACK", "BOLT_GPU_ROUND_PACK",  "BOLT_CORRECTION_TRACE"}) {
        const char* value = std::getenv(name);
        std::printf(" %s=%s", name, value ? value : "default");
    }
    std::puts("");
    std::fflush(stdout);
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
    // BOLT_PREPARE: the start-up of the device that needs no scene (the context with every module loaded, the constant state of the sweep) on a thread of its
    // own, beside the front end's host work that follows; the scope then takes nothing of it from the driver.
    // BOLT_PREPARE_AT: first (the program's first line, the default), device (when the front end's device start and table pipeline are made) or shared (when
    // the front end has made the cells): the order of the card's start, which the front end's first launch waits for.
    std::future<float> device_ready;
    long long prepare_start = stamp();
    const bool prepare_wanted = SolveStageTimes::enabled("BOLT_PREPARE");
    const char* prepare_at_env = std::getenv("BOLT_PREPARE_AT");
    const std::string prepare_at = prepare_at_env ? prepare_at_env : "first";
    const auto start_prepare = [&] {
        if (device_ready.valid())
            return;
        prepare_start = stamp();
        device_ready = std::async(std::launch::async, [] {
            const auto begin = stamp();
            resident::prepare_device(cuda::moment_device());
            const float took = float((stamp() - begin) / 1e6);
            lazy_blas::preload();   // cuBLAS (the solver's correction) is loaded here, beside the front end, not by the loader before main (74 ms of the process's start)
            return took;
        });
    };
    if (prepare_wanted && e2e_frame == 0) {
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
        if (prepare_at == "device")
            device_front_started_hook = start_prepare;
        else if (prepare_at == "shared")
            after_shared_stages_hook() = start_prepare;
        else
            start_prepare();
    }
#endif
    // The keys of read_scene that follow (kind=formula front=device formula=device, ...): the frame is made as read_scene makes it.
    std::map<std::string, std::string> given{{"solve", mode}};
    for (int k = 7; k < argc; ++k) {
        const std::string word = argv[k];
        const auto eq = word.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::invalid_argument("scope_replay: an argument after OUTDIR is key=value: " + word);
        given[word.substr(0, eq)] = word.substr(eq + 1);
    }
    const auto keys = make_read_keys(given);
    ReadFrame rf;
    BoundSetup setup;
    clock_mark("frame_begin");
    build_read_frame(rf, argv[1], std::stoi(argv[2]), std::stoi(argv[3]), keys, false, false, nullptr, &setup);
    if (snapshot::mode() != snapshot::Mode::OFF)
        std::printf("SNAPSHOT_STORE %s\n", snapshot::summary().c_str());
    auto& frame = *rf.frame;
    const auto& counts = setup.counts;
    const auto& cells = frame.cells();
    auto& p = frame.products;
    std::vector<char> chosen(cells.size());
    for (size_t i = 0; i < cells.size(); ++i)
        chosen[i] = cells[i].geometry.has_region() && cells[i].declaration.gives != Gives::FIELD_ONLY &&
                    cells[i].rays.present();
    p.make(product::KEPT_CELLS, std::move(chosen), "scope");
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
    // BOLT_PREPARE_EARLY: what of the scene's tables depends on the cells alone, on a thread of its own beside the stages that follow (resident::SceneEarly).
    std::shared_ptr<resident::SceneEarly> scene_early;
    if (SolveStageTimes::enabled("BOLT_PREPARE_EARLY") && SolveStageTimes::enabled("BOLT_KEPT_SWEEP"))
        scene_early = resident::prepare_scene_early(frame.carrier(), frame.scene(), cuda::moment_device());
#endif
    clock_mark("frame_end");
    StageContext ctx{cells, frame.scene(), frame.operators(), frame.carrier(), p};
    for (const auto& stage : setup.stages) {
        if (stage.when != When::BEFORE_LOOP || (stage.name == "read maps" && out == "-"))
            continue;
        StageCost cost;
        const auto stage_start = std::chrono::steady_clock::now();
        stage.run(ctx, cost);
        std::printf("SCOPE_BEFORE stage=%s ms=%.1f\n", stage.name.c_str(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count());
    }
    clock_mark("stages_end");
    const auto base = p;  // Products keep shared ownership of the same bound objects.
    const auto kept = kept_relation_stage(frame_kept_counts(counts));
    const auto& source = p.get<std::vector<Colour>>(product::S);
    const auto& laid = p.get<std::vector<Colour>>(product::LAID_IN);
    // Only valid while this process owns the same immutable bound scene and lamp.
    const bool fixed = SolveStageTimes::enabled("BOLT_SCOPE_FIXED");
    // Re-enter the stage cache so that the owner validates the binding.
    // The solver reads the same allocation and never owns a second copy of G.
    const bool retained = fixed && SolveStageTimes::enabled("BOLT_KEPT4_CACHE");
    std::weak_ptr<const void> retained_relation;
    std::shared_ptr<SolveCache> cache;
    std::shared_ptr<DepositPlan> prepared;
    std::vector<Colour> first;
    const bool resident = SolveStageTimes::enabled("BOLT_SCOPE_FIELD");
#ifdef BOLT_CUDA_DEPOSIT
    std::shared_ptr<gpu::Context> binding;
    bool rejected_on_binding = false;
    const bool device_only = resident && SolveStageTimes::enabled("BOLT_FIELD_DEVICE_ONLY");
    if (device_only &&
        (!SolveStageTimes::enabled("BOLT_GPU_RAW_CSR") || !SolveStageTimes::enabled("BOLT_KEPT4_DEVICE_G") ||
         SolveStageTimes::enabled("BOLT_KEPT4_EARLY_MIRROR") || std::getenv("BOLT_GPU_DUMP")))
        throw std::invalid_argument("device-only G needs raw CSR, device publication, no early mirror and no dump");
    std::shared_ptr<resident::WavePool> wave_pool;
#ifdef BOLT_HAS_KEPT_ARENA
    const bool stream_answers =
        SolveStageTimes::enabled("BOLT_KEPT_SWEEP") && SolveStageTimes::enabled("BOLT_KEPT_EXPORT_STREAM");
    const bool full_arena = SolveStageTimes::enabled("BOLT_KEPT_SWEEP") && SolveStageTimes::enabled("BOLT_KEPT_ARENA2");
    std::shared_ptr<KeptArena> sweep_arena;
    std::future<std::shared_ptr<KeptArena>> pending_arena;
#endif
    const bool skip_deposit = resident && std::getenv("BOLT_GPU_CORRECTION_ROUNDS") &&
                              std::string(std::getenv("BOLT_GPU_CORRECTION_ROUNDS")) == "0";
    if (resident &&
        (!fixed || !gpu::stream_upload_enabled() || solve_fast("BOLT_GPU_SOLVE_EXACT") || gpu::check_against_cpu()))
        throw std::invalid_argument("resident field requires fixed scene and reordered streamed GPU operators");
#else
    if (resident)
        throw std::invalid_argument("resident field requires CUDA");
#endif
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
    device_front_started_hook = nullptr;
    after_shared_stages_hook() = nullptr;
    if (prepare_wanted && e2e_frame == 0)
        start_prepare();
    if (device_ready.valid()) {
        const auto waited = stamp();
        const float took = device_ready.get();
        std::printf("PREPARE took_ms=%.1f started_ms_before=%.1f waited_ms=%.3f\n", took, (waited - prepare_start) / 1e6,
                    (stamp() - waited) / 1e6);
    }
#endif
    for (int pass = 0; pass < passes; ++pass) {
        const bool reuse = fixed && pass > 0;
        if (!reuse) {
            cache.reset();
            prepared.reset();
            p = base;
        }
        std::vector<std::shared_ptr<void>> guards;
        if (!resident)
            for (const auto& cell : cells)
                for (const auto& [name, item] : cell.callbacks.items)
                    if (item.isolate_solve_cache)
                        guards.push_back(item.isolate_solve_cache());
        StageCost work, correction;
        clock_mark("tables_begin");
#ifdef BOLT_CUDA_DEPOSIT
        // the card's memory given back by threads of their own (container runs: BOLT_EXPORT_BCU); a std::async future waits when it is destroyed, these live to the process's _Exit
        std::future<void> tables_released, relation_released;
        const bool give_card = std::getenv("BOLT_EXPORT_BCU") != nullptr && out != "-";
        // The memory is given back only where the project's 8 GB need it: what the frame holds now and what the read asks after it (at most 4.5 GB at 1920 x 1080, its preset's
        // largest) must not pass the limit; where they do not, nothing is freed or trimmed in the frame (every cudaMemPoolTrimTo and cudaMemPoolDestroy waits for the driver).
        bool give_now = false;
        const auto card_needs_room = [] {
            std::size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
                return true;
            constexpr std::size_t limit = std::size_t{8} << 30, read_asks = std::size_t{4608} << 20;
            return (total_bytes - free_bytes) + read_asks > limit;
        };
#endif
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
        std::shared_ptr<resident::SceneTables> scene_tables;
        std::shared_ptr<gpu::Context> wire_context;
        std::shared_ptr<SceneImage> image;
        if (!reuse && !binding && device_only && !full_arena && SolveStageTimes::enabled("BOLT_KEPT_SCENE") &&
            SolveStageTimes::enabled("BOLT_GPU_CHANNELS") && SolveStageTimes::enabled("BOLT_KEPT4_PROJECT")) {
            if (SolveStageTimes::enabled("BOLT_OPERATOR_WIRE")) {
                image = std::make_shared<SceneImage>();
                wire_context = gpu::make_context();
                gpu::prepare_operators(*wire_context, *image, frame.operators(), frame.scene(),
                                       p.get<std::vector<char>>(product::KEPT_CELLS));
                p.get<Channels>(product::CHANNELS).prepare_device(image.get());
                if (counts.order && !skip_deposit && SolveStageTimes::enabled("BOLT_DEPOSIT_WIRE") &&
                    stage_options::enabled("BOLT_GPU_DEPOSIT") && !frame.scene().table.M.empty()) {
                    prepared = reserve_deposit(frame.scene(), *image);
                    image->after_roots = [prepared](CUstream_st* stream) { deposit::submit(*prepared, stream); };
                }
            }
            scene_tables = resident::prepare(frame.carrier(), frame.scene(), frame.operators(),
                                             p.get<std::vector<char>>(product::KEPT_CELLS), frame_kept_counts(counts),
                                             cuda::moment_device(), image, std::move(scene_early));
            if (!scene_tables)
                prepared.reset();
        }
#endif
        clock_mark("tables_end");
#ifdef BOLT_CUDA_DEPOSIT
        const std::string layout_mode = std::getenv("BOLT_MOMENT_LAYOUT") ? std::getenv("BOLT_MOMENT_LAYOUT") : "stock";
        std::optional<cuda::MomentPlan> prepared_moments;
        long long prep_ns = 0, producer_start = 0, packed_at = 0, ready_at = 0, consume_at = 0;
        const bool bind_moments =
            resident && !reuse && !skip_deposit && counts.order && SolveStageTimes::enabled("BOLT_FIELD_MOMENTS");
        std::future<std::shared_ptr<cuda::StagedMoments>> staged_moments;
        const bool device = bind_moments && SolveStageTimes::enabled("BOLT_DEVICE_MOMENTS");
        if (device && layout_mode == "d2") {
            const auto start = stamp();
            prepared_moments.emplace(detail::MomentBinding::parallel<true>(
                cells, frame.scene().numbering, p.get<std::vector<char>>(product::KEPT_CELLS)));
            prep_ns = stamp() - start;
        }
#endif
        clock_mark("scope_begin");
        std::printf("SCOPE_BEGIN pass=%d\n", pass);
        const auto a = stamp();
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
        if (scene_tables && image)
            image->start_clock();
        auto* image_ready = scene_tables && !image ? resident::submit(*scene_tables) : nullptr;
#endif
#ifdef BOLT_CUDA_DEPOSIT
        bool staged_h = false;
        const bool fresh_binding = resident && !binding;
        // BOLT_STAGE_AFTER_SETUP: B and H go up once kept's tables are on the device.
        const bool stage_later = fresh_binding && SolveStageTimes::enabled("BOLT_STAGE_AFTER_SETUP");
        if (fresh_binding) {
#ifdef BOLT_HAS_KEPT_ARENA
            if (scene_tables && wire_context)
                binding = std::move(wire_context);
            else
#endif
                binding = gpu::make_context();
#ifdef BOLT_HAS_KEPT_ARENA
            if (!scene_tables && (stream_answers || full_arena))
                pending_arena = std::async(std::launch::async, make_kept_arena, cuda::moment_device(),
                                           frame.scene().numbering.unknown_count);
#endif
            if (!stage_later)
                gpu::stage_b(*binding, frame.operators(), frame.scene(), p.get<std::vector<char>>(product::KEPT_CELLS));
        }
#endif
        std::optional<Channels> channels;
        if (!reuse) {
#ifdef BOLT_CUDA_KEPT
            if (SolveStageTimes::enabled("BOLT_GPU_CHANNELS")) {
                std::function<void()> submit;
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
                if (image && scene_tables)
                    submit = [&] { image_ready = resident::submit(*scene_tables); };
#endif
                p.get<Channels>(product::CHANNELS)
                    .build_device(SolveStageTimes::enabled("BOLT_CHANNELS_CUSTOM_SCAN"), submit);
            } else
#endif
                channels.emplace(frame.carrier(), frame.scene());
        }
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
        if (pending_arena.valid())
            sweep_arena = pending_arena.get();
        if (scene_tables) {
            // The pass starts on a thread of its own now and takes the caller's choice of who consumes the relation as it is at this moment.
            const bool saved_accept = accept_device_relation;
            accept_device_relation = device_only;
            resident::start_pilot(*scene_tables, frame.carrier(), p.get<Channels>(product::CHANNELS), image_ready);
            accept_device_relation = saved_accept;
        }
#endif
        const auto b = stamp();
        if (channels)
            p.get<Channels>(product::CHANNELS) = std::move(*channels);
        const auto c = stamp();
#ifdef BOLT_CUDA_DEPOSIT
        std::future<cuda::MomentPlan> moments;
        const bool early = device || (bind_moments && SolveStageTimes::enabled("BOLT_MOMENTS_EARLY"));
        const auto selected = early ? p.get<std::vector<char>>(product::KEPT_CELLS) : std::vector<char>{};
        if (device)
            staged_moments = std::async(std::launch::async, [&, selected, ordinal = cuda::moment_device()] {
                producer_start = stamp();
                std::optional<cuda::MomentPlan> local_plan;
                if (!prepared_moments)
                    local_plan.emplace(
                        layout_mode == "parallel"
                            ? detail::MomentBinding::parallel<false>(cells, frame.scene().numbering, selected)
                            : detail::MomentBinding::build(cells, frame.scene().numbering, selected, true));
                packed_at = stamp();
                auto staged = cuda::stage_moments(prepared_moments ? *prepared_moments : *local_plan, ordinal);
                ready_at = stamp();
                return staged;
            });
        else if (early)
            moments = std::async(std::launch::async, [&cells, &frame, selected] {
                return detail::MomentBinding::build(cells, frame.scene().numbering, selected);
            });
        auto pending = stage_deposit(frame.scene(), (reuse || skip_deposit || prepared) ? 0 : counts.order);
        // H waits for nothing in the scope before the operators: stage it beside kept, after channels.
        if (stage_later)
            after_kept_setup = [&] {
                gpu::stage_b(*binding, frame.operators(), frame.scene(), p.get<std::vector<char>>(product::KEPT_CELLS));
                staged_h = gpu::stage_h(*binding, frame.scene());
            };
        else if (fresh_binding)
            staged_h = gpu::stage_h(*binding, frame.scene());
#endif
        if (reuse && retained)
            p = base;
        const auto kept_start = stamp();
        if (!reuse || retained) {
#ifdef BOLT_CUDA_DEPOSIT
            // BOLT_FIELD_DEVICE_ONLY: the kept relation publishes G on the device only.
            struct Restore {
                bool saved = accept_device_relation;
                TargetReady target = std::move(on_target_ready);
                std::shared_ptr<resident::WavePool>* pool = resident::bound_wave_pool;
                ~Restore() {
                    accept_device_relation = saved;
                    on_target_ready = std::move(target);
                    resident::bound_wave_pool = pool;
                }
            } restore;
            if (device_only) {
                accept_device_relation = true;
                resident::bound_wave_pool = &wave_pool;
                if (fresh_binding && SolveStageTimes::enabled("BOLT_GPU_STAGE_B")) {
                    on_target_ready = [&](std::shared_ptr<const DeviceRelation> g, const std::vector<char>& by_lines) {
                        if (staged_h)
                            gpu::stage_target(*binding, std::move(g), by_lines);
                    };
                }
            }
#endif
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
            resident::SceneScope scene_scope(scene_tables.get());
            KeptArenaScope arena_scope(scene_tables ? resident::workspace(*scene_tables)
                                       : full_arena ? sweep_arena
                                                    : nullptr);
            answer_detail::AnswerBinding answer_scope(stream_answers ? sweep_arena : nullptr);
#endif
            kept.run(ctx, work);
        }
        if (after_kept_setup) {
            // The kept stage did not walk (a cached relation): stage now.
            auto then = std::move(after_kept_setup);
            after_kept_setup = nullptr;
            then();
        }
        const auto kept_end = stamp();
        if (retained) {
            const auto current = p.identity(product::KEPT_RELATION);
            if (reuse && (retained_relation.owner_before(current) || current.owner_before(retained_relation)))
                throw std::runtime_error("fixed replay changed its bound relation");
            retained_relation = current;
        }
        const auto d = stamp();
        auto& relation = p.get<EntryRelation>(product::KEPT_RELATION);
        auto options = counts.solve;
        if (!cache)
            cache = make_solve_cache();
        options.cache = cache;
        std::vector<Colour> emission;
        std::vector<char> local;
        FieldSolution solution;
        SolveStageTimes timing;
        long long e, f;
        int rounds;
#ifdef BOLT_CUDA_DEPOSIT
        if (resident) {
            if (!reuse) {
                if (SolveStageTimes::enabled("BOLT_KEPT4_DEVICE_G") &&
                    (!relation.device_g || !SolveStageTimes::enabled("BOLT_GPU_RAW_CSR")))
                    throw std::runtime_error("resident G requires device publication and raw CSR");
                if (device_only && (!relation.device_g || !relation.col_in.empty() || !relation.row_out.empty()))
                    throw std::logic_error("expected a device-only G publication");
                std::printf("SCOPE_BIND device_g=%d device_only=%d nnz=%zu\n", int(bool(relation.device_g)),
                            int(device_only),
                            relation.device_g ? size_t(relation.device_g->nnz)
                                              : size_t(relation.col_start.empty() ? 0 : relation.col_start.back()));
                std::future<Transport> h;
                if (!staged_h)
                    h = std::async(std::launch::async,
                                   [&] { return make_transport(frame.scene(), frame.operators().mode, true); });
                std::optional<Transport> transport;
                gpu::stream_operators(
                    *binding, frame.operators(), frame.scene(), &relation,
                    [&]() -> const Transport& {
                        if (staged_h)
                            throw std::logic_error("unexpected CPU H");
                        if (!transport)
                            transport.emplace(h.get());
                        return *transport;
                    },
                    true);
            }
            const auto uploaded = stamp();
            if (pending.valid())
                prepared = pending.get();
            const auto joined = stamp();
            const auto budget = [&](const char* key, int fallback) {
                const char* value = std::getenv(key);
                const int steps = value ? std::stoi(value) : fallback;
                if (steps < 0 || steps > options.max_rounds)
                    throw std::invalid_argument("invalid field budget");
                return steps;
            };
            const int warm = reuse ? budget("BOLT_FIELD_WARM", 0) : 0;
            rounds = warm ? warm : budget("BOLT_GPU_FINE_ROUNDS", 24);
            const bool cached_rejection = reuse && rejected_on_binding &&
                                          SolveStageTimes::enabled("BOLT_FIELD_FIXED_LAMP") &&
                                          SolveStageTimes::enabled("BOLT_FIELD_CACHE_REJECTION");
            const int extra = counts.order && !cached_rejection ? budget("BOLT_GPU_CORRECTION_ROUNDS", 4) : 0;
            if (extra && !prepared)
                throw std::runtime_error("resident correction needs a deposit plan");
            auto& solver = gpu::bound_solver(*binding);
            if (source.size() != size_t(solver.unknowns()) || laid.size() != source.size())
                throw std::runtime_error("resident sources need full RGB arrays");
            if (device) {
                const auto start = stamp();
                if (selected != relation.by_lines)
                    throw std::logic_error("staged moment selection mismatch");
                consume_at = stamp();
                auto staged = staged_moments.get();
                solver.bind_moments(*staged);
                std::printf("FIELD_BIND device=1 wait_ms=%.3f\n", (stamp() - start) / 1e6);
            } else if (bind_moments) {
                const auto start = stamp();
                if (early && selected != relation.by_lines)
                    throw std::logic_error("moment selection mismatch");
                const auto& num = frame.scene().numbering;
                auto plan = early ? moments.get() : detail::MomentBinding::build(cells, num, relation.by_lines);
                for (size_t i = 0; i < cells.size(); ++i)
                    if (relation.chosen(i))
                        for (int j : num.out_global[i])
                            plan.scale[j] = relation.scale_of(j);
                const auto ready = stamp();
                solver.bind_moments(plan);
                std::printf("FIELD_BIND early=%d wait_ms=%.3f upload_ms=%.3f\n", int(early), (ready - start) / 1e6,
                            (stamp() - ready) / 1e6);
            }
            const bool cached = reuse && SolveStageTimes::enabled("BOLT_FIELD_FIXED_LAMP");
            CUevent_st *first_application = nullptr, *first_rhs = nullptr;
#ifdef BOLT_HAS_KEPT_ARENA
            if (scene_tables && image) {
                first_application = image->first_application;
                first_rhs = image->first_rhs;
            }
#endif
            // BOLT_FIELD_STOP: the CPU's stopping rule and order of corrections in place of the fixed counts.
            if (SolveStageTimes::enabled("BOLT_FIELD_STOP"))
                solver.set_faithful(numerics().solve_stop, options.max_rounds, counts.order);
            const auto solve_start = stamp();
            const resident::LoopLayout* layout = nullptr;
#ifdef BOLT_HAS_KEPT_ARENA
            if (scene_tables && !reuse)
                layout = resident::loop_layout(*scene_tables);
            if (layout)
                rounds = resident::colour_sweeps;
#endif
            const auto correction_ms = solver.field(
                cached ? nullptr : reinterpret_cast<const float*>(source.data()),
                cached ? nullptr : reinterpret_cast<const float*>(laid.data()), rounds, extra, warm != 0,
                [&](const void* field, void* stream, int entries) {
                    return deposit::apply_device(*prepared, field, stream, entries);
                },
                frame.scene().numbering.side_of, layout, first_application, first_rhs);
            f = stamp();
#ifdef BOLT_HAS_KEPT_ARENA
            if (scene_tables && image)
                image->report_clock();
            // The kept relation is made and the field solved: the scene's tables and the kept pool are not read again (the colour loop's layout was read by the field).
            if (give_card && pass + 1 == passes && (give_now = card_needs_room())) {
                tables_released = std::async(std::launch::async, [t = std::move(scene_tables), im = std::move(image), wc = std::move(wire_context),
                                                                  sa = std::move(sweep_arena)]() mutable {
                    t.reset();
                    im.reset();
                    wc.reset();
                    sa.reset();
                });
            }
#endif
            if (device)
                std::printf(
                    "FIELD_BRANCH layout=%s prep_ms=%.3f scope_ms=%.3f prep_scope_ms=%.3f "
                    "A_start_ms=%.3f A_end_ms=%.3f A_ms=%.3f B_launch_ms=%.3f B_packed_ms=%.3f "
                    "B_ready_ms=%.3f B_ms=%.3f B_after_channels_ms=%.3f join_request_ms=%.3f field_start_ms=%.3f\n",
                    layout_mode.c_str(), prep_ns / 1e6, (f - a) / 1e6, (prep_ns + f - a) / 1e6, (b - a) / 1e6,
                    (kept_end - a) / 1e6, (kept_end - b) / 1e6, (producer_start - a) / 1e6, (packed_at - a) / 1e6,
                    (ready_at - a) / 1e6, (ready_at - producer_start) / 1e6, (ready_at - b) / 1e6,
                    (consume_at - a) / 1e6, (solve_start - a) / 1e6);
            std::printf("FIELD_GLUE staged_h=%d channels_ms=%.4f setup_ms=%.4f kept_ms=%.4f owner_ms=%.4f "
                        "operator_ms=%.4f deposit_wait_ms=%.4f binding_ms=%.4f field_ms=%.4f\n",
                        int(staged_h), (b - a) / 1e6, (kept_start - c) / 1e6, (kept_end - kept_start) / 1e6,
                        (d - kept_end) / 1e6, (uploaded - d) / 1e6, (joined - uploaded) / 1e6,
                        (solve_start - joined) / 1e6, (f - solve_start) / 1e6);
            // One end synchronization. Partition the host interval using the
            // measured GPU time between the deposit and completion events.
            e = f - static_cast<long long>(correction_ms * 1e6);
            timing.calls = extra ? 1 : 0;
            solution.rounds = extra ? extra : rounds;
            std::printf("FIELD_TIMES gpu rounds=%d correction=%d warm_start=%d source_bytes=%zu\n", rounds, extra,
                        int(warm != 0), cached ? size_t(0) : source.size() * 2 * sizeof(Colour));
        } else
#endif
        {
            bind_solve_sources(frame, counts, options, emission, local);
            solution = solve(cells, frame.operators(), frame.scene(), source, laid, options, &relation);
            e = stamp();
            rounds = solution.rounds;
#ifdef BOLT_CUDA_DEPOSIT
            if (pending.valid())
                prepared = pending.get();
#endif
            if (counts.order > 0)
                solution =
                    corrected_solution(cells, frame.operators(), frame.scene(), source, laid, options, &relation,
                                       std::move(solution), counts.order, &correction,
                                       counts.retain_paths ? &frame.accepted_slopes : nullptr, &timing, prepared.get());
            f = stamp();
        }
        bolt::setup::deferred_formula_hold().reset();
        clock_mark("scope_end");
        std::printf("SCOPE_END pass=%d rounds=%d retained_rounds=%d trials=%d ns=%lld,%lld,%lld,%lld,%lld,%lld\n", pass,
                    rounds, solution.rounds, timing.calls, a, b, c, d, e, f);
        std::printf("SCOPE_DEPOSIT gpu=%d\n", int(bool(prepared)));
#if defined(BOLT_HAS_KEPT_ARENA) && defined(BOLT_CUDA_DEPOSIT)
        if (scene_tables) {
            // What the scope held on the device: the kept pool, the solver's own buffers, the card's use (all processes).
            size_t reserved = 0, used_high = 0, free_b = 0, total_b = 0;
            resident::workspace(*scene_tables)->stats(reserved, used_high);
            cudaMemGetInfo(&free_b, &total_b);
            std::printf("SCOPE_MEMORY pool_reserved_mb=%zu pool_used_high_mb=%zu solver_buffers_peak_mb=%zu card_used_mb=%zu\n",
                        reserved >> 20, used_high >> 20, cuda::Solver::peak_buffer_bytes() >> 20, (total_b - free_b) >> 20);
        }
#endif
        std::fflush(stdout);
        const long long scope_end_at = stamp();
#ifdef BOLT_CUDA_KEPT
        if (!reuse && SolveStageTimes::enabled("BOLT_GPU_CHANNELS") && SolveStageTimes::enabled("BOLT_CHANNELS_CHECK"))
            p.get<Channels>(product::CHANNELS).verify_device();
        // Diagnostic repetitions are outside all four scope intervals and
        // never replace the initially measured cold pass.
        if (pass + 1 == passes && SolveStageTimes::enabled("BOLT_GPU_CHANNELS")) {
            if (const char* count = std::getenv("BOLT_CHANNELS_REPEATS")) {
                int repeat = std::stoi(count);
                auto& current = p.get<Channels>(product::CHANNELS);
                std::vector<double> ms;
                const bool custom = SolveStageTimes::enabled("BOLT_CHANNELS_CUSTOM_SCAN");
                for (int i = 0; i < repeat; ++i) {
                    const auto start = stamp();
                    current.build_device(custom);
                    ms.push_back((stamp() - start) / 1.e6);
                }
                if (!ms.empty()) {
                    std::sort(ms.begin(), ms.end());
                    std::printf("CHANNELS_REPEAT count=%d median_ms=%.4f p05_ms=%.4f p95_ms=%.4f\n", repeat,
                                ms[repeat / 2], ms[repeat / 20], ms[19 * repeat / 20]);
                    if (SolveStageTimes::enabled("BOLT_CHANNELS_CHECK"))
                        current.verify_device();
                }
            }
        }
#endif
#ifdef BOLT_CUDA_DEPOSIT
        if (resident) {
            const auto begin = stamp();
            const bool need_host = out != "-" && pass + 1 == passes;
            auto& solver = gpu::bound_solver(*binding);
            std::printf("SCOPE_FIXED pass=%d reused=%d raw_relL2_vs_cold=%.9g\n", pass, int(reuse),
                        solver.field_drift(!pass));
            if (timing.calls)
                rejected_on_binding = solver.rejected_correction();
            std::printf("FIELD_DECISION attempted=%d rejected=%d\n", timing.calls, int(rejected_on_binding));
            if (!pass && timing.calls && SolveStageTimes::enabled("BOLT_FIELD_PROBE")) {
                const auto& num = frame.scene().numbering;
                CorrectionProbe device;
                std::vector<Colour> prior;
                auto data = [&](auto& v) {
                    v.resize(source.size());
                    return reinterpret_cast<float*>(v.data());
                };
                solver.read_trial(data(prior), data(device.source), data(device.u), data(device.xu), data(device.laid));
                device.in_field.resize(source.size());
                for (int i = 0; i < num.unknown_count; ++i) {
                    device.in_field[i] = device.xu[i] + device.laid[i];
                    if (i < num.entry_count && num.side_of[i] == SIDE_IN) {
                        device.in_field[i] = device.in_field[i] + device.u[i];
                        device.u[i] = {};
                    }
                }
                probe::CpuSolve cpu;
                for (bool supplied : {false, true}) {
                    CorrectionProbe trial;
                    auto control = counts.solve;
                    control.cache = make_solve_cache();
                    std::vector<Colour> emit;
                    std::vector<char> mask;
                    bind_solve_sources(frame, counts, control, emit, mask);
                    if (supplied)
                        control.supplied_field = &prior;
                    auto initial = solve(cells, frame.operators(), frame.scene(), source, laid, control, &relation);
                    control.supplied_field = nullptr;
                    StageCost cost;
                    corrected_solution(cells, frame.operators(), frame.scene(), source, laid, control, &relation,
                                       std::move(initial), 1, &cost, nullptr, nullptr, nullptr, &trial);
                    if (trial.source.empty())
                        throw std::runtime_error("no CPU trial");
                    probe::compare(supplied ? "same_initial" : "cpu", trial, device, num, source);
                    if (supplied) {
                        const int steps = std::getenv("BOLT_GPU_CORRECTION_ROUNDS")
                                              ? std::stoi(std::getenv("BOLT_GPU_CORRECTION_ROUNDS"))
                                              : 4;
                        probe::fine_trial(frame.operators(), frame.scene(), relation, prior, trial, steps);
                        probe::compare("same_fine", trial, device, num, source);
                    }
                }
            }
            if (need_host) {
                std::vector<Colour> raw(source.size()), adjusted;
                if (timing.calls && !rejected_on_binding)
                    adjusted.resize(source.size());
                solver.read_field(reinterpret_cast<float*>(raw.data()),
                                  adjusted.empty() ? nullptr : reinterpret_cast<float*>(adjusted.data()));
                if (device_only)
                    download_picture_relation(relation);
                bind_solve_sources(frame, counts, options, emission, local);
                options.supplied_field = &raw;
                // The hand worker's post of the solve's results reads the resident solver: it is kept alive until solve() returns
                options.resident = binding;
                options.coarse_block = COARSE_NONE;
                options.compressed = false;
                if (!adjusted.empty()) {
                    options.uncorrected_S = &source;
                    options.uncorrected_laid_in = &laid;
                }
                solution = solve(cells, frame.operators(), frame.scene(), source, adjusted.empty() ? laid : adjusted,
                                 options, &relation);
                options.resident.reset();
            }
            std::printf("FIELD_CONSUMER picture=%d ms=%.3f\n", int(need_host), (stamp() - begin) / 1e6);
        }
#endif
#if defined(BOLT_CUDA_DEPOSIT)
        if (resident && give_card && give_now && pass + 1 == passes) {
            // (the relation's device handles: after the host's solve, which read the relation; on a thread of their own, a cudaFree on this one waits for the others)
            // (with the solver's buffers and the deposit plan, which the post read until solve() returned)
            relation_released = std::async(std::launch::async, [g = std::move(relation.device_g), gc = std::move(relation.device_crossings),
                                                                gi = std::move(relation.device_incidents), b = std::move(binding),
                                                                w = std::move(wave_pool), pr = std::move(prepared)]() mutable {
                g.reset();
                gc.reset();
                gi.reset();
                b.reset();
                w.reset();
                pr.reset();
                cudaDeviceSynchronize();
                int device = 0;
                cudaMemPool_t pool = nullptr;
                if (cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess)
                    cudaMemPoolTrimTo(pool, 0);
            });
        }
#endif
        for (const auto& v : solution.u)
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
                throw std::runtime_error("nonfinite field");
        if (fixed && !resident) {
            if (!pass)
                first = solution.u;
            if (first.size() != solution.u.size())
                throw std::runtime_error("field size changed");
            double diff = 0, norm = 0;
            for (size_t i = 0; i < first.size(); ++i)
                for (int ch = 0; ch < 3; ++ch) {
                    const double v = first[i][ch], delta = solution.u[i][ch] - v;
                    diff += delta * delta;
                    norm += v * v;
                }
            std::printf("SCOPE_FIXED pass=%d reused=%d u_relL2_vs_cold=%.9g\n", pass, int(reuse),
                        std::sqrt(diff / (norm ? norm : 1)));
        }
        if (out == "-" || pass + 1 != passes)
            continue;
        // The readout's parts (ms from the scope's end): which of them read the scope's u and which do not.
        long long readout_at = stamp();
        const double after_scope_ms = (readout_at - scope_end_at) / 1e6;
        const auto readout_lap = [&] {
            const long long now = stamp();
            const double ms = (now - readout_at) / 1e6;
            readout_at = now;
            return ms;
        };
        std::filesystem::create_directories(out);
#ifdef BOLT_EXPORT_BCU
        const bool exporting = std::getenv("BOLT_EXPORT_BCU") != nullptr;
#else
        const bool exporting = false;
#endif
        std::vector<Real> field;
        field.reserve(3 * solution.u.size());
        for (const auto& v : solution.u)
            field.insert(field.end(), {v.x, v.y, v.z});
        if (!exporting)
            write_npy(out + "/u.npy", field, {solution.u.size(), 3});
        if (resident && !exporting) {
            std::vector<Real> input;
            for (const auto& group : frame.scene().numbering.in_global)
                for (int i : group)
                    input.push_back(static_cast<Real>(i));
            write_npy(out + "/inputs.npy", input, {input.size()});
        }
        p.make(product::SOLUTION, std::move(solution), "scope");
        const double field_write_ms = readout_lap();
        StageCost cost;
        differences_stage().run(ctx, cost);
        const double differences_ms = readout_lap();
        const auto inputs = make_read_inputs(rf, keys, false);
        const double inputs_ms = readout_lap();
#ifdef BOLT_EXPORT_BCU
        exporter::prepare_maps_from_tree(rf);  // (the read's light maps that are on the card alone give the Reader their hits)
#endif
        const auto read_options = make_read_options(rf, keys);
        Reader reader(rf.carrier(), inputs, read_options);
        const double reader_ms = readout_lap();
#ifdef BOLT_EXPORT_BCU
        // The container's work that does not read the gather (the views, the Field reader, the walks of the sections that do not) starts beside it.
        exporter::begin_from_tree(argv[1], rf, given, inputs, read_options, reader);
#endif
        reader.build_gather(rf.camera);
        const double gather_ms = readout_lap();
#ifdef BOLT_EXPORT_BCU
        // The container of the frame for the read on the device (bolt_cuda): the steps above are the readout's, the next is the writer's.
        if (exporter::export_from_tree(argv[1], rf, given, inputs, read_options, reader)) {
            std::printf("SCOPE_READOUT_MS after_scope=%.1f field_write=%.1f differences=%.1f inputs=%.1f reader=%.1f gather=%.1f\n",
                        after_scope_ms, field_write_ms, differences_ms, inputs_ms, reader_ms, gather_ms);
            std::printf("EXPORT_AT ms_after_scope=%.1f\n", (stamp() - scope_end_at) / 1e6);
            std::fflush(nullptr);
            std::_Exit(0);
        }
#endif
        const auto pencil = keys.word("cammap") == "lines" ? PencilMode::LINES : PencilMode::RASTER;
        const auto picture =
            lookup_render(reader, rf.carrier(), rf.camera, int(keys.key("lat")), int(keys.key("reps")), pencil);
        const double render_ms = readout_lap();
        write_picture(out + "/picture", picture.width, picture.height, picture.mean);
        std::printf("SCOPE_READOUT_MS after_scope=%.1f field_write=%.1f differences=%.1f inputs=%.1f reader=%.1f "
                    "gather=%.1f render=%.1f "
                    "(camera=%.1f) picture_write=%.1f\n",
                    after_scope_ms, field_write_ms, differences_ms, inputs_ms, reader_ms, gather_ms, render_ms,
                    read2::camera_ms, readout_lap());
    }
    clock_mark("readout_end");
    // Every output is written and closed: leave without tearing the frame and the device down (about 0.9 s), unless
    // a profiler injected into the process still has to flush its records at exit.
    if (!std::getenv("CUDA_INJECTION64_PATH")) {
        std::fflush(nullptr);
        std::_Exit(0);
    }
    return 0;
}

static int program_main(int argc, char** argv) {
    if (const char* n = std::getenv("BOLT_E2E_FRAMES"))
        e2e_frames = std::max(1, std::atoi(n));
    for (int f = 0; f < e2e_frames; ++f) {
        e2e_frame = f;
        bolt::setup::e2e_frame_index() = f;
        std::printf("FRAME_BEGIN %d %.4f\n", f, std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        std::fflush(stdout);
        try {
            return frame_program(argc, argv);
        } catch (const FrameDone&) {
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    return run_program(program_main, argc, argv);
}
