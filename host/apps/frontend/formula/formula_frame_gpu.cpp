// A whole frame of the formula kind with the patches from the host or from the device (formula-2): the frame of
// read_scene (apps/common/read_frame.hpp, build_read_frame, kind=formula, the defaults of its keys) made here step by
// step so that the shapes of the cells' patches can be made between the assembly and the builder
// (formula_prefill_patches), then the Flight read of the picture. Writes the picture's means as a .npy to compare.
// Usage: formula_frame_gpu [--numerics=FILE] SCENE WIDTH HEIGHT patches=host|device out=FILE.npy
// The line for the frame (run_frame, apps/common/read_frame.hpp) is in the report of formula-2: after `assemble`,
// before `prepare_operators`,
//     auto held = formula_prefill_patches(cells, scene.cell_entries, *maker);   // keep `held` until the builder is
//     done
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/camera_read.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/io/npy.hpp"
#include "src/front/cells/formula/patch_device.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"
#include "../../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::setup;

namespace {

    float seconds_between(Clock::time_point t) {
        return std::chrono::duration<float>(Clock::now() - t).count();
    }

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        Arguments taken;
        if (!take_arguments(argc, argv,
                            {"SCENE WIDTH HEIGHT [patches=host|device] [out=FILE.npy]", 3, {"patches", "out"}},
                            &taken)) {
            return 2;
        }
        if (taken.positional.size() != 3) {
            std::fprintf(
                stderr,
                "usage: formula_frame_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [patches=host|device] [out=FILE.npy]\n");
            return 2;
        }
        const std::string name = taken.positional[0];
        const int width = std::stoi(taken.positional[1]), height = std::stoi(taken.positional[2]);
        const std::string patches = taken.keys.count("patches") ? taken.keys.at("patches") : "host";
        const std::string out = taken.keys.count("out") ? taken.keys.at("out") : "";
        if (patches != "host" && patches != "device") {
            std::fprintf(stderr, "formula_frame_gpu: patches= is host or device\n");
            return 2;
        }
        const ReadKeys rk = make_read_keys({});
        const auto key = [&](const char* k) { return rk.key(k); };
        const auto word = [&](const char* k) { return rk.word(k); };
        const auto real = [&](const char* k) { return rk.real(k); };
        auto t_all = Clock::now();

        // The scene and the cells, as build_read_frame does.
        auto t0 = Clock::now();
        Scene loaded = load_scene(name, width, height);
        auto scene = std::make_shared<const Scene>(std::move(loaded));
        int events = static_cast<int>(key("events"));
        events = events > 0 ? events : walk_cut(largest_albedo(*scene));
        const int steps = key("steps") > 0 ? static_cast<int>(key("steps")) : 4 * events;
        const int n = static_cast<int>(key("n")), K = static_cast<int>(key("K"));
        const long batch = key("batch");
        const std::uint64_t stream = static_cast<std::uint64_t>(key("stream") + 7919 * batch);
        const ShareSetting share = word("share") == "rays"     ? ShareSetting::ALL_RAYS
                                   : word("share") == "needed" ? ShareSetting::NEEDED
                                                               : ShareSetting::ALL_FIELD;
        KindChoice kind;
        kind.formula = true;
        kind.sky_d = static_cast<int>(key("skyd"));
        kind.lattice.l_p = static_cast<int>(key("lp"));
        kind.lattice.l_d = static_cast<int>(key("ld"));
        kind.lattice.l_u = static_cast<int>(key("lu"));
        kind.lattice.emitter_points = static_cast<int>(key("ep"));
        kind.lattice.report = key("breport") != 0;
        kind.lattice.balance_sweeps = static_cast<int>(key("bsweeps"));
        kind.lattice.fine_reference = static_cast<int>(key("bfine"));
        kind.lattice.certify = key("certify") != 0;
        kind.sources_as_rays = word("sources") == "rays";
        using DepositSetting = decltype(kind.lattice.deposit);
        const std::string deposit = word("deposit");
        kind.lattice.deposit = deposit == "hit"       ? DepositSetting::HIT
                               : deposit == "weights" ? DepositSetting::WEIGHTS
                                                      : DepositSetting::FOOTPRINT;
        kind.lattice.order = static_cast<int>(key("order"));
        kind.lattice.direction_tent = key("tent") != 0;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const float seconds_cells = seconds_between(t0);

        ReadFrame rf;
        rf.scene = scene;
        rf.camera = unified.camera;
        rf.region_count = scene->regions.size();
        std::vector<UnifiedCell> cells = std::move(unified.cells);

        // The frame, as run_frame does it: assembly, the builder, the stages and the loop.
        LampCounts lamp;
        lamp.lines = key("lamp");
        lamp.direction_side = static_cast<int>(key("lampd"));
        lamp.max_events = events;
        lamp.max_steps = steps;
        lamp.sequence_length = 4;
        lamp.field_sources = word("sources") == "rays" ? SOURCES_RAYS : SOURCES_AS_DECLARED;
        lamp.stream = stream;
        lamp.share = share;
        lamp.event_share = static_cast<Real>(real("eshare"));
        lamp.event_depth = static_cast<int>(key("edepth"));
        FrameCounts fc;
        fc.want_flight = lamp.want_flight = word("reader") == "flight";
        fc.handover_m = static_cast<int>(key("hm"));
        fc.table_s = TABLE_S;
        fc.table_c = real("tc");
        fc.builder.l_p = static_cast<int>(key("lp"));
        fc.builder.l_d = static_cast<int>(key("ld"));
        fc.builder.max_events = events;
        fc.builder.stream = stream;
        fc.builder.share = share;
        const std::string handon = word("handon");
        fc.builder.hand_on = handon == "bound"   ? HandOn::BOUND
                             : handon == "point" ? HandOn::POINT_READER
                                                 : HandOn::NONE;
        fc.solve.max_rounds = static_cast<int>(key("rounds"));
        fc.solve.compressed = word("solve") == "compressed";
        fc.order = static_cast<int>(key("order"));
        fc.retain_paths = word("reader") == "direct";
        lamp.area_first_flight = !fc.retain_paths && word("sources") != "rays" && share == ShareSetting::NEEDED;
        fc.emitter.join = static_cast<Real>(key("ejoin")) / 100.0f;
        fc.emitter.max_points = static_cast<int>(key("emax"));
        fc.emitter.pilot = word("sources") == "rays";
        const std::vector<Stage> stages = standard_stages(lamp);

        t0 = Clock::now();
        AssembledScene assembled = assemble(cells, fc.handover_m, fc.table_s, fc.table_c, fc.retain_paths);
        const float seconds_assemble = seconds_between(t0);
        float seconds_prefill = 0.0f;
        std::shared_ptr<detail::PatchPrefill> held;
        detail::DevicePatchReport device_report;
        if (patches == "device") {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
                std::printf("formula_frame_gpu: no device: skipped\n");
                return 77;
            }
            const std::unique_ptr<detail::PatchMaker> maker = detail::make_device_patch_maker(&device_report);
            t0 = Clock::now();
            held = formula_prefill_patches(cells, assembled.cell_entries, *maker);
            seconds_prefill = seconds_between(t0);
        }
        t0 = Clock::now();
        Operators ops = prepare_operators(cells, assembled, fc.builder, fc.storage, nullptr, nullptr);
        const float seconds_builder = seconds_between(t0);
        for (std::size_t c = 0; c < cells.size(); ++c) {
            UnifiedCell& cell = cells[c];
            if (cell.geometry.has_region() && (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, assembled.cell_entries[c]);
            }
        }
        const float seconds_finish = held ? held->report.seconds_finish : 0.0f;
        held.reset();
        t0 = Clock::now();
        rf.frame = std::make_unique<FrameResult>(
            run_frame_bound(std::move(cells), std::move(assembled), std::move(ops), fc, stages));
        const float seconds_rest = seconds_between(t0);
        rf.solved = true;
        rf.lookup = true;
        rf.events = events;
        rf.steps = steps;
        rf.stream = stream;
        std::printf("frame %s %dx%d patches=%s: scene and cells %.2f s, assembly %.2f s, patches by the device %.2f s "
                    "(pack %.2f, device %.2f, unpack %.2f; the "
                    "rest of the shapes on the host %.2f s), builder %.2f s, the lamp end, the solve and the rest %.2f "
                    "s; %zu cells, %d entries\n",
                    name.c_str(), width, height, patches.c_str(), seconds_cells, seconds_assemble, seconds_prefill,
                    device_report.seconds_pack, device_report.seconds_device, device_report.seconds_unpack,
                    seconds_finish, seconds_builder, seconds_rest, rf.frame->cells().size(),
                    rf.frame->scene().numbering.entry_count);

        // The read.
        const Carrier& carrier = rf.carrier();
        const ReadInputs inputs = make_read_inputs(rf, rk, false);
        const ReadOptions options = make_read_options(rf, rk);
        Reader reader(carrier, inputs, options);
        reader.build_gather(rf.camera);
        const LookupPicture pic = lookup_render(reader, carrier, rf.camera, static_cast<int>(key("lat")),
                                                static_cast<int>(key("reps")), PencilMode::RASTER);
        float sum = 0.0f;
        for (const Real v : pic.mean) {
            sum += v;
        }
        std::printf("picture: %zu values, sum %.9g; whole program %.2f s\n", pic.mean.size(), sum,
                    seconds_between(t_all));
        if (!out.empty()) {
            write_npy(out, pic.mean, {static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
            std::printf("wrote %s\n", out.c_str());
        }
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
