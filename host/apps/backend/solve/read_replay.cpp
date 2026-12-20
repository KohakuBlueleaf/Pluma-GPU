// read_replay DIR OUTPUT.npy [REPS]. Reuse the bound Reader across pictures.
#include "bolt/backend/read/camera_read.hpp"
#include "../../../src/backend/read/read2.hpp"

#include "../../common/entry.hpp"
#include "../../common/stage_replay.hpp"

using namespace bolt;
using namespace bolt::setup;

static int program_main(int argc, char** argv) {
    replay::Replay run(replay::StageId::READ, argc, argv);
    const auto& rf = run.rf;
    const auto before = std::chrono::steady_clock::now();
    const auto inputs = make_read_inputs(rf, run.keys, false);
    const auto options = make_read_options(rf, run.keys);
    Reader reader(rf.carrier(), inputs, options);
    say_begin("the read: the gather's build");
    const auto gather = std::chrono::steady_clock::now();
    reader.build_gather(rf.camera);
    using Ms = std::chrono::duration<double, std::milli>;
    std::printf("READ_REPLAY_SETUP inputs_ms=%.3f gather_ms=%.3f\n", Ms(gather - before).count(),
                Ms(std::chrono::steady_clock::now() - gather).count());
    const auto mode = run.keys.word("cammap") == "lines" ? PencilMode::LINES : PencilMode::RASTER;
    for (const auto& output : run.outputs) {
        say_begin("the read: the picture");
        std::printf("READ_REPLAY_BEGIN epoch_us=%lld\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::system_clock::now().time_since_epoch())
                                               .count()));
        const auto start = std::chrono::steady_clock::now();
        const auto picture = lookup_render(reader, rf.carrier(), rf.camera, static_cast<int>(run.keys.key("lat")),
                                           static_cast<int>(run.keys.key("reps")), mode);
        std::printf("READ_REPLAY_TIMES picture_ms=%.3f\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        if (read2::checking() && output == run.outputs.front()) {
            read2::reference = true;
            Reader host(rf.carrier(), inputs, options);
            host.build_gather(rf.camera);
            const auto ref = lookup_render(host, rf.carrier(), rf.camera, static_cast<int>(run.keys.key("lat")),
                                           static_cast<int>(run.keys.key("reps")), mode);
            read2::reference = false;
            const bool equal = picture.mean == ref.mean && picture.path == ref.path && picture.cell == ref.cell &&
                               !read2::map_errors && !read2::lamp_errors;
            std::printf("READ_REPLAY_CHECK %s mean=%d path=%d cells=%d maps=%ld lamp=%ld\n", equal ? "PASS" : "FAIL",
                        picture.mean == ref.mean, picture.path == ref.path, picture.cell == ref.cell, read2::map_errors,
                        read2::lamp_errors);
            if (!equal)
                return 5;
        }
        say_begin("write picture");
        replay::write_mean(output, rf.camera, picture.mean);
        std::printf("READ_REPLAY size=%dx%d file=%s\n", picture.width, picture.height, output.string().c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    return run_program(program_main, argc, argv);
}
