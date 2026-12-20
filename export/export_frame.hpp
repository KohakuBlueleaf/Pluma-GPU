// The container of one solved frame: the exporter's part that does not depend on how the frame was made (by the pinned program's
// read_scene frame, or by the solve's own program on the device). Two steps: `FrameExport` makes the walkers' views of the
// frame and of its readers; `write` walks them into a container.
#pragma once
#include <chrono>
#include <map>
#include <exception>
#include <future>
#include <memory>
#include <thread>
#include <string>
#include <utility>
#include <vector>

#include "src/read/bcu/sink.hpp"
#include "walk.hpp"
#include "apps/common/read_frame.hpp"

namespace exporter {

    // Milliseconds of the steps, as the exporter takes them.
    struct FrameTimes {
        float field_ctor = 0, field_gather = 0;  // the Field reader's two parts (its constructor, its build_gather)
        float field_reader = 0;  // the Field reader of the same frame, built for its surface fits
        float late_views = 0;  // the views that read the gather, made at `complete`
        float views = 0;         // the cells' and the readers' data copied into the walkers' views
        float walk = 0;          // the sections made in memory
        float write = 0;         // the file written (0 where the sections stay in memory)
        std::vector<std::pair<std::string, float>> walks;  // the walk's parts, in order
        std::uint64_t bytes = 0;
        std::size_t sections = 0;
    };

    class FrameExport {
    public:
        // `given`: the keys as the program was given them (the Field reader is made from them with reader=field push=0);
        // `reader` is the flight / ray reader of the frame with its gather built; `field_dump_path`: the CPU's Field read of the camera lines (a check's file), or empty.
        FrameExport(const std::string& scene_name, const bolt::setup::ReadFrame& rf, const std::map<std::string, std::string>& given,
                    const bolt::ReadInputs& inputs, const bolt::ReadOptions& options, bolt::Reader& reader, const std::string& numerics_text,
                    const std::string& field_dump_path);
        // The part of the work that does not read what the Flight reader's `build_gather` makes is done by the constructor (the views of the cells, the Field reader, the walks of the
        // sections that do not read the gather, started on their own threads); `complete` does the rest once `build_gather` has returned (it is called by `walk` if not before).
        void complete();
        ~FrameExport();
        const Ctx& ctx() const { return ctx_; }
        // The sections of the frame, in memory.
        void walk(bcu::Sink& sink);
        // The sections written to a file (`walk` and the file).
        std::size_t write(const std::string& path);
        const FrameTimes& times() const { return times_; }

    private:
        // A part of the walk: its own sink, its own thread.
        struct Part {
            const char* name;
            void (*walk)(Sink&, const Ctx&);
            bool early;  // does not read what build_gather makes
            bool started = false;
            Sink sink;
            float ms = 0;
            std::exception_ptr error;
            std::thread thread;
        };
        void start(Part& part);
        std::vector<std::unique_ptr<Part>> parts_;
        std::future<float> field_part_;
        std::chrono::steady_clock::time_point begun_;
        bool completed_ = false;
        std::string field_dump_path_;
        const bolt::ReadInputs* inputs_ = nullptr;
        const bolt::ReadOptions* options_ = nullptr;
        bolt::Reader* reader_ = nullptr;
        const bolt::setup::ReadFrame& rf_;
        std::map<std::string, std::string> given_;
        std::unique_ptr<bolt::ReadInputs> field_inputs_;
        std::unique_ptr<bolt::ReadOptions> field_options_;
        std::unique_ptr<bolt::Reader> field_reader_;
        Ctx ctx_;
        FrameTimes times_;
    };

    // The reader's options as a text, a line a value (the container's own record of them).
    std::string options_text(const bolt::ReadOptions& o);

}  // namespace exporter
