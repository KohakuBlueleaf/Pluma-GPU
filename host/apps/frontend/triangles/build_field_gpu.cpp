// The builder's product of a scene's line-built cells made on an NVIDIA GPU
// (frontend/triangles/optix/post/device_fields.hpp): the scene cut into cells of the line-built kind (kind=lines),
// assembled, and each cell's field part made on the device, its walks and what build_field_part makes of them (cells
// of equal content once, as the framework's cache does). It writes the product as read_scene field=DIR does
// (write_built_fields, the exits and losses; no blocks: they are the framework's, made with the neighbours' shares),
// for compare_field against the host's, and prints the time of each stage. cpu=1 builds every cell on the host as well,
// prints its time and where the two products first differ, and writes the host's product to DIR_host. Usage:
// build_field_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...] Keys (read_scene's, the same defaults): n, K,
// lp, ld, events, stream, batch, share, handon; field=DIR; cpu=0|1; materials=lambert: a proxy of the scene's geometry,
// every surface made a flat opaque Lambert one of its albedo (for the host and the device alike: the time of the walks
// over the scene's own triangles and cells); post_check=1: the walks downloaded as well, and the host's
// build_field_part of the same walks compared with the device's product field by field (integers: the entries that
// differ; reals: the largest differences); ops=host: the operators' shares and blocks made by the host
// (ops=check: by both, and compared); table=host: the empty space's table made by the host; repeat=N: the timed
// builders (the start lines and the device's, and the host's with cpu=1) made N times on the same setup (the walks'
// OptiX structures and pipeline among it, made once), each run's times printed (the products are the last
// run's).#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_front.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/field_files.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(
                argc, argv,
                {"SCENE WIDTH HEIGHT [key=value ...]",
                 3,
                 {"n",     "K",     "lp",        "ld",       "events",     "stream", "batch", "share", "handon",
                  "field", "cpu",   "materials", "device",   "post_check", "repeat", "table", "near",  "group",
                  "cut",   "merge", "twice",     "sections", "keep",       "pieces", "hand",  "ops",   "trays"}},
                &taken)) {
            return 2;
        }
        if (taken.positional.size() != 3) {
            std::fprintf(stderr, "usage: build_field_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]\n");
            return 2;
        }
        const auto word = [&](const char* k, const char* fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? std::string(fallback) : it->second;
        };
        DeviceFrontOptions options;
        options.name = taken.positional[0];
        options.width = std::stoi(taken.positional[1]);
        options.height = std::stoi(taken.positional[2]);
        options.keys = taken.keys;
        DeviceFrontResult made;
        const int status = device_front(options, made);
        if (status != 0) {
            return status;
        }
        if (made.built.empty()) {
            return 0;
        }
        const std::string dir = word("field", "");
        const bool cpu = taken.keys.count("cpu") != 0 && std::stol(taken.keys.at("cpu")) != 0;
        if (!dir.empty()) {
            FieldFilesHeader header;
            header.scene = options.name;
            header.kind = "lines";
            header.share = word("share", "needed");
            header.hand_on = word("handon", "none");
            header.counts = made.counts;
            for (std::size_t c = 0; c < made.assembled.cell_entries.size(); ++c) {
                header.names.push_back(c < made.scene->regions.size() ? made.scene->regions[c].name
                                                                      : std::string("empty space"));
                header.in_counts.push_back(made.assembled.cell_entries[c].in_count());
                header.out_counts.push_back(made.assembled.cell_entries[c].out_count());
            }
            write_built_fields(dir, header, {}, made.built);
            std::printf("the builder's product: %s/field.json\n", dir.c_str());
            if (cpu) {
                write_built_fields(dir + "_host", header, {}, made.host_built);
                std::printf("the host's product: %s_host/field.json\n", dir.c_str());
            }
        }
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program_main, argc, argv);
}
