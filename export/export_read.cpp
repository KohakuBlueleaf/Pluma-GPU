// export_read SCENE OUT.bcu [WIDTH HEIGHT] [--numerics=FILE] [--device=N] [--no-check] [key=value ...]
// Runs the CPU frame of the scene with the keys of read_scene (the defaults), sets the reader up as read_scene does,
// writes the container, loads it on the device and checks every section against the same CPU data.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "src/read/bcu/container.hpp"
#include "src/read/bcu/loader.hpp"
#include "walk.hpp"
#include "export_frame.hpp"
#include "first_events.hpp"
#include "direct_dump.hpp"
#include "field_dump.hpp"
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/material/gltf.hpp"
#include "apps/common/arguments.hpp"
#include "apps/common/entry.hpp"
#include "apps/common/read_frame.hpp"
#include "apps/common/read_keys.hpp"

using namespace bolt;
using namespace bolt::setup;

namespace {

    std::string slurp(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        std::ostringstream s;
        s << f.rdbuf();
        return s.str();
    }

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string numerics_path;
        bool check = true;
        std::string field_dump_path;  // the CPU's Field read of the camera lines, for the device's row and fit to be compared with
        std::string direct_dump_path;  // the CPU's direct light at the camera events, for the device's direct term to be compared with
        std::string first_events_path;  // the CPU's first events of the camera lines, for the device's walk to be compared with
        bool solution_only = false;  // the frame without the flight bookkeeping: only the solved sections
        int device = 0;
        std::vector<char*> rest{argv[0]};
        for (int k = 1; k < argc; ++k) {
            const std::string a = argv[k];
            if (a.rfind("--numerics=", 0) == 0) {
                numerics_path = a.substr(11);
                rest.insert(rest.begin() + 1, argv[k]);  // the numerics file comes first for numerics_from_args
            } else if (a == "--solution-only") {
                solution_only = true;
            } else if (a.rfind("--direct-dump=", 0) == 0) {
                direct_dump_path = a.substr(14);
            } else if (a.rfind("--field-dump=", 0) == 0) {
                field_dump_path = a.substr(13);
            } else if (a.rfind("--first-events=", 0) == 0) {
                first_events_path = a.substr(15);
            } else if (a == "--no-check") {
                check = false;
            } else if (a.rfind("--device=", 0) == 0) {
                device = std::atoi(a.c_str() + 9);
            } else {
                rest.push_back(argv[k]);
            }
        }
        int rc = static_cast<int>(rest.size());
        numerics_from_args(rc, rest.data());
        bolt::setup::Arguments taken;
        if (!bolt::setup::take_arguments(rc, rest.data(), {"SCENE OUT.bcu [WIDTH HEIGHT]", 4, bolt::setup::key_names()}, &taken)) {
            return 2;
        }
        const std::vector<std::string>& pos = taken.positional;
        if (pos.size() != 2 && pos.size() != 4) {
            std::fprintf(stderr, "usage: export_read SCENE OUT.bcu [WIDTH HEIGHT] [--numerics=FILE] [--device=N] [--no-check] [key=value ...]\n");
            return 2;
        }
        const std::string name = pos[0], out_path = pos[1];
        const int width = pos.size() == 4 ? std::atoi(pos[2].c_str()) : 480, height = pos.size() == 4 ? std::atoi(pos[3].c_str()) : 270;
        const ReadKeys rk = make_read_keys(taken.keys);
        if (!check_read_keys(rk, stderr, argv[0], "SCENE OUT.bcu")) {
            return 2;
        }
        if (rk.word("read") != "lookup") {
            std::fprintf(stderr, "export_read: only read=lookup (the default) has a container\n");
            return 2;
        }
        // The frame solves the flight's products too, so the one container serves flight, ray and field.
        ReadFrame rf;
        build_read_frame(rf, name, width, height, rk, false, !solution_only);
        if (!rf.solved) {
            throw std::runtime_error("the frame was not solved");
        }
        const Carrier& carrier = rf.carrier();
        if (!first_events_path.empty()) {
            int empty_cell = -1;
            for (int k = 0; k < carrier.count(); ++k) {
                if (carrier.cell(k).abilities.has(bolt::Ability::EMPTY)) {
                    empty_cell = k;
                }
            }
            const auto events = exporter::first_events(carrier, rf.camera, empty_cell, rf.stream);
            exporter::write_first_events(first_events_path, events, rf.camera.width, rf.camera.height);
            std::printf("wrote %s: the first events of %zu camera lines\n", first_events_path.c_str(), events.size());
            if (out_path == "-") {
                return 0;
            }
        }
        const ReadInputs inputs = make_read_inputs(rf, rk, true);
        const ReadOptions options = make_read_options(rf, rk);
        Reader reader(carrier, inputs, options);
        if (solution_only) {
            exporter::Ctx part;
            part.carrier = &carrier;
            part.solution = inputs.solution;
            xport::ReaderV rv;
            xport::Access::reader(reader, &rv);
            part.product_names = rv.product_names;
            bcu::Sink only;
            // The owner of the product sections: the cell numbers only (not the cell table of a full container).
            bcu::Buf& owner = only.sec("cell.i", bcu::Type::I32, 1, bcu::Doc());
            for (int k = 0; k < carrier.count(); ++k) {
                owner.i(k);
            }
            exporter::walk_solution(only, part);
            bcu::write_container(out_path, only);
            std::printf("wrote %s: %zu sections (solution only)\n", out_path.c_str(), only.all().size());
            return 0;
        }
        reader.build_gather(rf.camera);
        if (!direct_dump_path.empty()) {
            exporter::write_direct_dump(direct_dump_path, reader, carrier, rf.camera);
            std::printf("wrote %s: the direct light at the camera events\n", direct_dump_path.c_str());
        }
        exporter::FrameExport fx(name, rf, taken.keys, inputs, options, reader, numerics_path.empty() ? std::string() : slurp(numerics_path), field_dump_path);
        const exporter::Ctx& ctx = fx.ctx();
        const std::size_t written = fx.write(out_path);
        const exporter::FrameTimes* times = &fx.times();
        std::printf("wrote %s: %zu sections\n", out_path.c_str(), written);
        std::printf("EXPORT_MS field_reader=%.1f views=%.1f walk=%.1f write=%.1f\n", times->field_reader, times->views, times->walk, times->write);
        std::fflush(stdout);
        if (!check) {
            return 0;
        }
        bcu::DeviceContainer dc;
        bcu::load_container(out_path, device, &dc);
        std::vector<std::vector<std::uint8_t>> host(dc.entries.size());
        for (std::size_t i = 0; i < dc.entries.size(); ++i) {
            host[i] = bcu::download_section(dc, static_cast<int>(i));
        }
        bcu::Sink again([&](const std::string& n) -> const std::vector<std::uint8_t>* {
            const auto it = dc.by_name.find(n);
            return it == dc.by_name.end() ? nullptr : &host[static_cast<std::size_t>(it->second)];
        });
        exporter::walk_all(again, ctx);
        int bad_sections = 0;
        std::size_t visited = 0;
        for (std::size_t i = 0; i < dc.entries.size(); ++i) {
            const bcu::Entry& e = dc.entries[i];
            const std::string n = bcu::entry_name(e);
            const bcu::Buf* b = nullptr;
            for (const auto& x : again.all()) {
                if (x->name == n) {
                    b = x.get();
                }
            }
            std::string cpu;
            bool ok = true;
            if (b == nullptr) {
                cpu = n == "meta.spec" ? "derived" : "NOT WALKED";
                ok = n == "meta.spec";
            } else {
                ++visited;
                if (b->bad != 0 || b->cursor != b->total) {
                    ok = false;
                    cpu = "BAD " + std::to_string(b->bad) + " differ, first at " + std::to_string(b->first_bad) + ", walked " + std::to_string(b->cursor) + " of " + std::to_string(b->total);
                } else {
                    cpu = "same";
                }
            }
            const bcu::RangeResult r = bcu::walk_ranges(dc, static_cast<int>(i));
            if (r.bad != 0) {
                ok = false;
            }
            std::printf("%-30s %-3s %10llu x %-3u %12llu B  cpu: %-8s range: %s%s\n", n.c_str(), bcu::type_name(e.type),
                        static_cast<unsigned long long>(e.rows), e.cols, static_cast<unsigned long long>(e.bytes), cpu.c_str(),
                        r.rule == "no reference" ? "-" : (r.bad == 0 ? "ok " : "BAD "),
                        r.rule == "no reference" ? "" : (r.rule + (r.bad ? " (" + std::to_string(r.bad) + " bad, first " + std::to_string(r.first_bad) + ")" : "")).c_str());
            if (!ok) {
                ++bad_sections;
            }
        }
        std::printf("%zu sections, %zu walked on the CPU data, %d bad\n", dc.entries.size(), visited, bad_sections);
        bcu::free_container(&dc);
        return bad_sections == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "export_read: %s\n", e.what());
        return 3;
    }
}
