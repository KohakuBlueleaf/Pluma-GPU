// The exporter's entrance in a program of a tree (tree_hook.hpp).
#include "tree_hook.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "export_frame.hpp"
#include "lamp_card.hpp"
#include "src/read/bcu/container.hpp"
#ifdef BCU_WITH_READ
#include "src/read/host/read_gpu.hpp"
#endif

#ifdef BCU_WITH_READ
namespace {

    // BOLT_EXPORT_READ="W H [read_gpu's options]": the frame is read in this process from the sections in memory when the card has the room the read asks for,
    // else the container is written to BOLT_EXPORT_BCU (the file path: read_gpu is run on it by whoever runs this).
    bool read_in_process(exporter::FrameExport& fx, const char* file, const char* read_args, const bolt::setup::ReadFrame& rf) {
        std::vector<std::string> words{"read_gpu", "memory"};
        std::istringstream in(read_args);
        for (std::string w; in >> w;) {
            words.push_back(w);
        }
        if (words.size() < 4) {
            words.insert(words.begin() + 2, {std::to_string(rf.camera.width), std::to_string(rf.camera.height)});  // (the container's own size)
        }
        std::vector<char*> argv;
        for (std::string& w : words) {
            argv.push_back(w.data());
        }
        int width = std::atoi(words[2].c_str()), height = std::atoi(words[3].c_str()), g = 1;
        for (const std::string& w : words) {
            if (w.rfind("--g=", 0) == 0) {
                g = std::atoi(w.c_str() + 4);
            }
        }
        bcu::Sink sink;
        fx.walk(sink);
        std::uint64_t bytes = 0, pieces = 0;
        for (const auto& b : sink.all()) {
            bytes += b->size_bytes();
            if (b->name == "piece.p") {
                pieces = b->elements() / static_cast<std::uint64_t>(b->cols);
            }
        }
        const std::size_t need = read_gpu_need_bytes(bytes, pieces, width, height, g);
        std::size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        const std::size_t asks = need + need / 4 + (256u << 20);  // (a fourth and 256 MB over the count)
        const exporter::FrameTimes& t = fx.times();
        std::printf("EXPORT_MS field_reader=%.1f views=%.1f walk=%.1f write=0.0 sections=%zu\n", t.field_reader, t.views, t.walk, sink.all().size());
        std::printf("EXPORT_FIELD_READER constructor=%.1f build_gather=%.1f\n", t.field_ctor, t.field_gather);
        std::printf("EXPORT_WALKS");
        for (const auto& w : t.walks) {
            std::printf(" %s=%.1f", w.first.c_str(), w.second);
        }
        std::printf("\n");
        std::fflush(stdout);
        if (free_bytes < asks) {
            if (file == nullptr || file[0] == '\0') {
                std::printf("READ_PATH none: the card has %zu MB free, the read asks %zu MB, and BOLT_EXPORT_BCU names no file\n", free_bytes >> 20, asks >> 20);
                std::fflush(stdout);
                std::_Exit(4);
            }
            const auto w0 = std::chrono::steady_clock::now();
            bcu::write_container(file, sink);
            const float write_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - w0).count();
            std::printf("EXPORT_WRITE write=%.1f\n", write_ms);
            std::printf("READ_PATH file: the card has %zu MB free, the read asks %zu MB (container %zu MB); wrote %s, read_gpu is to be run on it\n", free_bytes >> 20, asks >> 20,
                        static_cast<std::size_t>(bytes >> 20), file);
            return true;
        }
        std::printf("READ_PATH memory: the card has %zu MB free, the read asks %zu MB (container %zu MB)\n", free_bytes >> 20, asks >> 20, static_cast<std::size_t>(bytes >> 20));
        std::fflush(stdout);
        const int rc = read_gpu_main(static_cast<int>(argv.size()), argv.data(), &sink);
        std::fflush(nullptr);
        if (rc != 0) {
            std::_Exit(rc);
        }
        if (file != nullptr && file[0] != '\0' && std::getenv("BOLT_EXPORT_KEEP") != nullptr) {
            bcu::write_container(file, sink);  // (BOLT_EXPORT_KEEP: also the file, for a check against the picture; after the read, not timed)
        }
        return true;
    }

}  // namespace
#endif

namespace {

#ifdef BCU_WITH_READ
    // A program that will read its frame in its own process (BOLT_EXPORT_READ in the environment) starts the read's container-free preparation as it starts, while
    // the front end and the solve work: the OptiX context and the walk's pipeline.
    struct Preload {
        Preload() {
            const char* read = std::getenv("BOLT_EXPORT_READ");
            if (read == nullptr || read[0] == '\0') {
                return;
            }
            int device = 0;
            const std::string text(read);
            const auto at = text.find("--device=");
            if (at != std::string::npos) {
                device = std::atoi(text.c_str() + at + 9);
            }
            read_gpu_preload(device);
        }
    } preload;
#endif

}  // namespace

namespace exporter {

    namespace {
        std::unique_ptr<FrameExport>& begun() {
            static auto* slot = new std::unique_ptr<FrameExport>();  // (never destroyed: a program that stops early must not wait for it)
            return *slot;
        }
        bool wanted() {
            const char* path = std::getenv("BOLT_EXPORT_BCU");
            const char* want_read = std::getenv("BOLT_EXPORT_READ");
            return (path != nullptr && path[0] != '\0') || (want_read != nullptr && want_read[0] != '\0');
        }
    }  // namespace


    void prepare_maps_from_tree(const bolt::setup::ReadFrame& rf) {
#ifdef BCU_LAMP_ON_CARD
        if (!wanted() || bolt::lamp_device::host_maps() || !rf.frame || !rf.frame->products.has(bolt::product::LIGHT_MAPS)) {
            return;
        }
        if (std::getenv("BOLT_EXPORT_MAPS_PARTIAL") == nullptr) {
            // The hits and the cells' records of the maps are on the card in the container's layout and handed over (checked: the sections equal the host maps' walk), but the container also
            // holds the maps' triangle table (ltri.*) and the lattice components of the lent triangles (lview.component), which the host's copy of the maps carries and the card keeps
            // only as the components' numbers: without that copy the container is not whole, and the read would read a table that is not there. Refused until the lamp end keeps them.
            throw std::runtime_error("BOLT_LAMP_DEVICE_HOST_MAPS=0 is refused by the exporter: the container's triangle table of the light maps (ltri.*) and their components (lview.component) are made from the host's copy of the maps, which this setting does not make (the hits and cell records are handed over from the card and agree with it; BOLT_EXPORT_MAPS_PARTIAL=1 makes the container without those sections, to measure)");
        }
        const auto kept = bolt::lamp_device::resident_maps();
        const auto& maps = rf.frame->products.get<std::vector<bolt::LampSide::LightMap>>(bolt::product::LIGHT_MAPS);
        std::map<int, int> ordinal;  // the pencil number of a cell's next map: the order of the cell's maps in the list
        cudaDeviceSynchronize();
        for (const auto& l : maps) {
            const int p = ordinal[l.cell]++;
            bolt::PencilMap& map = const_cast<bolt::PencilMap&>(l.map);
            const bolt::lamp_device::ResidentMap* found = nullptr;
            for (const auto& r : kept) {
                if (r->cell == l.cell && static_cast<int>(r->pencil) == p && r->views.size() == map.pencil.views.size()) {
                    found = r.get();
                    break;
                }
            }
            if (found == nullptr) {
                throw std::runtime_error("the read's light maps are on the card alone (BOLT_LAMP_DEVICE_HOST_MAPS=0) and the map of cell " + std::to_string(l.cell) + " is not kept there");
            }
            for (std::size_t v = 0; v < found->views.size(); ++v) {
                const auto& r = found->views[v];
                const std::size_t n = static_cast<std::size_t>(r.points);
                std::vector<int> cell(n), kind(3 * n);
                std::vector<std::uint64_t> key(n);
                std::vector<float> f(7 * n);
                cudaMemcpy(cell.data(), r.hit_cell, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(kind.data(), r.hit_i, n * 12, cudaMemcpyDeviceToHost);
                cudaMemcpy(key.data(), r.hit_key, n * 8, cudaMemcpyDeviceToHost);
                cudaMemcpy(f.data(), r.hit_f, n * 28, cudaMemcpyDeviceToHost);
                auto& hits = map.hits.at(v);
                hits.resize(n);
                for (std::size_t q = 0; q < n; ++q) {
                    bolt::PencilHit& h = hits[q];
                    h.kind = static_cast<bolt::PencilHit::Kind>(kind[3 * q]);
                    h.key_known = kind[3 * q + 1] != 0;
                    h.side = kind[3 * q + 2];
                    h.cell = cell[q];
                    h.key = key[q];
                    h.unresolved = {f[7 * q], f[7 * q + 1], f[7 * q + 2]};
                    h.distance = f[7 * q + 3];
                    h.normal = {f[7 * q + 4], f[7 * q + 5], f[7 * q + 6]};
                }
            }
        }
        std::printf("EXPORT_MAPS the read's light maps are on the card alone: their hits brought down for the Reader's edge fields\n");
#else
        (void)rf;
#endif
    }

    void begin_from_tree(const std::string& scene, const bolt::setup::ReadFrame& rf, const std::map<std::string, std::string>& given,
                         const bolt::ReadInputs& inputs, const bolt::ReadOptions& options, bolt::Reader& reader) {
        if (!wanted() || begun()) {
            return;
        }
        std::string numerics;
        if (const char* n = std::getenv("BOLT_EXPORT_NUMERICS")) {
            std::ifstream f(n, std::ios::binary);
            std::ostringstream s;
            s << f.rdbuf();
            numerics = s.str();
        }
        begun() = std::make_unique<FrameExport>(scene, rf, given, inputs, options, reader, numerics, std::string());
    }

    bool export_from_tree(const std::string& scene, const bolt::setup::ReadFrame& rf, const std::map<std::string, std::string>& given,
                          const bolt::ReadInputs& inputs, const bolt::ReadOptions& options, bolt::Reader& reader) {
        if (!wanted()) {
            return false;
        }
        const char* path = std::getenv("BOLT_EXPORT_BCU");
        std::size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);  // what the solve still holds of the card when the frame is made into a container
        std::size_t vm_peak_kb = 0, vm_size_kb = 0;
        {
            std::ifstream status("/proc/self/status");
            for (std::string line; std::getline(status, line);) {
                std::sscanf(line.c_str(), "VmPeak: %zu kB", &vm_peak_kb);
                std::sscanf(line.c_str(), "VmSize: %zu kB", &vm_size_kb);
            }
        }
        std::printf("EXPORT_DEVICE held_mb=%zu of %zu; address space now %zu MB, peak %zu MB\n", (total_bytes - free_bytes) >> 20, total_bytes >> 20, vm_size_kb >> 10, vm_peak_kb >> 10);
        begin_from_tree(scene, rf, given, inputs, options, reader);  // (where the program did not begin it behind its gather)
        FrameExport& fx = *begun();
        const char* read_env = std::getenv("BOLT_EXPORT_READ");
        if (read_env != nullptr && read_env[0] != '\0') {
#ifdef BCU_WITH_READ
            return read_in_process(fx, path, read_env, rf);
#else
            std::printf("READ_PATH file: this build has no read in it (no OptiX folder)\n");
            if (path == nullptr || path[0] == '\0') {
                std::_Exit(4);
            }
#endif
        }
        const std::size_t sections = fx.write(path);
        const FrameTimes& t = fx.times();
        std::printf("EXPORT_MS field_reader=%.1f views=%.1f walk=%.1f write=%.1f sections=%zu\n", t.field_reader, t.views, t.walk, t.write, sections);
        std::printf("EXPORT_WALKS");
        for (const auto& w : t.walks) {
            std::printf(" %s=%.1f", w.first.c_str(), w.second);
        }
        std::printf("\n");
        std::fflush(stdout);
        return true;
    }

}  // namespace exporter
