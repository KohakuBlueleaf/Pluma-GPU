// The container of one solved frame (export_frame.hpp).
#include "export_frame.hpp"

#include "lamp_card.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <initializer_list>
#include <thread>
#include <tuple>
#include <cstdio>
#include <sstream>
#include <stdexcept>

#include "src/read/bcu/container.hpp"
#include "field_dump.hpp"
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/material/gltf.hpp"
#include "apps/common/read_keys.hpp"

using namespace bolt;
using namespace bolt::setup;

namespace exporter {

    namespace {
        // Whether the Field reader's fits (surf.field.*) are wanted: only a Field or Ray read takes them. A program that reads its frame itself with the Flight reader (BOLT_EXPORT_READ names
        // --reader=flight) has no use for them and does not make them (the sections are there, with no rows); BOLT_EXPORT_READERS=all makes them.
        bool field_reader_wanted() {
            const char* all = std::getenv("BOLT_EXPORT_READERS");
            if (all != nullptr && std::string(all) == "all") {
                return true;
            }
            const char* read = std::getenv("BOLT_EXPORT_READ");
            return read == nullptr || std::string(read).find("--reader=flight") == std::string::npos;
        }
        float since_ms(std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
        }

        // (the solve's tree has the option, the pinned program's has not)
        template <typename O>
        void put_max_read_events(std::ostringstream& out, const O& o) {
            if constexpr (requires { o.max_read_events; }) {
                out << "max_read_events " << o.max_read_events << "\n";
            }
        }
    }  // namespace

    std::string options_text(const ReadOptions& o) {
        std::ostringstream out;
        out << "strategy " << static_cast<int>(o.strategy) << " (0 ray, 1 field, 2 flight, 3 hybrid)\n";
        out << "chart_read " << o.chart_read << "\nflight_lines " << o.flight_lines << "\nspatial " << o.spatial << "\n";
        out.precision(9);
        out << "e " << o.e << "\ng " << o.g << "\ng_direct " << o.g_direct << "\nmax_events " << o.max_events << "\nmax_steps " << o.max_steps
            << "\npush " << o.push << "\ngather " << static_cast<int>(o.gather) << " (0 lines,1 raster,2 rank,3 angular,4 shared,5 split)\n";
        out << "g_direct_surface " << o.g_direct_surface << "\ndirect_queries " << o.direct.queries << "\n";
        out << "spacing " << o.spacing << "\nlobes " << o.lobes << "\nshell " << o.shell << "\nexchange " << o.exchange << "\n";
        out << "gather_form " << static_cast<int>(o.gather_form) << "\ngather_detect " << static_cast<int>(o.gather_detect) << "\ngather_m " << o.gather_m
            << "\ngather_k " << o.gather_k << "\ngather_cells " << o.gather_cells << "\nnodes " << o.nodes << "\n";
        out << "direct_form " << static_cast<int>(o.direct.form) << " (0 point,1 ramp,2 share,3 march,4 lines)\ndirect_lines " << o.direct.lines << "\n";
        out << "stream " << o.stream << "\nbare_rows " << o.bare_rows << "\nskip_ray_only " << o.skip_ray_only << "\narrival " << static_cast<int>(o.arrival)
            << " (0 map, 1 connect)\nreconstruct " << o.reconstruct << "\nedge " << static_cast<int>(o.edge) << " (0 held, 1 extrapolated)\nbranch_target " << o.branch_target << "\n";
        out << "mode_count " << o.mode.size() << "\n";
        put_max_read_events(out, o);
        return out.str();
    }


    FrameExport::FrameExport(const std::string& scene_name, const ReadFrame& rf, const std::map<std::string, std::string>& given, const ReadInputs& inputs,
                             const ReadOptions& options, Reader& reader, const std::string& numerics_text, const std::string& field_dump_path)
        : rf_(rf), given_(given) {
        inputs_ = &inputs;
        options_ = &options;
        reader_ = &reader;
        field_dump_path_ = field_dump_path;
        begun_ = std::chrono::steady_clock::now();
        const Carrier& carrier = rf.carrier();
        // The Field reader on the same frame (its surface fits are of the whole arrival, the Flight reader's of the complement), made by another thread
        // while the cells' views are copied.
        auto t0 = std::chrono::steady_clock::now();
        const bool field_wanted = field_reader_wanted();
        field_part_ = std::async(std::launch::async, [&, field_wanted] {
            if (!field_wanted) {
                return 0.0f;
            }
            std::map<std::string, std::string> field_keys = given;
            field_keys["reader"] = "field";
            field_keys["push"] = "0";
            const ReadKeys rk_field = make_read_keys(field_keys);
            if (!check_read_keys(rk_field, stderr, "export", "SCENE OUT.bcu")) {
                throw std::runtime_error("the keys of the Field reader are refused");
            }
            field_inputs_ = std::make_unique<ReadInputs>(make_read_inputs(rf, rk_field, false));
#ifdef BCU_TREE_EXPORT
            field_inputs_->light_maps.clear();  // (this reader is made for its surface fits: the lamps' maps are not read by them, and indexing them is most of its construction)
#endif
            field_options_ = std::make_unique<ReadOptions>(make_read_options(rf, rk_field));
#ifdef BCU_TREE_EXPORT
            xport::surface_only = true;  // (this thread's Reader is made for its surface fits alone; the trees' patch has the switch)
#endif
            const auto c0 = std::chrono::steady_clock::now();
            field_reader_ = std::make_unique<Reader>(carrier, *field_inputs_, *field_options_);
#ifdef BCU_TREE_EXPORT
            xport::surface_only = false;
#endif
            times_.field_ctor = since_ms(c0);
            const auto g0 = std::chrono::steady_clock::now();
            field_reader_->build_gather(rf.camera);
            times_.field_gather = since_ms(g0);
            return since_ms(t0);
        });

        Ctx& ctx = ctx_;
        ctx.scene_name = scene_name;
        ctx.keys_text = rf.effective;
        ctx.numerics_text = numerics_text;
        ctx.options_text = options_text(options);
        ctx.scene = rf.scene.get();
        ctx.carrier = &carrier;
        ctx.assembled = inputs.scene;
        ctx.solution = inputs.solution;
        ctx.reader = &reader;
        ctx.camera = &rf.camera;
        const int N = carrier.count();
        ctx.views.resize(static_cast<std::size_t>(N));
        {
            // The cells are independent: each describes itself into its own view (the empty space's into the one the walks share, apart).
            std::vector<std::string> failure(static_cast<std::size_t>(N));
            for (int k = 0; k < N; ++k) {
                if (!carrier.cell(k).describe && carrier.cell(k).describe_empty) {
                    carrier.cell(k).describe_empty(ctx.empty);
                    ctx.empty_cell = k;
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int k = 0; k < N; ++k) {
                const UnifiedCell& cell = carrier.cell(k);
                try {
                    if (cell.describe) {
                        cell.describe(ctx.views[static_cast<std::size_t>(k)]);
                        if (!ctx.views[static_cast<std::size_t>(k)].formula.present) {
                            failure[static_cast<std::size_t>(k)] = "cell " + rf.cell_name(static_cast<std::size_t>(k)) + " is a triangle cell without the formula kind: refused";
                        }
                    } else if (!cell.describe_empty) {
                        failure[static_cast<std::size_t>(k)] = "cell " + rf.cell_name(static_cast<std::size_t>(k)) + " is of a kind that has no container section (not a formula cell)";
                    }
                } catch (const std::exception& e) {
                    failure[static_cast<std::size_t>(k)] = e.what();
                }
            }
            for (const std::string& f : failure) {
                if (!f.empty()) {
                    throw std::runtime_error(f);
                }
            }
        }
        xport::Access::carrier(carrier, &ctx.carrier_view);
        ctx.entry_views.resize(static_cast<std::size_t>(N));
        ctx.directional.resize(static_cast<std::size_t>(N));
        for (int k = 0; k < N; ++k) {
            xport::Access::cell_entry(reader, k, &ctx.entry_views[static_cast<std::size_t>(k)]);
        }
        xport::Access::lights(reader, &ctx.lights);
#ifdef BCU_LAMP_ON_CARD
        if (std::getenv("BOLT_EXPORT_HOST_MAPS") == nullptr) {
            // The read's light maps that the lamp end kept on the card (BOLT_LAMP_DEVICE=1) in the container's layout: handed over, not walked, when every view of every map is there.
            const auto kept = bolt::lamp_device::resident_maps();
            std::vector<Ctx::DeviceMapViews> found;
            bool all = true, any = false;
            for (std::size_t k = 0; k < ctx.lights.maps.size() && all; ++k) {
                for (std::size_t p = 0; p < ctx.lights.maps[k].size() && all; ++p) {
                    const auto* map = static_cast<const bolt::PencilMap*>(ctx.lights.maps[k][p]);
                    if (map == nullptr) {
                        continue;
                    }
                    any = true;
                    Ctx::DeviceMapViews one;
                    one.cell = static_cast<int>(k);
                    one.pencil = static_cast<int>(p);
                    bool have = false;
                    for (const auto& r : kept) {
                        if (r->cell != one.cell || static_cast<int>(r->pencil) != one.pencil || r->views.size() != map->pencil.views.size()) {
                            continue;
                        }
                        have = true;
                        for (const auto& v : r->views) {
                            ViewOnCard card;
                            card.points = v.points;
                            card.planes = v.planes;
                            card.groups = v.groups;
                            card.hit_cell = v.hit_cell;
                            card.hit_i = v.hit_i;
                            card.hit_key = v.hit_key;
                            card.hit_f = v.hit_f;
                            card.cell_i = v.cell_i;
                            card.plane_first = v.plane_first;
                            card.plane_f = v.plane_f;
                            card.plane_i = v.plane_i;
                            card.group_first = v.group_first;
                            card.group_f = v.group_f;
                            card.group_i = v.group_i;
                            card.owner = v.memory;
                            one.views.push_back(card);
                        }
                        break;
                    }
                    if (!have) {
                        all = false;
                    } else {
                        found.push_back(std::move(one));
                    }
                }
            }
            if (std::getenv("BOLT_EXPORT_DEBUG") != nullptr) {
                for (const auto& r : kept) {
                    std::printf("  kept: cell %d pencil %zu lamp %d views %zu\n", r->cell, r->pencil, int(r->lamp), r->views.size());
                }
                for (std::size_t k = 0; k < ctx.lights.maps.size(); ++k) {
                    for (std::size_t p = 0; p < ctx.lights.maps[k].size(); ++p) {
                        if (const auto* map = static_cast<const bolt::PencilMap*>(ctx.lights.maps[k][p])) {
                            std::printf("  asked: cell %zu pencil %zu views %zu\n", k, p, map->pencil.views.size());
                        }
                    }
                }
            }
            std::printf("EXPORT_LAMP the lamp end kept %zu maps on the card (%zu of the read's are asked for): %s\n", kept.size(), found.size(), any && all ? "handed over" : "walked from the host's");
            if (any && all) {
                ctx.device_maps = std::move(found);
            } else if (any && !bolt::lamp_device::host_maps()) {
                throw std::runtime_error("the read's light maps are on the card alone (BOLT_LAMP_DEVICE_HOST_MAPS=0) and the lamp end did not keep every view of every map there: no container can be made");
            }
        }
#endif
        {
            xport::ReaderV names;  // (what the constructor made: the names; the flags `build_gather` decides are read at `complete`)
            xport::Access::reader(reader, &names);
            ctx.product_names = names.product_names;
        }
        for (const Material& m : ctx.scene->materials) {
            ctx.has_coat = ctx.has_coat || m.coat.present();
        }
        if (ctx.has_coat) {
            make_coat_tables();
            xport::Access::coat_data(&ctx.coat);
        }
        // The parts of the walk, in the order of the container; the ones that do not read the gather start now.
        for (const auto& [name, fn, early] : std::initializer_list<std::tuple<const char*, void (*)(Sink&, const Ctx&), bool>>{
                 {"meta", walk_meta, false}, {"scene_materials", walk_scene_materials, true}, {"scene_triangles_a", walk_scene_triangles_a, true}, {"scene_triangles_b", walk_scene_triangles_b, true}, {"scene_triangles_c", walk_scene_triangles_c, true}, {"scene_textures", walk_scene_textures, true}, {"cells", walk_cells, true}, {"entries", walk_entries, true}, {"pieces_corners", walk_pieces_corners, true}, {"pieces_rest", walk_pieces_rest, true}, {"pieces_lists", walk_pieces_lists, true},
                 {"patches_fragments", walk_patches_fragments, true}, {"patches_polygons", walk_patches_polygons, true}, {"patches_patches", walk_patches_patches, true}, {"patches_lookups", walk_patches_lookups, true}, {"solution", walk_solution, true}, {"sources", walk_sources, false}, {"lights_bins", walk_lights_bins, true},
                 {"lights_maps", walk_lights_maps, true}, {"lights_cells", walk_lights_cells, true}, {"lights_edges", walk_lights_edges, true}, {"surface", walk_surface, false}}) {
            auto part = std::make_unique<Part>();
            part->name = name;
            part->walk = fn;
            part->early = early;
            parts_.push_back(std::move(part));
        }
        if (std::getenv("BOLT_EXPORT_SERIAL") == nullptr && std::getenv("BOLT_EXPORT_NO_EARLY") == nullptr) {
            for (auto& part : parts_) {
                if (part->early) {
                    start(*part);
                }
            }
        }
        times_.views = since_ms(t0);
    }

    FrameExport::~FrameExport() {
        for (auto& part : parts_) {
            if (part->thread.joinable()) {
                part->thread.join();
            }
        }
        if (field_part_.valid()) {
            field_part_.wait();
        }
    }

    void FrameExport::start(Part& part) {
        part.started = true;
        part.thread = std::thread([this, &part] {
            const auto begin = std::chrono::steady_clock::now();
            try {
                part.walk(part.sink, ctx_);
            } catch (...) {
                part.error = std::current_exception();
            }
            part.ms = since_ms(begin);
        });
    }

    void FrameExport::complete() {
        if (completed_) {
            return;
        }
        completed_ = true;
        const auto t0 = std::chrono::steady_clock::now();
        Ctx& ctx = ctx_;
        Reader& reader = *reader_;
        const int N = ctx.carrier->count();
        for (int k = 0; k < N; ++k) {
            xport::Access::directional(reader, k, &ctx.directional[static_cast<std::size_t>(k)]);
        }
        xport::Access::reader(reader, &ctx.reader_view);
        xport::Access::surface(reader, &ctx.surface);
        times_.field_reader = field_part_.get();
        if (field_reader_) {
            xport::Access::surface(*field_reader_, &ctx.surface_field);
        }
        if (!field_dump_path_.empty() && field_reader_) {
            exporter::write_field_dump(field_dump_path_, *field_reader_, *ctx.carrier, rf_.camera);
            std::printf("wrote %s: the Field read of %d x %d lines\n", field_dump_path_.c_str(), rf_.camera.width, rf_.camera.height);
        }
        times_.late_views = since_ms(t0);
    }

    void FrameExport::walk(bcu::Sink& sink) {
        complete();
        const auto t0 = std::chrono::steady_clock::now();
        // The parts that were not started (the ones that read the gather, or all of them where the walk is made by one thread) start now.
        const bool serial = std::getenv("BOLT_EXPORT_SERIAL") != nullptr;
        for (auto& part : parts_) {
            if (serial) {
                const auto begin = std::chrono::steady_clock::now();
                try {
                    part->walk(part->sink, ctx_);
                } catch (...) {
                    part->error = std::current_exception();
                }
                part->ms = since_ms(begin);
            } else if (!part->started) {
                start(*part);
            }
        }
        for (auto& part : parts_) {
            if (part->thread.joinable()) {
                part->thread.join();
            }
        }
        for (auto& part : parts_) {
            if (part->error) {
                std::rethrow_exception(part->error);
            }
        }
        for (auto& part : parts_) {
            times_.walks.emplace_back(part->name, part->ms);
            sink.absorb(std::move(part->sink));
        }
        times_.walk = since_ms(t0);  // (what the caller waited for after build_gather)
        times_.sections = sink.all().size();
    }

    std::size_t FrameExport::write(const std::string& path) {
        // The written copy is freed before a check holds the file's bytes again.
        bcu::Sink sink;
        walk(sink);
        if (std::getenv("BOLT_EXPORT_VERIFY") != nullptr) {
            // The check of the parallel walk: the same sections, in the same order, byte for byte, as the walk made by one thread.
            bcu::Sink one;
            {
                Ctx host_ctx = ctx_;
                host_ctx.device_maps.clear();  // (the maps handed over from the card are compared with the host's walk of them)
                walk_all(one, host_ctx);
            }
            for (const auto& b : sink.all()) {
                bcu::realize_host(*b);
            }
            std::size_t differ = one.all().size() == sink.all().size() ? 0 : 1;
            for (std::size_t i = 0; i < std::min(one.all().size(), sink.all().size()); ++i) {
                const bcu::Buf& a = *one.all()[i];
                const bcu::Buf& b = *sink.all()[i];
                if (a.name != b.name || a.size_bytes() != b.size_bytes() || (a.size_bytes() != 0 && std::memcmp(a.data(), b.data(), a.size_bytes()) != 0)) {
                    std::printf("EXPORT_VERIFY section %zu (%s / %s) differs\n", i, a.name.c_str(), b.name.c_str());
                    ++differ;
                }
            }
            std::printf("EXPORT_VERIFY %zu sections, %zu differ\n", one.all().size(), differ);
            {
                // The whole of it against a Flight reader made apart, on one thread (BOLT_READ_SERIAL_PREP), its views taken after its gather, the sections walked by one thread:
                // the parallel preparation of the cells, the walk started behind the gather and the parts' sinks make the same container.
                setenv("BOLT_READ_SERIAL_PREP", "1", 1);
                Reader fresh(rf_.carrier(), *inputs_, *options_);
                fresh.build_gather(rf_.camera);
                unsetenv("BOLT_READ_SERIAL_PREP");
                Ctx other = ctx_;
                other.reader = &fresh;
                const int cells = rf_.carrier().count();
                for (int k = 0; k < cells; ++k) {
                    xport::Access::cell_entry(fresh, k, &other.entry_views[static_cast<std::size_t>(k)]);
                    xport::Access::directional(fresh, k, &other.directional[static_cast<std::size_t>(k)]);
                }
                xport::Access::lights(fresh, &other.lights);
                xport::Access::reader(fresh, &other.reader_view);
                xport::Access::surface(fresh, &other.surface);
                Sink ref;
                walk_all(ref, other);
                for (const auto& b : ref.all()) {
                    bcu::realize_host(*b);
                }
                std::size_t unequal = ref.all().size() == sink.all().size() ? 0 : 1;
                for (std::size_t i = 0; i < std::min(ref.all().size(), sink.all().size()); ++i) {
                    const bcu::Buf& a = *ref.all()[i];
                    const bcu::Buf& b = *sink.all()[i];
                    if (a.name != b.name || a.size_bytes() != b.size_bytes() || (a.size_bytes() != 0 && std::memcmp(a.data(), b.data(), a.size_bytes()) != 0)) {
                        std::printf("EXPORT_VERIFY section %s differs from a Flight reader made on one thread\n", a.name.c_str());
                        ++unequal;
                    }
                }
                std::printf("EXPORT_VERIFY against a Flight reader made on one thread: %zu sections, %zu differ\n", ref.all().size(), unequal);
            }
#ifdef BCU_TREE_EXPORT
            // The Field reader is made for its surface fits alone (no locators, no lamps' maps): the fits are those of a Field reader made whole.
            {
                std::map<std::string, std::string> keys = given_;
                keys["reader"] = "field";
                keys["push"] = "0";
                const ReadKeys rk_whole = make_read_keys(keys);
                const ReadInputs whole_inputs = make_read_inputs(rf_, rk_whole, false);
                const ReadOptions whole_options = make_read_options(rf_, rk_whole);
                Reader whole(rf_.carrier(), whole_inputs, whole_options);
                whole.build_gather(rf_.camera);
                Ctx other = ctx_;
                xport::Access::surface(whole, &other.surface_field);
                Sink s1, s2;
                walk_surface(s1, ctx_);
                walk_surface(s2, other);
                std::size_t bad = s1.all().size() == s2.all().size() ? 0 : 1;
                for (std::size_t i = 0; i < std::min(s1.all().size(), s2.all().size()); ++i) {
                    const bcu::Buf& a = *s1.all()[i];
                    const bcu::Buf& b = *s2.all()[i];
                    if (a.name != b.name || a.size_bytes() != b.size_bytes() || (a.size_bytes() != 0 && std::memcmp(a.data(), b.data(), a.size_bytes()) != 0)) {
                        ++bad;
                    }
                }
                std::printf("EXPORT_VERIFY surface sections of the surface-only Field reader against a whole one: %zu sections, %zu differ\n", s1.all().size(), bad);
            }
#endif
        }
        const auto t0 = std::chrono::steady_clock::now();
        bcu::write_container(path, sink);
        times_.write = since_ms(t0);
        times_.sections = sink.all().size();
        return times_.sections;
    }

}  // namespace exporter
