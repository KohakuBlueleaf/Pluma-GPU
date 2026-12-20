// lamp_probe SCENE REPS MODE...: the frame of a scene is built once; then the two stages "lamp end" and "read maps" are run
// REPS times in each MODE (host: the host stages with the read2 switches off by the program; pr2: the stages as the environment
// switches make them; device: with BOLT_LAMP_DEVICE=1), each stage timed, and the products of the first run of every mode are
// compared with those of the first mode (integers and decisions equal, values by their largest relative difference).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "apps/common/entry.hpp"
#include "apps/common/read_frame.hpp"
#include "backend/read/read2.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "lamp_device.hpp"
#include <cuda_runtime.h>

using namespace bolt;
using namespace bolt::setup;
using Clock = std::chrono::steady_clock;

namespace {

    struct Snapshot {
        std::vector<std::pair<std::string, std::vector<Colour>>> vectors;
        LampLedger ledger;
        LampSequences sequences;
        std::vector<SourceCarrier> carriers;
        LampShares shares;
        std::vector<LampSide::LightMap> maps;
        std::vector<std::shared_ptr<const lamp_device::ResidentMap>> resident;
        double lamp_ms = 0, maps_ms = 0;
    };

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    }

    struct Diff {
        long compared = 0, different = 0;
        double largest = 0.0;
        void add(Real a, Real b) {
            ++compared;
            if (a == b) {
                return;
            }
            ++different;
            const double scale = std::max(std::fabs(static_cast<double>(a)), std::fabs(static_cast<double>(b)));
            if (scale > 0) {
                largest = std::max(largest, std::fabs(static_cast<double>(a) - static_cast<double>(b)) / scale);
            }
        }
        void add(Colour a, Colour b) {
            add(a.x, b.x);
            add(a.y, b.y);
            add(a.z, b.z);
        }
    };

    bool same_v(Vec3 a, Vec3 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // Maps: decisions and integers equal; the values' differences counted apart.
    struct MapDiff {
        long hits = 0, hit_integers = 0, hit_values = 0, cells = 0, cell_different = 0, crossings = 0, crossing_integers = 0,
             crossing_values = 0, structure = 0;
        Diff values;
    };

    void compare_maps(const std::vector<LampSide::LightMap>& a, const std::vector<LampSide::LightMap>& b, MapDiff& d) {
        if (a.size() != b.size()) {
            ++d.structure;
            return;
        }
        for (std::size_t m = 0; m < a.size(); ++m) {
            const PencilMap& x = a[m].map;
            const PencilMap& y = b[m].map;
            if (a[m].cell != b[m].cell || a[m].pencil != b[m].pencil || a[m].source_pencil != b[m].source_pencil ||
                x.hits.size() != y.hits.size() || x.component != y.component || x.unlent_cells != y.unlent_cells ||
                x.origin_cell != y.origin_cell || x.crossing_first != y.crossing_first ||
                x.crossing_list.size() != y.crossing_list.size()) {
                ++d.structure;
                continue;
            }
            for (std::size_t w = 0; w < x.hits.size(); ++w) {
                const int width = x.pencil.views[w].width;
                for (std::size_t p = 0; p < x.hits[w].size(); ++p) {
                    const PencilHit& h = x.hits[w][p];
                    const PencilHit& g = y.hits[w][p];
                    ++d.hits;
                    if (h.kind != g.kind || h.cell != g.cell || h.key_known != g.key_known || h.key != g.key ||
                        h.side != g.side) {
                        ++d.hit_integers;
                    } else if (h.distance != g.distance || !same_v(h.normal, g.normal) || !same_v(h.unresolved, g.unresolved)) {
                        ++d.hit_values;
                        d.values.add(h.distance, g.distance);
                    }
                    const PencilCell& c = x.cells[w].at(static_cast<int>(p % width), static_cast<int>(p / width));
                    const PencilCell& e = y.cells[w].at(static_cast<int>(p % width), static_cast<int>(p / width));
                    ++d.cells;
                    bool same = c.count == e.count && c.overflow == e.overflow && c.partial == e.partial &&
                                c.groups == e.groups && c.group_overflow == e.group_overflow;
                    for (int k = 0; same && k < c.count; ++k) {
                        same = same_v(c.plane[k].normal, e.plane[k].normal) && c.plane[k].offset == e.plane[k].offset &&
                               c.plane[k].covered == e.plane[k].covered && c.plane[k].cover == e.plane[k].cover &&
                               c.plane[k].varies == e.plane[k].varies;
                    }
                    for (int k = 0; same && k < c.groups; ++k) {
                        same = c.group[k].component == e.group[k].component && c.group[k].open == e.group[k].open &&
                               c.group[k].sheets == e.group[k].sheets && c.group[k].nearest == e.group[k].nearest &&
                               c.group[k].farthest == e.group[k].farthest;
                    }
                    d.cell_different += same ? 0 : 1;
                }
                for (std::size_t i = 0; w < x.crossing_list.size() && i < x.crossing_list[w].size(); ++i) {
                    const PencilCrossing& c = x.crossing_list[w][i];
                    const PencilCrossing& e = y.crossing_list[w][i];
                    ++d.crossings;
                    if (c.cell != e.cell || c.face != e.face || c.entering != e.entering) {
                        ++d.crossing_integers;
                    } else if (c.distance != e.distance || c.st.x != e.st.x || c.st.y != e.st.y) {
                        ++d.crossing_values;
                        d.values.add(c.distance, e.distance);
                    }
                }
            }
        }
    }

    long lattice_points(const std::vector<LampSide::LightMap>& maps) {
        long n = 0;
        for (const auto& m : maps) {
            for (const auto& v : m.map.pencil.views) {
                n += static_cast<long>(v.width) * v.height;
            }
        }
        return n;
    }

    // The container's arrays of one view, made from the host's map as the exporter makes them (export/walk_lights.cpp), and the same read
    // back from the card: equal to the bit.
    struct Plain {
        std::vector<int> hit_cell, hit_i, cell_i, plane_first{0}, plane_i, group_first{0}, group_i, component;
        std::vector<std::uint64_t> hit_key;
        std::vector<float> hit_f, plane_f, group_f;
    };

    Plain from_host(const PencilMap& m, std::size_t v) {
        Plain a;
        for (const PencilHit& h : m.hits[v]) {
            a.hit_cell.push_back(h.cell);
            a.hit_i.insert(a.hit_i.end(), {int(h.kind), h.key_known ? 1 : 0, h.side});
            a.hit_key.push_back(h.key);
            a.hit_f.insert(a.hit_f.end(),
                           {h.unresolved.x, h.unresolved.y, h.unresolved.z, h.distance, h.normal.x, h.normal.y, h.normal.z});
        }
        a.component = m.component[v];
        const PencilCells& cells = m.cells[v];
        for (int j = 0; j < cells.height; ++j) {
            for (int i = 0; i < cells.width; ++i) {
                const PencilCell& q = cells.at(i, j);
                a.cell_i.insert(a.cell_i.end(),
                                {q.partial ? 1 : 0, int(q.count), q.overflow ? 1 : 0, q.group_overflow ? 1 : 0, int(q.groups)});
                for (int k = 0; k < q.count; ++k) {
                    a.plane_f.insert(a.plane_f.end(), {q.plane[k].normal.x, q.plane[k].normal.y, q.plane[k].normal.z,
                                                       q.plane[k].offset, q.plane[k].cover});
                    a.plane_i.insert(a.plane_i.end(), {q.plane[k].covered ? 1 : 0, q.plane[k].varies ? 1 : 0});
                }
                a.plane_first.push_back(static_cast<int>(a.plane_i.size() / 2));
                for (int k = 0; k < q.groups; ++k) {
                    a.group_f.insert(a.group_f.end(), {q.group[k].nearest, q.group[k].farthest});
                    a.group_i.insert(a.group_i.end(), {q.group[k].component, q.group[k].open ? 1 : 0, int(q.group[k].sheets)});
                }
                a.group_first.push_back(static_cast<int>(a.group_i.size() / 3));
            }
        }
        return a;
    }

    template <class T> std::vector<T> down(const T* p, std::size_t n) {
        std::vector<T> v(n);
        if (n) {
            if (cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
                throw std::runtime_error("lamp_probe: cannot read a resident map back");
            }
        }
        return v;
    }

    Plain from_device(const lamp_device::ViewResident& r) {
        Plain a;
        const std::size_t n = static_cast<std::size_t>(r.points);
        a.hit_cell = down(r.hit_cell, n);
        a.hit_i = down(r.hit_i, 3 * n);
        a.hit_key = down(r.hit_key, n);
        a.hit_f = down(r.hit_f, 7 * n);
        a.cell_i = down(r.cell_i, 5 * n);
        a.plane_first = down(r.plane_first, n + 1);
        a.plane_f = down(r.plane_f, 5 * static_cast<std::size_t>(r.planes));
        a.plane_i = down(r.plane_i, 2 * static_cast<std::size_t>(r.planes));
        a.group_first = down(r.group_first, n + 1);
        a.group_f = down(r.group_f, 2 * static_cast<std::size_t>(r.groups));
        a.group_i = down(r.group_i, 3 * static_cast<std::size_t>(r.groups));
        a.component = down(r.component, static_cast<std::size_t>(r.triangles));
        return a;
    }

    template <class T> bool bits(const std::vector<T>& a, const std::vector<T>& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }

    void check_resident(const Snapshot& device, const Snapshot& host) {
        long views = 0, wrong = 0, points = 0, missing = 0;
        std::size_t bytes = 0;
        for (const auto& r : device.resident) {
            const LampSide::LightMap* found = nullptr;
            for (const auto& m : host.maps) {
                if (m.cell == r->cell && m.pencil == r->pencil) {
                    found = &m;
                }
            }
            if (!found || found->map.hits.size() != r->views.size()) {
                ++missing;
                continue;
            }
            for (std::size_t v = 0; v < r->views.size(); ++v) {
                const Plain h = from_host(found->map, v), d = from_device(r->views[v]);
                ++views;
                points += r->views[v].points;
                bytes += r->views[v].bytes;
                const bool same = bits(h.hit_cell, d.hit_cell) && bits(h.hit_i, d.hit_i) && bits(h.hit_key, d.hit_key) &&
                                  bits(h.hit_f, d.hit_f) && bits(h.cell_i, d.cell_i) && bits(h.plane_first, d.plane_first) &&
                                  bits(h.plane_f, d.plane_f) && bits(h.plane_i, d.plane_i) &&
                                  bits(h.group_first, d.group_first) && bits(h.group_f, d.group_f) &&
                                  bits(h.group_i, d.group_i) && bits(h.component, d.component);
                wrong += same ? 0 : 1;
            }
        }
        // The maps' triangle table and lmap.i against the host's.
        long tables = 0, tables_wrong = 0, lmap_wrong = 0;
        std::size_t table_bytes = 0;
        std::set<const void*> seen_tables;
        for (const auto& r : device.resident) {
            const LampSide::LightMap* found = nullptr;
            for (const auto& m : host.maps) {
                if (m.cell == r->cell && m.pencil == r->pencil) {
                    found = &m;
                }
            }
            if (!found) {
                continue;
            }
            lmap_wrong +=
                (r->mode != static_cast<int>(found->map.mode) || r->views.size() != found->map.hits.size() || !r->table) ? 1 : 0;
            if (r->table && seen_tables.insert(r->table.get()).second && found->map.triangle_index) {
                std::vector<std::pair<std::pair<int, std::uint64_t>, int>> sorted;
                for (const auto& e : *found->map.triangle_index) {
                    sorted.push_back({{e.first.cell, e.first.key}, e.second});
                }
                std::sort(sorted.begin(), sorted.end());
                std::vector<int> index, cell;
                std::vector<std::uint64_t> key;
                for (const auto& e : sorted) {
                    cell.push_back(e.first.first);
                    key.push_back(e.first.second);
                    index.push_back(e.second);
                }
                const auto& t = *r->table;
                ++tables;
                table_bytes += t.bytes;
                const std::size_t n = static_cast<std::size_t>(t.count);
                if (!(bits(index, down(t.index, n)) && bits(cell, down(t.cell, n)) && bits(key, down(t.key, n)))) {
                    ++tables_wrong;
                }
            }
        }
        std::printf("PROBE_TABLES tables=%ld bytes=%zu not_equal_to_the_hosts=%ld lmap_i_wrong=%ld\n", tables, table_bytes,
                    tables_wrong, lmap_wrong);
        std::printf("PROBE_RESIDENT maps=%zu views=%ld points=%ld bytes=%zu not_equal_to_the_hosts=%ld unmatched_maps=%ld\n",
                    device.resident.size(), views, points, bytes, wrong, missing);
    }

    int probe_main(int argc, char** argv) {
        if (argc < 4) {
            throw std::invalid_argument("lamp_probe SCENE REPS MODE... (modes: host, pr2, device, device_only)");
        }
        const int reps = std::max(1, std::stoi(argv[2]));
        const auto keys = make_read_keys({{"solve", "standard"}});
        ReadFrame rf;
        BoundSetup setup;
        build_read_frame(rf, argv[1], 480, 270, keys, false, false, nullptr, &setup);
        auto& frame = *rf.frame;
        const auto& cells = frame.cells();
        auto& p = frame.products;
        std::vector<char> chosen(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            chosen[i] =
                cells[i].geometry.has_region() && cells[i].declaration.gives != Gives::FIELD_ONLY && cells[i].rays.present();
        }
        p.make(product::KEPT_CELLS, std::move(chosen), "probe");
        const Stage* lamp = nullptr;
        const Stage* maps = nullptr;
        for (const Stage& s : setup.stages) {
            if (s.name == "lamp end") {
                lamp = &s;
            } else if (s.name == "read maps") {
                maps = &s;
            }
        }
        if (!lamp || !maps) {
            throw std::runtime_error("the frame has no lamp end or no read maps stage");
        }
        const Products base = p;
        std::vector<Snapshot> first;
        std::vector<std::string> names;
        for (int a = 3; a < argc; ++a) {
            const std::string mode = argv[a];
            if (mode != "host" && mode != "pr2" && mode != "device" && mode != "device_only") {
                throw std::invalid_argument("mode " + mode);
            }
            read2::reference = mode == "host";
            setenv("BOLT_LAMP_DEVICE", mode == "device" || mode == "device_only" ? "1" : "0", 1);
            setenv("BOLT_LAMP_DEVICE_HOST_MAPS", mode == "device_only" ? "0" : "1", 1);
            std::vector<double> lamp_ms, maps_ms;
            for (int r = 0; r < reps; ++r) {
                Products pc = base;
                StageContext ctx{cells, frame.scene(), frame.operators(), frame.carrier(), pc};
                StageCost cost_lamp, cost_maps;
                const auto t0 = Clock::now();
                lamp->run(ctx, cost_lamp);
                const auto t1 = Clock::now();
                maps->run(ctx, cost_maps);
                const auto t2 = Clock::now();
                lamp_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                maps_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
                std::printf("PROBE_RUN mode=%s rep=%d lamp_ms=%.3f maps_ms=%.3f\n", mode.c_str(), r, lamp_ms.back(),
                            maps_ms.back());
                if (r == 0) {
                    Snapshot s;
                    for (const char* name : {product::S, product::LAID_IN, product::LAMP_CROSSINGS, product::LAMP_INCIDENT,
                                             product::AFTER_FIRST, product::FIRST_EXIT, product::FIRST_BOUNDARY}) {
                        s.vectors.emplace_back(name, pc.get<std::vector<Colour>>(name));
                    }
                    s.ledger = pc.get<LampLedger>(product::LAMP_LEDGER);
                    s.sequences = pc.get<LampSequences>(product::LAMP_SEQUENCES);
                    s.carriers = pc.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS);
                    s.shares = pc.get<LampShares>(product::LAMP_SHARES);
                    if (pc.has(product::LIGHT_MAPS)) {
                        s.maps = std::move(pc.get<std::vector<LampSide::LightMap>>(product::LIGHT_MAPS));
                    }
                    if (mode == "device" || mode == "device_only") {
                        s.resident = lamp_device::resident_maps();
                    }
                    first.push_back(std::move(s));
                    names.push_back(mode);
                    {
                        // The sources of the frame: the cells with a source, their carriers, and their declared pencils.
                        int sources = 0, rays = 0, field = 0, both = 0, pencils = 0, in_field = 0, emitters = 0, sky_constant = 0,
                            sky_mapped = 0, sky_cells = 0;
                        const auto& carriers = first.back().carriers;
                        for (int c = 0; c < frame.carrier().count(); ++c) {
                            const auto& cell = frame.carrier().cell(c);
                            sources += cell.source.present() ? 1 : 0;
                            const SourceCarrier k = carriers[static_cast<std::size_t>(c)];
                            rays += k == SourceCarrier::RAYS ? 1 : 0;
                            field += k == SourceCarrier::FIELD ? 1 : 0;
                            both += k == SourceCarrier::BOTH ? 1 : 0;
                            pencils += static_cast<int>(cell.source.pencils.size());
                            for (const auto& sp : cell.source.pencils) {
                                in_field += sp.in_field ? 1 : 0;
                            }
                            emitters += cell.source.emitter_groups.empty() ? 0 : 1;
                            for (const auto& e : cell.source.sky_environments) {
                                (e.kind == SkyEnvironment::Kind::CONSTANT ? sky_constant : sky_mapped) += 1;
                            }
                            sky_cells += cell.source.sky ? 1 : 0;
                        }
                        std::printf(
                            "PROBE_SOURCES mode=%s cells=%d with_source=%d carried_by_rays=%d by_field=%d by_both=%d "
                            "declared_pencils=%d "
                            "pencils_in_field=%d cells_with_emitter_groups=%d sky_cells=%d sky_constant=%d sky_mapped=%d\n",
                            mode.c_str(), frame.carrier().count(), sources, rays, field, both, pencils, in_field, emitters,
                            sky_cells, sky_constant, sky_mapped);
                    }
                    const auto& l = first.back().ledger;
                    std::size_t nonzero = 0;
                    for (const Colour& c : first.back().vectors[0].second) {
                        nonzero += (c.x != 0 || c.y != 0 || c.z != 0);
                    }
                    std::printf("PROBE_COUNTS mode=%s unknowns=%zu S_nonzero=%zu lines=%ld pilot_lines=%ld steps=%ld events=%ld "
                                "pencil_points=%ld crossings=%ld maps=%zu lattice_points=%ld\n",
                                mode.c_str(), first.back().vectors[0].second.size(), nonzero, l.lines, l.pilot_lines, l.steps,
                                l.events, l.pencil_points, l.crossings, first.back().maps.size(),
                                lattice_points(first.back().maps));
                }
            }
            std::printf("PROBE_MEDIAN mode=%s reps=%d lamp_ms=%.3f maps_ms=%.3f both_ms=%.3f first_lamp_ms=%.3f "
                        "first_maps_ms=%.3f\n",
                        mode.c_str(), reps, median(lamp_ms), median(maps_ms), median(lamp_ms) + median(maps_ms), lamp_ms[0],
                        maps_ms[0]);
        }
        for (std::size_t k = 1; k < first.size(); ++k) {
            const Snapshot& a = first[k];
            const Snapshot& b = first[0];
            for (std::size_t v = 0; v < a.vectors.size(); ++v) {
                Diff d;
                if (a.vectors[v].second.size() != b.vectors[v].second.size()) {
                    std::printf("PROBE_DIFF %s vs %s %s size %zu %zu\n", names[k].c_str(), names[0].c_str(),
                                a.vectors[v].first.c_str(), a.vectors[v].second.size(), b.vectors[v].second.size());
                    continue;
                }
                for (std::size_t i = 0; i < a.vectors[v].second.size(); ++i) {
                    d.add(a.vectors[v].second[i], b.vectors[v].second[i]);
                }
                std::printf("PROBE_DIFF %s vs %s %s values=%ld different=%ld largest_relative=%.3g\n", names[k].c_str(),
                            names[0].c_str(), a.vectors[v].first.c_str(), d.compared, d.different, d.largest);
            }
            const auto& la = a.ledger;
            const auto& lb = b.ledger;
            const bool ledger_integers = la.lines == lb.lines && la.steps == lb.steps && la.events == lb.events &&
                                         la.passes == lb.passes && la.pilot_lines == lb.pilot_lines &&
                                         la.pencil_points == lb.pencil_points && la.crossings == lb.crossings &&
                                         la.pencil_fallbacks == lb.pencil_fallbacks && la.quads == lb.quads &&
                                         la.drawn == lb.drawn && la.line_draws == lb.line_draws;
            Diff led;
            for (auto f : {&LampLedger::emitted, &LampLedger::sink, &LampLedger::absorbed, &LampLedger::cut, &LampLedger::lost,
                           &LampLedger::s_field, &LampLedger::s_rows, &LampLedger::s_exits, &LampLedger::laid_in}) {
                led.add(la.*f, lb.*f);
            }
            std::printf("PROBE_DIFF %s vs %s ledger integers_equal=%d power largest_relative=%.3g different=%ld\n",
                        names[k].c_str(), names[0].c_str(), int(ledger_integers), led.largest, led.different);
            std::printf(
                "PROBE_DIFF %s vs %s carriers_equal=%d sequences_equal=%d shares_equal=%d\n", names[k].c_str(), names[0].c_str(),
                int(a.carriers == b.carriers),
                int(a.sequences.sequences == b.sequences.sequences && a.sequences.landings.size() == b.sequences.landings.size()),
                int(a.shares.r == b.shares.r));
            if (names[k] == "device" || names[k] == "device_only") {
                check_resident(a, b);
            }
            if (names[k] == "device_only") {
                std::printf("PROBE_DIFF device_only: the host's copy of the maps is not made (the card's alone), not compared\n");
                continue;
            }
            MapDiff md;
            compare_maps(a.maps, b.maps, md);
            std::printf("PROBE_DIFF %s vs %s maps=%zu structure=%ld hits=%ld hit_integers=%ld hit_values=%ld cells=%ld "
                        "cell_different=%ld crossings=%ld crossing_integers=%ld crossing_values=%ld largest_relative=%.3g\n",
                        names[k].c_str(), names[0].c_str(), a.maps.size(), md.structure, md.hits, md.hit_integers, md.hit_values,
                        md.cells, md.cell_different, md.crossings, md.crossing_integers, md.crossing_values, md.values.largest);
        }
        std::printf("PROBE_DEVICE_MEMORY counted_peak_bytes=%zu budget_bytes=%zu\n", lamp_device::peak_bytes(),
                    lamp_device::budget_bytes());
        std::fflush(nullptr);
        std::_Exit(0);
    }

}  // namespace

int main(int argc, char** argv) {
    return run_program(probe_main, argc, argv);
}
