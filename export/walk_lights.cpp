// The light maps of the reader (backend/read/lights.hpp): per cell and lamp pencil the visibility map the direct
// term looks up, the edge fields, the bins, the support, the excluded bounds.
#include "walk.hpp"

#include <algorithm>
#include <parallel/algorithm>
#include <cuda_runtime.h>
#include <unordered_map>
#include <map>

#include "bolt/backend/pencil/visibility_map.hpp"

namespace exporter {

    namespace {
        // The view `v` of the map (`cell`, `pencil`) on the card, if the lamp end kept every view of every read map there (else none: all the maps are walked from the host's).
        const ViewOnCard* on_card(const Ctx& c, int cell, int pencil, std::size_t v) {
            for (const auto& m : c.device_maps) {
                if (m.cell == cell && m.pencil == pencil) {
                    return v < m.views.size() ? &m.views[v] : nullptr;
                }
            }
            return nullptr;
        }
    }  // namespace

    // The light maps are four walks (the sections of each are its own, in the order they were declared in when it was one): the lamps' globals and bins, the maps' tables and views and hits, the lattice cells
    // (most of the values), and the edge fields; they run side by side.
    void walk_lights_bins(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const bolt::xport::LightsV& L = c.lights;
        const std::string ls = "backend/read/lights.hpp LightMaps";
        const std::string ps = "backend/pencil/visibility_map.hpp";
        Buf& li = s.sec("light.i", Type::I32, 3, D("1", "edge_ramp patch_split complete_support", "", "", ls + "::edge_ramp_, patch_split_, complete_support_"));
        li.i(L.edge_ramp);
        li.i(L.patch_split);
        li.i(L.complete_support);
        Buf& lm = s.sec("light.mapped", Type::U8, 1, D("[cells]", "1: the cell has light maps", "", "", ls + "::mapped_"));
        for (int k = 0; k < N; ++k) {
            lm.i(static_cast<std::size_t>(k) < L.mapped.size() && L.mapped[static_cast<std::size_t>(k)] ? 1 : 0);
        }
        Buf& lc = s.sec("light.mapped_cells", Type::I32, 1, D("[mapped cells]", "the mapped cells, in the order the direct term visits them", "", "", ls + "::cells_", Ref::INDEX, "cell.i"));
        for (const int x : L.mapped_cells) {
            lc.i(x);
        }
        Buf& pb = s.sec("light.pencil_base", Type::I64, 1, D("[cells + 1]", "the first pencil number (global) of each cell's pencils", "", "", ls + "::pencil_base_"));
        for (const std::size_t x : L.pencil_base) {
            pb.i(static_cast<long long>(x));
        }
        Buf& pt = s.sec("light.pencil_total", Type::I64, 1, D("1", "the number of pencils over all cells", "", "", ls + "::pencil_total_"));
        pt.i(static_cast<long long>(L.pencil_total));
        Buf& os = s.sec("light.opaque_support", Type::F32, 9, D("[triangles]", "the corners of the opaque support triangles", "m", "world", ls + "::opaque_support_"));
        for (const auto& t : L.opaque_support) {
            for (const auto& v : t) {
                os.v3(v);
            }
        }
        Buf& sb = s.sec("light.support_boxes", Type::F32, 6, D("[boxes]", "lo(3) hi(3) of the support boxes", "m", "world", ls + "::support_boxes_"));
        for (const auto& b : L.support_boxes) {
            sb.v3(b[0]);
            sb.v3(b[1]);
        }
        Buf& ex = s.sec("light.excluded", Type::F32, 4, D("[bounds]", "centre(3) radius of the bounds excluded from the support", "m", "world", ls + "::excluded_"));
        for (const auto& b : L.excluded) {
            ex.v3(b.first);
            ex.f(b.second);
        }
        Flat bi(s, "bin.i", Type::I32, 5, "[bins]", "group neighbour(3) shaped (-1: none) of the lamp's bins of the cell", "", "", ls + "::Bin");
        Buf& bf = s.sec("bin.f", Type::F32, 9, D("[bins]", "vertex(3x3) of the bin's triangle", "m", "world", ls + "::Bin::vertex"));
        Flat tk(s, "lighttri.key", Type::U64, 1, "[triangles]", "the cell's triangle key, ascending", "", "", ls + "::triangle_of_");
        Buf& tx = s.sec("lighttri.index", Type::I32, 1, D("[triangles]", "the triangle's number in the cell's opaque list", "", "", ls + "::triangle_of_"));
        for (int k = 0; k < N; ++k) {
            if (static_cast<std::size_t>(k) < L.bins.size()) {
                for (const auto& b : L.bins[static_cast<std::size_t>(k)]) {
                    bi.items().i(b.group);
                    for (const int n : b.neighbour) {
                        bi.items().i(n);
                    }
                    bi.items().i(b.shaped);
                    for (const auto& v : b.vertex) {
                        bf.v3(v);
                    }
                }
            }
            bi.end_cell();
            if (static_cast<std::size_t>(k) < L.triangle_of.size()) {
                for (const auto& e : L.triangle_of[static_cast<std::size_t>(k)]) {
                    tk.items().u64(e.first);
                    tx.i(e.second);
                }
            }
            tk.end_cell();
        }
    }

    void walk_lights_maps(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const bolt::xport::LightsV& L = c.lights;
        const std::string ls = "backend/read/lights.hpp LightMaps";
        const std::string ps = "backend/pencil/visibility_map.hpp";
        // Maps by (cell, pencil).
        Flat mi(s, "lmap.i", Type::I32, 4, "[maps]", "pencil(index in the cell's pencil list) mode(0 lines,1 raster) views table(the triangle table of the map, -1 none)", "", "", ps + " PencilMap");
        Lists origin(s, "lmap.origin_cell", Type::I32, 1, "lmap.i", "[items]", "the cell that holds the view's origin strictly (a perspective view), -1 else: one value a view", "", "", ps + " PencilMap::origin_cell", Ref::INDEX_OR_NEG, "cell.i");
        Lists unlent(s, "lmap.unlent", Type::I32, 1, "lmap.i", "[items]", "cells that hold content and do not lend triangles", "", "", ps + " PencilMap::unlent_cells", Ref::INDEX, "cell.i");
        // The triangle tables: one table is shared by the maps that have it (PencilMap::triangle_index is a shared pointer), written once.
        Buf& tsize = s.sec("ltri.size", Type::I32, 1, D("[tables]", "the number of triangles of each table", "", "", ps + " PencilMap::triangle_index"));
        Lists tri(s, "ltri.index", Type::I32, 1, "ltri.size", "[items]", "triangle number, ordered by (cell, key)", "", "", ps + " PencilMap::triangle_index");
        Buf& tcell = s.sec("ltri.cell", Type::I32, 1, D("[items]", "the triangle's cell (same rows as ltri.index)", "", "", ps + " PencilTriangleId::cell", Ref::INDEX, "cell.i"));
        Buf& tkey = s.sec("ltri.key", Type::U64, 1, D("[items]", "the triangle's key in its cell (same rows)", "", "", ps + " PencilTriangleId::key"));
        std::unordered_map<const void*, int> table_of;
        // Views by map.
        Lists vw(s, "lview.f", Type::F32, 16, "lmap.i", "[views]", "origin(3) forward(3) ax(3) ay(3) b_lo b_hi shift_a shift_b", "m", "world", "backend/pencil/pencil.hpp PencilView");
        Buf& vi = s.sec("lview.i", Type::I32, 5, D("[views]", "kind(0 perspective,1 parallel) width height border keep_present", "", "", "pencil.hpp PencilView"));
        Lists keep(s, "lview.keep", Type::U8, 1, "lview.f", "[items]", "the view's keep mask (width x height), empty: keep all", "", "", "pencil.hpp PencilView::keep");
        // A component list is written once: the views that have the same one point to it (lview.component.of).
        Buf& comp_src = s.sec("lview.component.src", Type::I32, 1, D("[distinct component lists]", "the first view that has the list", "", "", ps + " PencilMap::component", Ref::INDEX, "lview.i"));
        Lists comp(s, "lview.component", Type::I32, 1, "lview.component.src", "[items]", "the connected same-facing component of each lent triangle (-1: edge-on to the origin), triangles in the order of the carrier's cells and their lent triangles (the order of ltri.index); one list for each distinct content", "", "", ps + " PencilMap::component");
        Buf& comp_of = s.sec("lview.component.of", Type::I32, 1, D("[views]", "the list of lview.component the view has", "", "", ps + " PencilMap::component", Ref::INDEX, "lview.component.src"));
        std::map<std::vector<int>, int> comp_seen;
        int view_count = 0;
        Lists hc(s, "lhit.cell", Type::I32, 1, "lview.f", "[lattice points]", "the cell the line met first (-1: none)", "", "", ps + " PencilHit::cell", Ref::INDEX_OR_NEG, "cell.i");
        Buf& hi = s.sec("lhit.i", Type::I32, 3, D("[lattice points]", "kind(0 none,1 surface,2 absorbed,3 turned,4 emitter,5 unresolved) key_known side", "", "", ps + " PencilHit"));
        Buf& hk = s.sec("lhit.key", Type::U64, 1, D("[lattice points]", "the surface's key in its cell", "", "", ps + " PencilHit::key"));
        Buf& hf = s.sec("lhit.f", Type::F32, 7, D("[lattice points]", "unresolved(3) distance normal(3)", "m", "world", ps + " PencilHit"));
        for (int k = 0; k < N; ++k) {
            if (static_cast<std::size_t>(k) < L.maps.size()) {
                for (std::size_t p = 0; p < L.maps[static_cast<std::size_t>(k)].size(); ++p) {
                    const auto* map = static_cast<const bolt::PencilMap*>(L.maps[static_cast<std::size_t>(k)][p]);
                    if (map == nullptr) {
                        continue;
                    }
                    mi.items().i(static_cast<long long>(p));
                    mi.items().i(static_cast<int>(map->mode));
                    mi.items().i(static_cast<long long>(map->pencil.views.size()));
                    int table = -1;
                    if (map->triangle_index) {
                        const auto found = table_of.find(map->triangle_index.get());
                        if (found != table_of.end()) {
                            table = found->second;
                        } else {
                            table = static_cast<int>(table_of.size());
                            table_of.emplace(map->triangle_index.get(), table);
                            std::vector<std::pair<std::pair<int, std::uint64_t>, int>> sorted;
                            for (const auto& e : *map->triangle_index) {
                                sorted.push_back({{e.first.cell, e.first.key}, e.second});
                            }
                            __gnu_parallel::sort(sorted.begin(), sorted.end());  // (keys are distinct: the order is the one sort makes)
                            for (const auto& e : sorted) {
                                tri.items().i(e.second);
                                tcell.i(e.first.first);
                                tkey.u64(e.first.second);
                            }
                            tri.end();
                            tsize.i(static_cast<long long>(sorted.size()));
                        }
                    }
                    mi.items().i(table);
                    for (const int x : map->origin_cell) {
                        origin.items().i(x);
                    }
                    origin.end();
                    for (const int x : map->unlent_cells) {
                        unlent.items().i(x);
                    }
                    unlent.end();
                    for (std::size_t v = 0; v < map->pencil.views.size(); ++v) {
                        const bolt::PencilView& view = map->pencil.views[v];
                        vw.items().v3(view.origin);
                        vw.items().v3(view.forward);
                        vw.items().v3(view.ax);
                        vw.items().v3(view.ay);
                        vw.items().f(view.b_lo);
                        vw.items().f(view.b_hi);
                        vw.items().f(view.shift_a);
                        vw.items().f(view.shift_b);
                        vi.i(static_cast<int>(view.kind));
                        vi.i(view.width);
                        vi.i(view.height);
                        vi.i(view.border ? 1 : 0);
                        vi.i(view.keep ? 1 : 0);
                        if (view.keep) {
                            for (const char x : *view.keep) {
                                keep.items().i(x ? 1 : 0);
                            }
                        }
                        keep.end();
                        {
                            const std::vector<int> empty;
                            const std::vector<int>& list = v < map->component.size() ? map->component[v] : empty;
                            const auto found = comp_seen.find(list);
                            if (found == comp_seen.end()) {
                                comp_seen.emplace(list, static_cast<int>(comp_seen.size()));
                                comp_src.i(view_count);
                                comp.items().append_int(list.data(), list.size());
                                comp.end();
                                comp_of.i(static_cast<int>(comp_seen.size()) - 1);
                            } else {
                                comp_of.i(found->second);
                            }
                            ++view_count;
                        }
                        // The faces the lines cross are the lamp end's (freed before the read); a map that still has them is refused.
                        if (v < map->crossing_list.size() && !map->crossing_list[v].empty()) {
                            throw std::runtime_error("a light map that still holds the faces its lines cross is not exported (the read does not use them)");
                        }
                        if (const ViewOnCard* card = on_card(c, k, static_cast<int>(p), v)) {
                            // (the lamp end made this view's hits on the card, in the container's layout: handed over as they are)
                            const auto n = static_cast<std::size_t>(card->points);
                            hc.items().add_device(card->hit_cell, n * 4, card->owner);
                            hi.add_device(card->hit_i, n * 12, card->owner);
                            hk.add_device(card->hit_key, n * 8, card->owner);
                            hf.add_device(card->hit_f, n * 28, card->owner);
                        } else if (v < map->hits.size()) {
                            for (const auto& h : map->hits[v]) {
                                hc.items().i(h.cell);
                                const int kinds[3] = {static_cast<int>(h.kind), h.key_known ? 1 : 0, h.side};
                                hi.append_int(kinds, 3);
                                hk.u64(h.key);
                                const float where[7] = {h.unresolved.x, h.unresolved.y, h.unresolved.z, h.distance, h.normal.x, h.normal.y, h.normal.z};
                                hf.append_f32(where, 7);
                            }
                        }
                        hc.end();
                    }
                    vw.end();
                }
            }
            mi.end_cell();
        }
    }


    void walk_lights_cells(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const bolt::xport::LightsV& L = c.lights;
        const std::string ls = "backend/read/lights.hpp LightMaps";
        const std::string ps = "backend/pencil/visibility_map.hpp";
        Lists pc(s, "lcell.i", Type::I32, 5, "lview.f", "[lattice cells]", "partial count overflow group_overflow groups of the lattice cell (row-major in the view)", "", "", ps + " PencilCell");
        Lists plf(s, "lcell.plane.f", Type::F32, 5, "lcell.i", "[planes]", "normal(3) offset cover of the planes of lent triangles that reach the lattice cell (count of them)", "m", "world", ps + " PencilCell::Plane");
        Buf& pli = s.sec("lcell.plane.i", Type::I32, 2, D("[planes]", "covered varies (same rows as lcell.plane.f)", "", "", ps + " PencilCell::Plane"));
        Lists grf(s, "lcell.group.f", Type::F32, 2, "lcell.i", "[groups]", "nearest farthest of the surface groups of the lattice cell (groups of them)", "m", "world", ps + " PencilCell::Group");
        Buf& gri = s.sec("lcell.group.i", Type::I32, 3, D("[groups]", "component open sheets (same rows as lcell.group.f)", "", "", ps + " PencilCell::Group"));
        int plane_base = 0, group_base = 0;
        for (int k = 0; k < N; ++k) {
            if (static_cast<std::size_t>(k) < L.maps.size()) {
                for (std::size_t p = 0; p < L.maps[static_cast<std::size_t>(k)].size(); ++p) {
                    const auto* map = static_cast<const bolt::PencilMap*>(L.maps[static_cast<std::size_t>(k)][p]);
                    if (map == nullptr) {
                        continue;
                    }
                    for (std::size_t v = 0; v < map->pencil.views.size(); ++v) {
                        if (const ViewOnCard* card = on_card(c, k, static_cast<int>(p), v)) {
                            // (the cells' records made on the card in the container's layout: the big arrays are handed over; the offsets of the lists, which count over every view, are made here)
                            const auto n = static_cast<std::size_t>(card->points);
                            pc.items().add_device(card->cell_i, n * 20, card->owner);
                            plf.items().add_device(card->plane_f, static_cast<std::size_t>(card->planes) * 20, card->owner);
                            pli.add_device(card->plane_i, static_cast<std::size_t>(card->planes) * 8, card->owner);
                            grf.items().add_device(card->group_f, static_cast<std::size_t>(card->groups) * 8, card->owner);
                            gri.add_device(card->group_i, static_cast<std::size_t>(card->groups) * 12, card->owner);
                            std::vector<int> pfirst(n + 1), gfirst(n + 1);
                            cudaMemcpy(pfirst.data(), card->plane_first, (n + 1) * sizeof(int), cudaMemcpyDeviceToHost);
                            cudaMemcpy(gfirst.data(), card->group_first, (n + 1) * sizeof(int), cudaMemcpyDeviceToHost);
                            std::vector<int> pnext(n), gnext(n);
                            for (std::size_t j = 0; j < n; ++j) {
                                pnext[j] = plane_base + pfirst[j + 1];
                                gnext[j] = group_base + gfirst[j + 1];
                            }
                            plf.first().append_int(pnext.data(), n);
                            grf.first().append_int(gnext.data(), n);
                            plane_base += pfirst[n];
                            group_base += gfirst[n];
                        } else if (v < map->cells.size() && map->cells[v].width > 0) {
                            const bolt::PencilCells& cells = map->cells[v];
                            for (int j = 0; j < cells.height; ++j) {
                                for (int i = 0; i < cells.width; ++i) {
                                    const bolt::PencilCell& q = cells.at(i, j);
                                    // (a row at a time: the values go into the sections as one copy)
                                    const int row[5] = {q.partial ? 1 : 0, q.count, q.overflow ? 1 : 0, q.group_overflow ? 1 : 0, q.groups};
                                    pc.items().append_int(row, 5);
                                    for (int a = 0; a < q.count; ++a) {
                                        const float plane[5] = {q.plane[a].normal.x, q.plane[a].normal.y, q.plane[a].normal.z, q.plane[a].offset, q.plane[a].cover};
                                        plf.items().append_f32(plane, 5);
                                        const int flags[2] = {q.plane[a].covered ? 1 : 0, q.plane[a].varies ? 1 : 0};
                                        pli.append_int(flags, 2);
                                    }
                                    plf.end();
                                    for (int a = 0; a < q.groups; ++a) {
                                        const float span[2] = {q.group[a].nearest, q.group[a].farthest};
                                        grf.items().append_f32(span, 2);
                                        const int group[3] = {q.group[a].component, q.group[a].open ? 1 : 0, q.group[a].sheets};
                                        gri.append_int(group, 3);
                                    }
                                    grf.end();
                                }
                            }
                        }
                        pc.end();
                    }
                }
            }
        }
    }

    void walk_lights_edges(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const bolt::xport::LightsV& L = c.lights;
        const std::string ls = "backend/read/lights.hpp LightMaps";
        const std::string ps = "backend/pencil/visibility_map.hpp";
        // Edge fields by (cell, pencil, view).
        Buf& ek = s.sec("ledge.key", Type::I32, 5, D("[edge fields]", "cell pencil view width height", "", "", ls + "::EdgeField"));
        Lists edx(s, "ledge.dx", Type::I16, 1, "ledge.key", "[items]", "the x offset (lattice cells, 16000: none) from each lattice cell to the nearest cell that has a 4-neighbour of another first meeting (row-major in the view)", "", "", ls + "::EdgeField::dx");
        Lists edy(s, "ledge.dy", Type::I16, 1, "ledge.key", "[items]", "the y offset of the same (same rows as ledge.dx)", "", "", ls + "::EdgeField::dy");
        Lists epa(s, "ledge.partner", Type::I32, 1, "ledge.key", "[items]", "the lattice cell (y * width + x of the same view) across the change next to the nearest such cell, -1: none (same rows as ledge.dx)", "", "", ls + "::EdgeField::partner");

        for (int k = 0; k < N; ++k) {
            if (static_cast<std::size_t>(k) < L.edges.size()) {
                const auto& per_pencil = L.edges[static_cast<std::size_t>(k)];
                for (std::size_t p = 0; p < per_pencil.size(); ++p) {
                    for (std::size_t v = 0; v < per_pencil[p].size(); ++v) {
                        const auto& e = per_pencil[p][v];
                        ek.i(k);
                        ek.i(static_cast<long long>(p));
                        ek.i(static_cast<long long>(v));
                        ek.i(e.width);
                        ek.i(e.height);
                        edx.items().append_int(e.dx.data(), e.dx.size());
                        edx.end();
                        edy.items().append_int(e.dy.data(), e.dy.size());
                        edy.end();
                        epa.items().append_int(e.partner.data(), e.partner.size());
                        epa.end();
                    }
                }
            }
        }
    }

    void walk_lights(Sink& s, const Ctx& c) {
        walk_lights_bins(s, c);
        walk_lights_maps(s, c);
        walk_lights_cells(s, c);
        walk_lights_edges(s, c);
    }

}  // namespace exporter
