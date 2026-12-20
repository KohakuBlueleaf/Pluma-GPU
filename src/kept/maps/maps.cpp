#include "maps.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/keyed.hpp"
#include <atomic>
#include <bit>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef BOLT_READ2_CUDA
#include "src/kept/field_read/read2_buffer.cuh"
#endif

namespace bolt::read2 {
    namespace {
#include "active.inc"
#include "crossings.inc"

        bool same(Vec3 a, Vec3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
#include "adjacency.inc"
        bool same(const PencilCell& a, const PencilCell& b) {
            if (a.count != b.count || a.overflow != b.overflow || a.partial != b.partial || a.groups != b.groups ||
                a.group_overflow != b.group_overflow)
                return false;
            for (int k = 0; k < a.count; ++k) {
                auto& x = a.plane[k];
                auto& y = b.plane[k];
                if (!same(x.normal, y.normal) || x.offset != y.offset || x.covered != y.covered || x.cover != y.cover ||
                    x.varies != y.varies)
                    return false;
            }
            for (int k = 0; k < a.groups; ++k) {
                auto& x = a.group[k];
                auto& y = b.group[k];
                if (x.component != y.component || x.open != y.open || x.sheets != y.sheets || x.nearest != y.nearest ||
                    x.farthest != y.farthest)
                    return false;
            }
            return true;
        }
        void compare(const PencilMap& a, const PencilMap& b) {
            if (*a.triangle_index != *b.triangle_index)
                ++map_errors;
            if (a.crossing_first != b.crossing_first || a.crossing_list.size() != b.crossing_list.size())
                ++map_errors;
            else
                for (size_t w = 0; w < a.crossing_list.size(); ++w) {
                    for (size_t i = 0; i < a.crossing_list[w].size(); ++i) {
                        const auto& x = a.crossing_list[w][i];
                        const auto& y = b.crossing_list[w][i];
                        if (x.cell != y.cell || x.face != y.face || x.entering != y.entering ||
                            x.distance != y.distance || x.st.x != y.st.x || x.st.y != y.st.y)
                            ++map_errors;
                    }
                }
            if (a.component != b.component || a.unlent_cells != b.unlent_cells || a.origin_cell != b.origin_cell)
                ++map_errors;
            for (size_t w = 0; w < a.hits.size(); ++w) {
                int width = a.pencil.views[w].width;
                for (size_t p = 0; p < a.hits[w].size(); ++p) {
                    const auto& x = a.hits[w][p];
                    const auto& y = b.hits[w][p];
                    if (x.kind != y.kind || x.cell != y.cell || x.key_known != y.key_known || x.key != y.key ||
                        x.side != y.side || x.distance != y.distance || !same(x.normal, y.normal) ||
                        !same(x.unresolved, y.unresolved) ||
                        !same(a.cells[w].at(p % width, p / width), b.cells[w].at(p % width, p / width)))
                        ++map_errors;
                }
            }
        }

        // The host version exercises the same per-point predicates and tile ordering without CUDA.
        void host_view(Raster& r, const View& v, const std::vector<char>& active, Real round, PencilHit* hits,
                       PencilCell* cells, std::vector<int>& component, PencilCounts& counts) {
            std::vector<Setup> setups(r.flat.size());
            std::vector<signed char> facing(r.flat.size());
#pragma omp parallel for schedule(static)
            for (size_t t = 0; t < r.flat.size(); ++t) {
                setups[t] = make_setup(v, r.flat[t]);
                facing[t] = setups[t].facing;
            }
            long found;
            std::vector<std::uint8_t> cut;
            component = components(r.adjacency, facing, &cut, &found);
            counts.components += found;
            const int nx = (v.width + 7) / 8;
            std::vector<std::vector<int>> bins(nx * ((v.height + 7) / 8));
            for (size_t t = 0; t < setups.size(); ++t) {
                auto& s = setups[t];
                if (!active[s.cell])
                    continue;
                ++counts.triangles_submitted;
                if (!s.valid) {
                    ++counts.triangles_set_aside;
                    continue;
                }
                s.comp = component[t];
                s.cut = cut[t];
                counts.points_tested += long(s.i1 - s.i0 + 1) * (s.j1 - s.j0 + 1);
                for (int j = s.j0 / 8; j <= s.j1 / 8; ++j)
                    for (int i = s.i0 / 8; i <= s.i1 / 8; ++i)
                        bins[j * nx + i].push_back(t);
            }
            long covered = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : covered)
            for (size_t k = 0; k < bins.size(); ++k) {
                int x = (k % nx) * 8, y = (k / nx) * 8;
                int n = 0;
                for (int t : bins[k]) {
                    const auto& s = setups[t];
                    for (int j = std::max(y, s.j0); j <= std::min(y + 7, s.j1); ++j)
                        for (int i = std::max(x, s.i0); i <= std::min(x + 7, s.i1); ++i) {
                            int p = j * v.width + i;
                            test(v, s, i, j, round, cells[p], hits[p], n);
                        }
                }
                covered += n;
            }
            counts.points_covered += covered;
        }
    }  // namespace

    void Raster::prepare(const Carrier& carrier, bool faces) {
        size_t count = 0;
        for (int c = 0; c < carrier.count(); ++c) {
            const auto& cell = carrier.cell(c);
            if (faces ? meets_at_face(cell) : holds_unlent_content(cell))
                unlent.push_back(c);
            if (lends_triangles(cell) && cell.geometry.has_region() && !(faces && meets_at_face(cell)))
                count += cell.abilities.triangles.size();
        }
        auto ids = std::make_shared<std::unordered_map<PencilTriangleId, int, PencilTriangleIdHash>>();
        index = ids;
        ids->reserve(count);
        flat.reserve(count);
        for (int c = 0; c < carrier.count(); ++c) {
            const auto& cell = carrier.cell(c);
            if (!lends_triangles(cell) || !cell.geometry.has_region() || (faces && meets_at_face(cell)))
                continue;
            for (const auto& lt : cell.abilities.triangles) {
                Flat f{c, lt.key, lt.two_sided, lt.cover, lt.cover_varies, {}};
                for (int k = 0; k < 3; ++k)
                    f.w[k] = cell.placement.to_world(lt.p[k]);
                (*ids)[{c, lt.key}] = flat.size();
                flat.push_back(f);
            }
        }
#ifdef BOLT_READ2_CUDA
        if (!flat.empty() && !flag("BOLT_READ2_HOST")) {
            device_prepare(*this);
            return;
        }
#endif
        adjacency = parallel_adjacency(flat);
    }

    // Pilot line tracing never reads the final raster geometry. Use a
    // single CPU worker for that independent work and create the CUDA
    // context on the caller's device. The final pass joins the future
    // before it publishes a map or uses its indexed triangles.
    std::future<Raster> prepare_lamp(const Carrier& carrier) {
#ifdef BOLT_READ2_CUDA
        if (!flag("BOLT_READ2_HOST")) {
            int device;
            check(cudaGetDevice(&device));
            return std::async(std::launch::async, [&carrier, device]() {
#ifdef _OPENMP
                omp_set_num_threads(1);
#endif
                check(cudaSetDevice(device));
                check(cudaFree(nullptr));
                Raster raster;
                raster.lamp = true;
                raster.prepare(carrier, true);
                return raster;
            });
        }
#endif
        return {};
    }

    PencilMap Raster::build(const Carrier& carrier, const Pencil& pencil, PencilCounts* made, CameraRegions* camera) {
        PencilCounts total;
        Timer time;
        double geometry = 0, prepare = 0, raster = 0, merge = 0;
        const bool faces = camera || lamp;
        if (!index)
            this->prepare(carrier, faces);
        if (first_map) {
            first_map = false;
            total.edges_looked_up = adjacency.edges;
            total.edges_shared = adjacency.shared;
        }
        time.lap(geometry);
        PencilMap map;
        map.pencil = pencil;
        map.mode = PencilMode::RASTER;
        map.triangle_index = index;
        map.unlent_cells = unlent;
        for (auto& v : pencil.views) {
            const int n = v.width * v.height;
            std::vector<char> active(carrier.count());
#pragma omp parallel for schedule(static) if (carrier.count() > 512)
            for (int c = 0; c < carrier.count(); ++c)
                active[c] = carrier.cell(c).geometry.has_region() && region_meets_view(carrier.cell(c), v);
            map.origin_cell.push_back(v.kind == PencilKind::PERSPECTIVE ? carrier.inside(v.origin) : -1);
            auto& hits = map.hits.emplace_back(n);
            auto& comp = map.component.emplace_back(flat.size());
            auto& cells = map.cells.emplace_back();
            cells.init(v.width, v.height);
            // Alias one dense transfer as the host's ordinary bands, retaining ownership in each band.
            std::shared_ptr<PencilCell[]> data(new PencilCell[n]);
            for (size_t k = 0; k < cells.band.size(); ++k)
                cells.band[k] = std::shared_ptr<PencilCell[]>(data, data.get() + k * PENCIL_BAND_ROWS * v.width);
            const Real round = numerics().pencil_distance_round;
            time.lap(prepare);
#ifdef BOLT_READ2_CUDA
            if (!flat.empty() && !flag("BOLT_READ2_HOST") &&
                device_view(*this, View(v), active, round, hits.data(), data.get(), comp.data(), total)) {
                ++device_views;
            } else
#endif
            {
                if (!flat.empty() && adjacency.neighbour.empty())
                    adjacency = parallel_adjacency(flat);
                ++host_views;
                host_view(*this, View(v), active, round, hits.data(), data.get(), comp, total);
            }
            time.lap(raster);
            total.lattice_points += n;
            if (faces) {
                map.crossing_first.emplace_back();
                map.crossing_list.emplace_back();
                faces_of_view(carrier, v, map.hits.size() - 1, &map, &total);
            }
            if (camera) {
                raster_regions(carrier, v, *camera, hits, total);
            } else if (!unlent.empty()) {
                // Unlent cells still need their line callbacks. Keep the GPU
                // result for the rest and use the original strict distance tie.
                const size_t w = map.hits.size() - 1;
#pragma omp parallel
                {
                    PencilCounts local;
#pragma omp for schedule(dynamic, 64)
                    for (int p = 0; p < n; ++p) {
                        const int i = p % v.width, j = p / v.width;
                        const Vec3 o = v.start(i, j), d = v.direction(i, j);
                        const int holder = v.kind == PencilKind::PERSPECTIVE ? map.origin_cell[w] : carrier.inside(o);
                        const auto key = mix64(static_cast<uint64_t>(p) ^ mix64(w + 1));
                        ++local.merged_lines;
                        for (int c : unlent) {
                            const auto h = meet_in_cell(carrier, c, o, d, c == holder, &local, lamp, key);
                            if (h.kind != PencilHit::Kind::NONE && h.distance < hits[p].distance)
                                hits[p] = h;
                        }
                        local.unresolved_lines += hits[p].kind == PencilHit::Kind::UNRESOLVED;
                    }
#pragma omp critical
                    total.add(local);
                }
            }
            time.lap(merge);
        }
        if (flag("BOLT_READ2_DETAIL"))
            std::printf(
                "READ2_MAP_MS kind=%s triangles=%zu points=%ld geometry=%.3f prepare=%.3f raster=%.3f merge=%.3f\n",
                camera ? "camera"
                : lamp ? "lamp"
                       : "light",
                flat.size(), long(total.lattice_points), geometry, prepare, raster, merge);
        if (made)
            made->add(total);
        if (auto* q = query_counts()) {
            q->views += pencil.views.size();
            q->points += total.lattice_points;
            q->triangles += total.triangles_submitted;
            q->tested += total.points_tested;
            q->covered += total.points_covered;
            q->face_triangles += total.face_triangles;
            q->face_tested += total.face_points_tested;
            q->face_covered += total.face_points_covered;
            q->merged_lines += total.merged_lines;
            q->merged_answers += total.merged_answers;
        }
        if (checking()) {
            PencilCounts counts;
            std::vector<RegionEntry> entries;
            auto ref =
                camera ? raster_camera(carrier, camera->camera, &counts, &entries)
                       : make_map(carrier, pencil, PencilMode::RASTER, &counts, lamp, nullptr, reference_work.get());
            compare(map, ref);
            if (camera) {
                if (camera->entries.size() != entries.size())
                    ++map_errors;
                else
                    for (size_t i = 0; i < entries.size(); ++i) {
                        const auto& x = camera->entries[i];
                        if (x.cell != entries[i].cell || x.face != entries[i].face || x.distance != entries[i].distance)
                            ++map_errors;
                    }
            }
        }
        return map;
    }
}  // namespace bolt::read2
