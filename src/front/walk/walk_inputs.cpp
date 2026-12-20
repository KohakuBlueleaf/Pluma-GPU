// The walks' inputs of the scene (walk_inputs.hpp): every cell's region, entry pieces and faces, the materials,
// textures and tables written into one host block as the walk reads them (walk_arrays.hpp), copied once to the device.
#include "bolt/frontend/triangles/optix/walk/walk_inputs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "frontend/triangles/surface_event.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/texture.hpp"
#include "../own/kept_pieces.hpp"
#include "in_face_grid.hpp"
#include "resident_inputs.hpp"

namespace bolt {

    namespace dw = device_walk;

    namespace device_walk {

        int device_kind(const bolt::Material& m) {
            switch (detail::surface_kind(m)) {
                case detail::SurfaceKind::LAMBERT:
                    return LAMBERT;
                case detail::SurfaceKind::MIRROR:
                    return MIRROR;
                case detail::SurfaceKind::GLASS:
                    return GLASS;
                case detail::SurfaceKind::ROUGH:
                    return ROUGH;
                case detail::SurfaceKind::FROSTED:
                    return FROSTED;
            }
            return -1;
        }

        bool reads_parent(const bolt::Material& m) {
            return m.base_texture >= 0 || m.opacity.texture >= 0 || m.coat.factor_texture >= 0 ||
                   m.coat.roughness_texture >= 0 || m.normal.present();
        }

        std::size_t fan_most(const CellEntries& entries) {
            std::size_t most = 0;
            for (const bolt::EntryPiece& pc : entries.pieces) {
                for (const Polygon& poly : pc.polygons) {
                    most += poly.size() > 2 ? poly.size() - 2 : 0;
                }
            }
            return most;
        }

    }  // namespace device_walk

    namespace {

        using dw::check;
        using dw::Clock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;

        dw::V3 v3(Vec3 a) {
            return {a.x, a.y, a.z};
        }
        dw::V2 v2(Vec2 a) {
            return {a.x, a.y};
        }

        // The arrays of a cell, in the order they lie in the block.
        enum : int {
            FACES,
            PIECES,
            PARENTS,
            IN_FACE_START,
            IN_FACE,
            IN_GRIDS,
            IN_GRID_START,
            IN_GRID,
            ENTRY_PIECES,
            POLYGON_START,
            VERTICES,
            CELL_START,
            CELL_PIECES,
            ARRAYS
        };

        // One cell's arrays: their lengths, and where each lies in the block.
        struct CellPlace {
            std::size_t count[ARRAYS] = {};
            std::size_t at[ARRAYS] = {};
        };

        // Whether a point of the piece reads its triangle of the scene.
        bool reads_parent(const Scene& scene, const Piece& pc) {
            return pc.triangle >= 0 && (scene.triangles[static_cast<std::size_t>(pc.triangle)].smooth() ||
                                        dw::reads_parent(scene.materials[static_cast<std::size_t>(pc.material)]));
        }

        dw::Parent parent_of(const Triangle& t) {
            return {v3(t.p[0]),       v3(t.p[1]),      v3(t.p[2]),       v3(t.normal[0]),
                    v3(t.normal[1]),  v3(t.normal[2]), v3(t.tangent[0]), v3(t.tangent[1]),
                    v3(t.tangent[2]), v2(t.uv[0]),     v2(t.uv[1]),      v2(t.uv[2]),
                    t.tangent_w[0],   t.tangent_w[1],  t.tangent_w[2],   t.smooth() ? 1 : 0};
        }

        CellPlace cell_counts(const DeviceWalkCell& job, const dw::InFaceGrids& grids) {
            const RegionArrays& region = *job.region;
            const CellEntries& entries = *job.entries;
            CellPlace a;
            std::size_t in_face = 0, polygons = 0, vertices = 0, parents = 0;
            for (const std::vector<int>& here : region.in_face) {
                in_face += here.size();
            }
            for (const Piece& pc : region.pieces) {
                parents += reads_parent(*region.scene, pc) ? 1 : 0;
            }
            for (const EntryPiece& pc : entries.pieces) {
                polygons += pc.polygons.size();
                for (const Polygon& poly : pc.polygons) {
                    vertices += poly.size();
                }
            }
            a.count[FACES] = job.geometry->faces.size();
            a.count[PIECES] = region.pieces.size();
            a.count[PARENTS] = parents;
            a.count[IN_FACE_START] = region.in_face.size() + 1;
            a.count[IN_FACE] = in_face;
            a.count[IN_GRIDS] = grids.grids.size();
            a.count[IN_GRID_START] = grids.start.size();
            a.count[IN_GRID] = grids.at.size();
            a.count[ENTRY_PIECES] = entries.pieces.size();
            a.count[POLYGON_START] = polygons + 1;
            a.count[VERTICES] = vertices;
            std::size_t grid_cells = 0;
            for (const FaceGeometry& g : job.geometry->faces) {
                grid_cells += static_cast<std::size_t>(g.grid.nu) * static_cast<std::size_t>(g.grid.nv);
            }
            a.count[CELL_START] = grid_cells + 1;
            a.count[CELL_PIECES] = entries.pieces.size();
            return a;
        }

        // A material as the device reads it (walk_arrays.hpp).
        dw::Material device_material(const Material& m) {
            const detail::LineLayout layout = detail::line_layout(m);
            dw::Material d{};
            d.rho = v3(m.rho);
            d.attenuation = v3(m.attenuation);
            d.ior = m.ior;
            d.metallic = m.metallic;
            d.roughness = m.roughness;
            d.kind = dw::device_kind(m);
            d.base_texture = m.base_texture;
            d.alpha_mode = m.opacity.mode == AlphaMode::MASK    ? dw::ALPHA_MASK
                           : m.opacity.mode == AlphaMode::BLEND ? dw::ALPHA_BLEND
                                                                : dw::ALPHA_OPAQUE;
            d.alpha_texture = m.opacity.texture;
            d.alpha_cutoff = m.opacity.cutoff;
            d.alpha_factor = m.opacity.factor;
            d.coat_factor = m.coat.factor;
            d.coat_roughness = m.coat.roughness;
            d.coat_factor_texture = m.coat.factor_texture;
            d.coat_roughness_texture = m.coat.roughness_texture;
            d.normal_texture = m.normal.texture;
            d.normal_scale = m.normal.scale;
            d.base = layout.base;
            d.coat_index = layout.coat_index;
            d.straight_index = layout.straight_index;
            d.lines = layout.n;
            return d;
        }

        template <class T> T* at_in(char* block, const CellPlace& a, int which) {
            return reinterpret_cast<T*>(block + a.at[which]);
        }

        template <class T> const T* on_device(char* base, std::size_t at) {
            return reinterpret_cast<const T*>(base + at);
        }

        // Writes one cell's arrays into the host's block at their places (indices the cell's own).
        void write_cell(const DeviceWalkCell& job, const dw::InFaceGrids& grids, const CellPlace& a, char* block,
                        dw::LineFace* line_faces) {
            const RegionArrays& region = *job.region;
            const CellGeometry& geometry = *job.geometry;
            const CellEntries& entries = *job.entries;
            // The faces: the region's planes (ray_exit) and the cell's frames and grids (the locator); the cell's
            // planes and frames as the starting lines read them.
            dw::Face* faces = at_in<dw::Face>(block, a, FACES);
            int cells = 0;
            for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
                const FaceGeometry& r = region.geometry.faces[f];
                const FaceGeometry& g = geometry.faces[f];
                const Frame frame = g.frame();
                Vec2 lo, hi;
                bounds(g.polygon, lo, hi);
                faces[f] = {v3(r.origin), v3(r.eu), v3(r.ev), v3(r.normal()), v3(frame.t1), v3(frame.t2),
                            v3(frame.m),  v2(lo),   v2(hi),   g.grid.nu,      g.grid.nv,    cells};
                line_faces[f] = {v3(g.origin), v3(g.eu), v3(g.ev), v3(frame.t1), v3(frame.t2), v3(frame.m)};
                cells += g.grid.nu * g.grid.nv;
            }
            // The entry pieces' polygons and groups.
            dw::EntryPiece* entry_pieces = at_in<dw::EntryPiece>(block, a, ENTRY_PIECES);
            int* polygon_start = at_in<int>(block, a, POLYGON_START);
            dw::V2* vertices = at_in<dw::V2>(block, a, VERTICES);
            int polygon = 0, vertex = 0;
            polygon_start[0] = 0;
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                entry_pieces[p] = {polygon, static_cast<int>(pc.polygons.size()), entries.in_group[p].first,
                                   entries.out_group[p].first};
                for (const Polygon& poly : pc.polygons) {
                    for (const Vec2 v : poly) {
                        vertices[vertex++] = v2(v);
                    }
                    polygon_start[++polygon] = vertex;
                }
            }
            // The region's pieces (one that reads its triangle with the triangle's corners, normals, texture
            // coordinates and tangents).
            dw::Piece* pieces = at_in<dw::Piece>(block, a, PIECES);
            dw::Parent* parents = at_in<dw::Parent>(block, a, PARENTS);
            int parent = 0;
            for (std::size_t i = 0; i < region.pieces.size(); ++i) {
                const Piece& pc = region.pieces[i];
                const Triangle& t = region.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                const char partial = region.partial.empty() ? 0 : region.partial[i];
                const int flags = (pc.two_sided ? dw::TWO_SIDED : 0) | (pc.back_across ? dw::BACK_ACROSS : 0) |
                                  (t.two_sided ? dw::TRIANGLE_TWO_SIDED : 0) | (partial != 0 ? dw::PARTIAL : 0) |
                                  (partial == 2 ? dw::FINE : 0);
                int here = -1;
                if (reads_parent(*region.scene, pc)) {
                    here = parent++;
                    parents[here] = parent_of(t);
                }
                pieces[i] = {v3(pc.p[0]),  v3(pc.p[1]),  v3(pc.p[2]),  v3(pc.frame.t1), v3(pc.frame.t2), v3(pc.frame.m),
                             v2(pc.st[0]), v2(pc.st[1]), v2(pc.st[2]), pc.plane,        pc.face,         pc.material,
                             flags,        here};
            }
            int* in_face_start = at_in<int>(block, a, IN_FACE_START);
            int* in_face = at_in<int>(block, a, IN_FACE);
            int k = 0;
            in_face_start[0] = 0;
            for (std::size_t f = 0; f < region.in_face.size(); ++f) {
                for (const int i : region.in_face[f]) {
                    in_face[k++] = i;
                }
                in_face_start[f + 1] = k;
            }
            std::copy(grids.grids.begin(), grids.grids.end(), at_in<dw::InGrid>(block, a, IN_GRIDS));
            std::copy(grids.start.begin(), grids.start.end(), at_in<int>(block, a, IN_GRID_START));
            std::copy(grids.at.begin(), grids.at.end(), at_in<int>(block, a, IN_GRID));
        }

        // Writes one cell's locator, the entry pieces of each grid cell in the entries' order (a counting sort), and
        // its entry pieces as their plans read them (`first`: the cell's number, its faces' first LineFace, its first
        // in-entry and its first drawing thread), each with its place in its grid cell's list as its rank.
        void write_entries(const DeviceWalkCell& job, const CellPlace& a, char* block, const dw::PlanPiece& first,
                           dw::PlanPiece* plan) {
            const std::vector<FaceGeometry>& faces = job.geometry->faces;
            const CellEntries& entries = *job.entries;
            const int K = job.geometry->K;
            int* cell_start = at_in<int>(block, a, CELL_START);
            int* cell_pieces = at_in<int>(block, a, CELL_PIECES);
            const std::size_t grid_cells = a.count[CELL_START] - 1;
            std::vector<int> face_first(faces.size()), grid_of(entries.pieces.size());
            int at = 0;
            for (std::size_t f = 0; f < faces.size(); ++f) {
                face_first[f] = at;
                at += faces[f].grid.nu * faces[f].grid.nv;
            }
            std::fill(cell_start, cell_start + grid_cells + 1, 0);
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                const std::size_t f = static_cast<std::size_t>(pc.face);
                grid_of[p] = face_first[f] + pc.iu + faces[f].grid.nu * pc.iv;
                ++cell_start[grid_of[p] + 1];
            }
            for (std::size_t i = 0; i < grid_cells; ++i) {
                cell_start[i + 1] += cell_start[i];
            }
            std::vector<int> next(cell_start, cell_start + grid_cells);
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                const int place = next[static_cast<std::size_t>(grid_of[p])]++;
                cell_pieces[place] = static_cast<int>(p);
                plan[p] = {first.cell,
                           static_cast<int>(p),
                           pc.face,
                           first.line_face + pc.face,
                           pc.iu,
                           pc.iv,
                           place - cell_start[grid_of[p]],
                           K,
                           first.in_first + entries.in_group[p].first,
                           first.thread_first + static_cast<int>(p) * K * K};
            }
        }

    }  // namespace

    WalkInputs::WalkInputs(const std::vector<DeviceWalkCell>& jobs) : impl_(std::make_unique<dw::ResidentInputs>()) {
        dw::ResidentInputs& r = *impl_;
        const auto t0 = Clock::now();
        const long n_cells = static_cast<long>(jobs.size());
        const Scene* scene = jobs.empty() ? nullptr : jobs.front().region->scene.get();
        for (const DeviceWalkCell& job : jobs) {
            const std::string refusal = device_walk_refusal(*job.region);
            if (!refusal.empty()) {
                throw std::invalid_argument("device_walks: the device does not walk " + refusal);
            }
            if (job.region->geometry.faces.size() != job.geometry->faces.size()) {
                throw std::invalid_argument("device_walks: the region's faces are not the cell's");
            }
            if (job.region->scene.get() != scene) {
                throw std::invalid_argument("device_walks: the cells are not of one scene");
            }
        }
        // The scene's own numbers the surfaces read: its textures (where a material has one), the sRGB code's
        // linear values, and the GGX lobe's tables (where a material has the metallic-roughness law or a coat).
        bool textured = false, tabled = false;
        if (scene) {
            for (const Material& m : scene->materials) {
                textured = textured || m.base_texture >= 0 || m.opacity.texture >= 0 || m.coat.factor_texture >= 0 ||
                           m.coat.roughness_texture >= 0 || m.normal.present();
                tabled = tabled || detail::surface_kind(m) == detail::SurfaceKind::ROUGH || m.coat.present();
            }
        }
        const std::size_t n_textures = textured ? scene->textures.size() : 0;
        const std::size_t n_materials = scene ? scene->materials.size() : 0;
        std::size_t n_texels = 0;
        for (std::size_t k = 0; k < n_textures; ++k) {
            n_texels += scene->textures[k].image.bytes.size();
        }
        const RoughTableData tables =
            tabled ? rough_table_data() : RoughTableData{0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        const std::size_t table_nodes = static_cast<std::size_t>(tables.nodes);
        // Each cell's grids of its in-face pieces and its arrays' lengths, in parallel.
        std::vector<CellPlace> places(static_cast<std::size_t>(n_cells));
        std::vector<dw::InFaceGrids> grids(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
        for (long c = 0; c < n_cells; ++c) {
            const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
            grids[static_cast<std::size_t>(c)] = dw::in_face_grids(job.region->in_face_corners);
            places[static_cast<std::size_t>(c)] = cell_counts(job, grids[static_cast<std::size_t>(c)]);
        }
        // The pieces the device keeps are read where they lie, with one list of their parents for every cell.
        const device_own::DeviceKept* kept =
            jobs.empty() ? nullptr : dynamic_cast<const device_own::DeviceKept*>(jobs.front().region->kept.get());
        for (const DeviceWalkCell& job : jobs) {
            if (job.region->kept != jobs.front().region->kept || (job.region->kept && !kept)) {
                throw std::invalid_argument("device_walks: the cells' pieces are not kept together on the device");
            }
        }
        const std::size_t n_parents = kept ? kept->parents.size() : 0;
        Layout in;
        const std::size_t at_materials = in.place<dw::Material>(n_materials);
        const std::size_t at_textures = in.place<dw::Texture>(n_textures);
        const std::size_t at_texels = in.place<unsigned char>(n_texels);
        const std::size_t at_parents = in.place<dw::Parent>(n_parents);
        const std::size_t at_srgb = in.place<Real>(textured ? 256 : 0);
        std::size_t at_table[6] = {};
        const std::size_t table_size[6] = {table_nodes * table_nodes,
                                           table_nodes * table_nodes,
                                           table_nodes,
                                           table_nodes,
                                           table_nodes * table_nodes,
                                           table_nodes};
        const Real* table_of[6] = {tables.a1, tables.a5, tables.mean1, tables.mean5, tables.cumulative, tables.total};
        for (int k = 0; k < 6; ++k) {
            at_table[k] = in.place<Real>(table_size[k]);
        }
        for (CellPlace& a : places) {
            a.at[FACES] = in.place<dw::Face>(a.count[FACES]);
            a.at[PIECES] = in.place<dw::Piece>(a.count[PIECES]);
            a.at[PARENTS] = in.place<dw::Parent>(a.count[PARENTS]);
            a.at[IN_FACE_START] = in.place<int>(a.count[IN_FACE_START]);
            a.at[IN_FACE] = in.place<int>(a.count[IN_FACE]);
            a.at[IN_GRIDS] = in.place<dw::InGrid>(a.count[IN_GRIDS]);
            a.at[IN_GRID_START] = in.place<int>(a.count[IN_GRID_START]);
            a.at[IN_GRID] = in.place<int>(a.count[IN_GRID]);
            a.at[ENTRY_PIECES] = in.place<dw::EntryPiece>(a.count[ENTRY_PIECES]);
            a.at[POLYGON_START] = in.place<int>(a.count[POLYGON_START]);
            a.at[VERTICES] = in.place<dw::V2>(a.count[VERTICES]);
            a.at[CELL_START] = in.place<int>(a.count[CELL_START]);
            a.at[CELL_PIECES] = in.place<int>(a.count[CELL_PIECES]);
        }
        // The run's numbering: by cell its first LineFace, entry piece, in-entry and drawing thread.
        r.cell_count = jobs.size();
        r.entry_first.assign(jobs.size() + 1, 0);
        std::vector<int> piece_first(jobs.size());
        std::vector<dw::PlanPiece> first(jobs.size());
        int line_faces = 0;
        for (std::size_t c = 0; c < jobs.size(); ++c) {
            const DeviceWalkCell& job = jobs[c];
            const int pieces = static_cast<int>(job.entries->pieces.size());
            piece_first[c] = r.piece_count;
            first[c].cell = static_cast<int>(c);
            first[c].line_face = line_faces;
            first[c].in_first = r.entry_first[c];
            first[c].thread_first = r.threads;
            line_faces += static_cast<int>(job.geometry->faces.size());
            r.entry_first[c + 1] = r.entry_first[c] + job.entries->in_count();
            r.piece_count += pieces;
            r.threads += pieces * job.geometry->K * job.geometry->K;
            r.fan_most += dw::fan_most(*job.entries);
        }
        const std::size_t n_entries = static_cast<std::size_t>(r.entry_first.back());
        r.cell_of_entry.assign(n_entries, -1);
        const std::size_t at_cells = in.place<dw::Cell>(jobs.size());
        const std::size_t at_entry_cells = in.place<int>(n_entries);
        const std::size_t at_plan = in.place<dw::PlanPiece>(static_cast<std::size_t>(r.piece_count));
        const std::size_t at_line_faces = in.place<dw::LineFace>(static_cast<std::size_t>(line_faces));
        HostBlock host;
        host.allocate(in.size);
        r.block.allocate(in.size);
        char* const dev = r.block.data;
        {
            dw::Material* materials = reinterpret_cast<dw::Material*>(host.data + at_materials);
            for (std::size_t i = 0; i < n_materials; ++i) {
                materials[i] = device_material(scene->materials[i]);
            }
            dw::Texture* textures = reinterpret_cast<dw::Texture*>(host.data + at_textures);
            long long first = 0;
            for (std::size_t k = 0; k < n_textures; ++k) {
                const Texture& t = scene->textures[k];
                const auto wrap = [](Wrap w) {
                    return w == Wrap::CLAMP ? dw::WRAP_CLAMP : w == Wrap::MIRROR ? dw::WRAP_MIRROR : dw::WRAP_REPEAT;
                };
                textures[k] = {first,          t.image.width,  t.image.height,   t.image.channels,
                               wrap(t.wrap_u), wrap(t.wrap_v), t.nearest ? 1 : 0};
                if (!t.image.bytes.empty()) {
                    std::memcpy(host.data + at_texels + first, t.image.bytes.data(), t.image.bytes.size());
                }
                first += static_cast<long long>(t.image.bytes.size());
            }
            if (textured) {
                Real* srgb = reinterpret_cast<Real*>(host.data + at_srgb);
                for (int k = 0; k < 256; ++k) {
                    srgb[k] = srgb_to_linear(k);
                }
            }
            for (int k = 0; k < 6; ++k) {
                if (table_size[k] > 0) {
                    std::memcpy(host.data + at_table[k], table_of[k], table_size[k] * sizeof(Real));
                }
            }
        }
        dw::Parent* parents = reinterpret_cast<dw::Parent*>(host.data + at_parents);
#pragma omp parallel for if (n_parents > 1024)
        for (std::size_t i = 0; i < n_parents; ++i) {
            parents[i] = parent_of(scene->triangles[static_cast<std::size_t>(kept->parents[i])]);
        }
        bool foreign = false;
#pragma omp parallel for schedule(dynamic, 1) reduction(|| : foreign)
        for (long c = 0; c < n_cells; ++c) {
            const std::size_t cc = static_cast<std::size_t>(c);
            const CellPlace& a = places[cc];
            const DeviceWalkCell& job = jobs[cc];
            write_cell(job, grids[cc], a, host.data,
                       reinterpret_cast<dw::LineFace*>(host.data + at_line_faces) + first[cc].line_face);
            write_entries(job, a, host.data, first[cc],
                          reinterpret_cast<dw::PlanPiece*>(host.data + at_plan) + piece_first[cc]);
            for (const EntryGroup& group : job.entries->in_group) {
                for (int k = 0; k < job.geometry->K * job.geometry->K; ++k) {
                    if (group.first + k < 0 || group.first + k >= job.entries->in_count()) {
                        foreign = true;
                        continue;
                    }
                    r.cell_of_entry[static_cast<std::size_t>(r.entry_first[cc] + group.first + k)] =
                        static_cast<int>(c);
                }
            }
            dw::Cell& d = reinterpret_cast<dw::Cell*>(host.data + at_cells)[cc];
            d = dw::Cell{};
            d.faces = on_device<dw::Face>(dev, a.at[FACES]);
            d.face_count = static_cast<int>(a.count[FACES]);
            d.K = job.geometry->K;
            d.pieces = kept ? kept->pieces() + kept->first[static_cast<std::size_t>(job.region->region)]
                            : on_device<dw::Piece>(dev, a.at[PIECES]);
            d.parents = on_device<dw::Parent>(dev, kept ? at_parents : a.at[PARENTS]);
            d.origin = v3(job.region->origin);
            d.medium = job.region->medium ? 1 : 0;
            d.sharp = job.region->medium_sharp ? 1 : 0;
            d.sigma = job.region->medium_sigma;
            d.g = job.region->medium_g;
            d.albedo = v3(job.region->medium_albedo);
            d.in_face_start = on_device<int>(dev, a.at[IN_FACE_START]);
            d.in_face = on_device<int>(dev, a.at[IN_FACE]);
            d.in_grids = on_device<dw::InGrid>(dev, a.at[IN_GRIDS]);
            d.in_grid_start = on_device<int>(dev, a.at[IN_GRID_START]);
            d.in_grid = on_device<int>(dev, a.at[IN_GRID]);
            d.materials = on_device<dw::Material>(dev, at_materials);
            d.cell_start = on_device<int>(dev, a.at[CELL_START]);
            d.cell_pieces = on_device<int>(dev, a.at[CELL_PIECES]);
            d.entry_pieces = on_device<dw::EntryPiece>(dev, a.at[ENTRY_PIECES]);
            d.polygon_start = on_device<int>(dev, a.at[POLYGON_START]);
            d.vertices = on_device<dw::V2>(dev, a.at[VERTICES]);
        }
        if (foreign) {
            throw std::invalid_argument("device_walks: an entry piece's in-entries are not the cell's");
        }
        if (std::find(r.cell_of_entry.begin(), r.cell_of_entry.end(), -1) != r.cell_of_entry.end()) {
            throw std::invalid_argument("device_walks: an in-entry is of no entry piece");
        }
        std::copy(r.cell_of_entry.begin(), r.cell_of_entry.end(), reinterpret_cast<int*>(host.data + at_entry_cells));
        r.cells = on_device<dw::Cell>(dev, at_cells);
        r.entry_cells = on_device<int>(dev, at_entry_cells);
        r.pieces = on_device<dw::PlanPiece>(dev, at_plan);
        r.line_faces = on_device<dw::LineFace>(dev, at_line_faces);
        r.textures = on_device<dw::Texture>(dev, at_textures);
        r.texels = on_device<unsigned char>(dev, at_texels);
        r.srgb = on_device<Real>(dev, at_srgb);
        for (int k = 0; k < 6; ++k) {
            r.tables[k] = on_device<Real>(dev, at_table[k]);
        }
        check(cudaMemcpy(dev, host.data, in.size, cudaMemcpyHostToDevice), "copy to the device");
        // The copy's end waited for: the post's second stream does not wait for the device's default one.
        check(cudaStreamSynchronize(nullptr), "copy to the device");
        r.ms = ms_since(t0);
    }

    WalkInputs::~WalkInputs() = default;

    std::size_t WalkInputs::cells() const {
        return impl_->cell_count;
    }

    std::size_t WalkInputs::bytes() const {
        return impl_->block.size;
    }

    Real WalkInputs::setup_ms() const {
        return impl_->ms;
    }

    const dw::ResidentInputs& WalkInputs::arrays() const {
        return *impl_;
    }

}  // namespace bolt
