#include "patch_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <numeric>

#include "bolt/core/numerics.hpp"

namespace bolt::formula_device {

    void touch_pages(void* at, std::size_t bytes) {
        char* p = static_cast<char*>(at);
        const long pages = static_cast<long>((bytes + 4095) / 4096);
#pragma omp parallel for schedule(static) if (pages > 256)
        for (long k = 0; k < pages; ++k) {
            p[static_cast<std::size_t>(k) * 4096] = 0;
        }
    }

}  // namespace bolt::formula_device

namespace bolt::detail {

    namespace {

        using Clock = std::chrono::steady_clock;
        using namespace formula_device;

        float seconds_since(Clock::time_point t) {
            return std::chrono::duration<float>(Clock::now() - t).count();
        }

        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }

        // The host's loops over many items: dynamic, the first exception of any item is thrown after the loop.
        template <class F> void for_items(long n, F&& f) {
            std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < n; ++i) {
                try {
                    f(i);
                } catch (...) {
#pragma omp critical(bolt_patch_host_failure)
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        // A run of items of one cell (a chunk of its pieces, of its fragments): the unit of the flat loops.
        struct Chunk {
            std::size_t cell;
            long begin, end;
        };
        constexpr long CHUNK = 8192;
        void add_chunks(std::vector<Chunk>* list, std::size_t cell, long count) {
            for (long b = 0; b < count; b += CHUNK) {
                list->push_back({cell, b, std::min(count, b + CHUNK)});
            }
        }

        class DevicePatchMaker final : public PatchMaker {
        public:
            DevicePatchMaker(DevicePatchReport* report, bool boxes) : report_(report), boxes_(boxes) {}

            std::vector<std::unique_ptr<ShapeA>> make(const std::vector<ShapeRequest>& requests) override {
                DevicePatchReport local;
                DevicePatchReport& rep = report_ ? *report_ : local;
                rep = DevicePatchReport{};
                rep.requests = static_cast<long>(requests.size());
                std::vector<std::unique_ptr<ShapeA>> result(requests.size());

                // ---- pack: the cells the device can take, their pieces, faces, planes and entry polygons, flat,
                // written by all threads straight into the arrays that go up ----
                const auto t_pack = Clock::now();
                Input in;
                in.boxes = boxes_;
                in.num = {numerics().owned_sliver, numerics().polygon_vertex_merge, numerics().component_edge};
                std::vector<std::size_t> taken;  // by device cell, the request
                for (std::size_t r = 0; r < requests.size(); ++r) {
                    if (requests[r].planes->size() <= static_cast<std::size_t>(patch_clip::MAX_PLANES)) {
                        taken.push_back(r);  // else its signs do not fit two words: the host makes it
                    }
                }
                const std::size_t cells = taken.size();
                // What each cell holds, then where each starts (by the cells before it).
                struct Sizes {
                    long planes = 0, pieces = 0, faces = 0, polys = 0, vertices = 0;
                };
                std::vector<Sizes> size(cells), first(cells + 1);
                for_items(static_cast<long>(cells), [&](long ci) {
                    const ShapeRequest& q = requests[taken[static_cast<std::size_t>(ci)]];
                    Sizes& z = size[static_cast<std::size_t>(ci)];
                    z.planes = static_cast<long>(q.planes->size());
                    z.pieces = static_cast<long>(q.pieces->size());
                    z.faces = static_cast<long>(q.geometry->faces.size());
                    for (const EntryPiece& e : q.entries->pieces) {
                        z.polys += static_cast<long>(e.polygons.size());
                        for (const Polygon& poly : e.polygons) {
                            z.vertices += static_cast<long>(poly.size());
                        }
                    }
                });
                for (std::size_t c = 0; c < cells; ++c) {
                    first[c + 1].planes = first[c].planes + size[c].planes;
                    first[c + 1].pieces = first[c].pieces + size[c].pieces;
                    first[c + 1].faces = first[c].faces + size[c].faces;
                    first[c + 1].polys = first[c].polys + size[c].polys;
                    first[c + 1].vertices = first[c].vertices + size[c].vertices;
                }
                in.cells.resize(cells);
                in.planes.resize(static_cast<std::size_t>(first[cells].planes));
                in.pieces.resize(static_cast<std::size_t>(first[cells].pieces));
                in.faces.resize(static_cast<std::size_t>(first[cells].faces));
                in.polys.resize(static_cast<std::size_t>(first[cells].polys));
                in.poly_vertices.resize(static_cast<std::size_t>(first[cells].vertices));
                // The pieces: a flat loop over chunks of the cells' pieces.
                std::vector<Chunk> piece_chunks;
                for (std::size_t c = 0; c < cells; ++c) {
                    add_chunks(&piece_chunks, c, size[c].pieces);
                }
                for_items(static_cast<long>(piece_chunks.size()), [&](long k) {
                    const Chunk& ch = piece_chunks[static_cast<std::size_t>(k)];
                    const std::vector<Piece>& pieces = *requests[taken[ch.cell]].pieces;
                    for (long j = ch.begin; j < ch.end; ++j) {
                        const Piece& pc = pieces[static_cast<std::size_t>(j)];
                        PieceRec pr{};
                        for (int c = 0; c < 3; ++c) {
                            pr.p[c] = flat(pc.p[static_cast<std::size_t>(c)]);
                            if (pc.face >= 0) {
                                pr.st[c] = {pc.st[static_cast<std::size_t>(c)].x, pc.st[static_cast<std::size_t>(c)].y};
                            }
                        }
                        pr.m = flat(pc.frame.m);
                        pr.face = pc.face;
                        pr.material = pc.material;
                        pr.two_sided = pc.two_sided ? 1 : 0;
                        in.pieces[static_cast<std::size_t>(first[ch.cell].pieces + j)] = pr;
                    }
                });
                // The rest of a cell (planes, faces, entry polygons) is small: a thread a cell.
                for_items(static_cast<long>(cells), [&](long ci) {
                    const std::size_t c = static_cast<std::size_t>(ci);
                    const ShapeRequest& q = requests[taken[c]];
                    const CellGeometry& geometry = *q.geometry;
                    CellRec cr{};
                    cr.K = geometry.K;
                    cr.plane_first = static_cast<int>(first[c].planes);
                    cr.plane_count = static_cast<int>(size[c].planes);
                    for (long k = 0; k < size[c].planes; ++k) {
                        const Plane3& p = (*q.planes)[static_cast<std::size_t>(k)];
                        in.planes[static_cast<std::size_t>(first[c].planes + k)] = {flat(p.n), p.d};
                    }
                    Real scale = 0.0f;
                    for (const FaceGeometry& f : geometry.faces) {
                        scale = std::max({scale, length(f.eu), length(f.ev)});
                    }
                    cr.tol = numerics().plane_group_distance * scale;
                    cr.crease = std::sqrt(1.0f - 1.0f / (static_cast<Real>(geometry.K) * geometry.K));
                    cr.piece_first = static_cast<int>(first[c].pieces);
                    cr.piece_count = static_cast<int>(size[c].pieces);
                    // The faces, and for each the polygons of the entry pieces of the face: the pieces in order, the
                    // polygons of a piece in order.
                    std::vector<std::vector<int>> entry_pieces(geometry.faces.size());
                    for (std::size_t e = 0; e < q.entries->pieces.size(); ++e) {
                        entry_pieces[static_cast<std::size_t>(q.entries->pieces[e].face)].push_back(
                            static_cast<int>(e));
                    }
                    cr.face_first = static_cast<int>(first[c].faces);
                    cr.face_count = static_cast<int>(size[c].faces);
                    long poly_at = first[c].polys, vertex_at = first[c].vertices;
                    for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
                        const FaceGeometry& face = geometry.faces[f];
                        FaceRec fr{};
                        fr.origin = flat(face.origin);
                        fr.eu = flat(face.eu);
                        fr.ev = flat(face.ev);
                        fr.scale = face.scale();
                        fr.poly_first = static_cast<int>(poly_at);
                        for (const int e : entry_pieces[f]) {
                            for (const Polygon& cell : q.entries->pieces[static_cast<std::size_t>(e)].polygons) {
                                in.polys[static_cast<std::size_t>(poly_at++)] = {e, static_cast<int>(vertex_at),
                                                                                 static_cast<int>(cell.size())};
                                for (const Vec2& v : cell) {
                                    in.poly_vertices[static_cast<std::size_t>(vertex_at++)] = {v.x, v.y};
                                }
                            }
                        }
                        fr.poly_count = static_cast<int>(poly_at) - fr.poly_first;
                        in.faces[static_cast<std::size_t>(first[c].faces) + f] = fr;
                    }
                    in.cells[c] = cr;
                });
                rep.seconds_pack = seconds_since(t_pack);

                // ---- the device ----
                Product P;
                const auto t_device = Clock::now();
                make_patches(in, &P, &rep.device);
                rep.seconds_device = seconds_since(t_device);

                // ---- unpack ----
                // Four loops, each flat over the items of all the cells (chunks of fragments, of pieces; a thread a
                // task): so that a cell of many fragments is not one thread's.
                const auto t_unpack = Clock::now();
                std::vector<std::unique_ptr<ShapeA>> shapes(cells);
                // The graph of the patches by cell, both ways, sorted and without repeats.
                std::vector<std::vector<std::vector<int>>> adjacent(cells);
                for (std::size_t c = 0; c < cells; ++c) {
                    adjacent[c].assign(static_cast<std::size_t>(P.patch_first[c + 1] - P.patch_first[c]), {});
                }
                for (const std::uint64_t key : P.adjacent_keys) {
                    const int a = static_cast<int>(key >> 32), b = static_cast<int>(key & 0xffffffffu);
                    const std::size_t c =
                        static_cast<std::size_t>(std::upper_bound(P.patch_first.begin(), P.patch_first.end(), a) -
                                                 P.patch_first.begin()) -
                        1;
                    const int la = a - P.patch_first[c], lb = b - P.patch_first[c];
                    adjacent[c][static_cast<std::size_t>(la)].push_back(lb);
                    adjacent[c][static_cast<std::size_t>(lb)].push_back(la);
                }
                const auto t_cells = Clock::now();
                // 1. A cell's own arrays (the lists are sized here, filled below).
                for_items(static_cast<long>(cells), [&](long ci) {
                    const std::size_t c = static_cast<std::size_t>(ci);
                    if (!P.ok[c]) {
                        return;
                    }
                    const ShapeRequest& q = requests[taken[c]];
                    const CellRec& cr = in.cells[c];
                    auto a = std::make_unique<ShapeA>();
                    PatchShape& S = a->shape;
                    S.K = cr.K;
                    S.planes = *q.planes;
                    S.dropped_slivers = P.dropped[c];
                    const std::size_t count = static_cast<std::size_t>(P.fragment_first[c + 1] - P.fragment_first[c]);
                    S.fragments.resize(count);
                    S.signs.resize(count);
                    S.crossing.resize(q.pieces->size());
                    S.patches.resize(static_cast<std::size_t>(P.patch_first[c + 1] - P.patch_first[c]));
                    for (std::size_t p = 0; p < S.patches.size(); ++p) {
                        S.patches[p].side = P.patch_side[static_cast<std::size_t>(P.patch_first[c]) + p];
                    }
                    if (boxes_) {
                        a->box_signs.resize(count);
                    }
                    shapes[c] = std::move(a);
                });
                rep.seconds_unpack_cells = seconds_since(t_cells);
                const auto t_fragments = Clock::now();
                // 2. The fragments, and the lists of the planes that cross a piece.
                std::vector<Chunk> fragment_chunks, crossing_chunks;
                for (std::size_t c = 0; c < cells; ++c) {
                    if (shapes[c]) {
                        add_chunks(&fragment_chunks, c, static_cast<long>(shapes[c]->shape.fragments.size()));
                        add_chunks(&crossing_chunks, c, size[c].pieces);
                    }
                }
                for_items(static_cast<long>(fragment_chunks.size()), [&](long k) {
                    const Chunk& ch = fragment_chunks[static_cast<std::size_t>(k)];
                    const std::size_t c = ch.cell;
                    const CellRec& cr = in.cells[c];
                    const std::vector<Piece>& pieces = *requests[taken[c]].pieces;
                    PatchShape& S = shapes[c]->shape;
                    const int g0 = P.fragment_first[c];
                    for (long fi = ch.begin; fi < ch.end; ++fi) {
                        const std::size_t i = static_cast<std::size_t>(fi);
                        const std::size_t g = static_cast<std::size_t>(g0) + i;
                        Fragment& f = S.fragments[i];
                        f.piece = P.f_piece[g];
                        f.entry_piece = P.f_entry[g];
                        const std::size_t n = static_cast<std::size_t>(P.f_n[g]);
                        const std::size_t at = static_cast<std::size_t>(P.f_voff[g]);
                        f.poly.resize(n);
                        for (std::size_t v = 0; v < n; ++v) {
                            f.poly[v] = {P.corners[at + v].x, P.corners[at + v].y, P.corners[at + v].z};
                        }
                        if (f.entry_piece >= 0) {
                            const std::size_t sat = at - static_cast<std::size_t>(P.st_first);
                            f.st.resize(n);
                            for (std::size_t v = 0; v < n; ++v) {
                                f.st[v] = {P.st[sat + v].x, P.st[sat + v].y};
                            }
                        }
                        f.area = P.f_area[g];
                        f.centroid = {P.f_centroid[g].x, P.f_centroid[g].y, P.f_centroid[g].z};
                        f.normal = pieces[static_cast<std::size_t>(f.piece)].frame.m;
                        f.patch = {P.f_patch[2 * g], P.f_patch[2 * g + 1]};
                        if (f.entry_piece < 0) {
                            const std::size_t pg =
                                static_cast<std::size_t>(cr.piece_first) + static_cast<std::size_t>(f.piece);
                            const int nc = P.crossing_first[pg + 1] - P.crossing_first[pg];
                            std::vector<char>& signs = S.signs[i];
                            signs.resize(static_cast<std::size_t>(nc));
                            for (int b = 0; b < nc; ++b) {
                                signs[static_cast<std::size_t>(b)] = ((P.f_signs[g] >> b) & 1) != 0 ? 1 : -1;
                            }
                        }
                        if (boxes_ && f.entry_piece < 0) {
                            std::vector<char>& box = shapes[c]->box_signs[i];
                            box.resize(static_cast<std::size_t>(cr.plane_count));
                            for (int p = 0; p < cr.plane_count; ++p) {
                                const std::uint64_t word = p < 64 ? P.f_b0[g] : P.f_b1[g];
                                box[static_cast<std::size_t>(p)] = ((word >> (63 - (p % 64))) & 1) != 0 ? 1 : -1;
                            }
                        }
                    }
                });
                for_items(static_cast<long>(crossing_chunks.size()), [&](long k) {
                    const Chunk& ch = crossing_chunks[static_cast<std::size_t>(k)];
                    PatchShape& S = shapes[ch.cell]->shape;
                    const std::size_t piece_first = static_cast<std::size_t>(in.cells[ch.cell].piece_first);
                    for (long j = ch.begin; j < ch.end; ++j) {
                        const std::size_t pg = piece_first + static_cast<std::size_t>(j);
                        S.crossing[static_cast<std::size_t>(j)].assign(P.crossing.begin() + P.crossing_first[pg],
                                                                       P.crossing.begin() + P.crossing_first[pg + 1]);
                    }
                });
                rep.seconds_unpack_fragments = seconds_since(t_fragments);
                const auto t_tasks = Clock::now();
                // 3. What a cell holds by the patches, and the lookups of its fragments: three tasks a cell, the
                // cells of most fragments first.
                struct Task {
                    std::size_t cell;
                    int kind;
                    long weight;
                };
                std::vector<Task> tasks;
                for (std::size_t c = 0; c < cells; ++c) {
                    if (shapes[c]) {
                        const long w = static_cast<long>(shapes[c]->shape.fragments.size());
                        tasks.push_back({c, 0, w});
                        tasks.push_back({c, 1, 3 * w});
                        tasks.push_back({c, 2, 2 * w});
                    }
                }
                std::stable_sort(tasks.begin(), tasks.end(),
                                 [](const Task& a, const Task& b) { return a.weight > b.weight; });
                for_items(static_cast<long>(tasks.size()), [&](long k) {
                    const Task& t = tasks[static_cast<std::size_t>(k)];
                    const std::size_t c = t.cell;
                    PatchShape& S = shapes[c]->shape;
                    const std::vector<Piece>& pieces = *requests[taken[c]].pieces;
                    if (t.kind == 1) {
                        index_fragments_signs(S, pieces);
                    } else if (t.kind == 2) {
                        index_fragments_entries(S, pieces);
                    } else {
                        const int p0 = P.patch_first[c];
                        // The members of the patches, in the order the host lists them.
                        std::vector<int> counts(S.patches.size(), 0);
                        for (int m = P.member_first[c]; m < P.member_first[c + 1]; ++m) {
                            ++counts[static_cast<std::size_t>(P.member_patch[static_cast<std::size_t>(m)])];
                        }
                        for (std::size_t p = 0; p < S.patches.size(); ++p) {
                            S.patches[p].fragments.reserve(static_cast<std::size_t>(counts[p]));
                        }
                        const int g0 = P.fragment_first[c];
                        for (int m = P.member_first[c]; m < P.member_first[c + 1]; ++m) {
                            S.patches[static_cast<std::size_t>(P.member_patch[static_cast<std::size_t>(m)])]
                                .fragments.push_back(P.member_fragment[static_cast<std::size_t>(m)] - g0);
                        }
                        S.adjacent = std::move(adjacent[c]);
                        for (std::vector<int>& list : S.adjacent) {
                            std::sort(list.begin(), list.end());
                            list.erase(std::unique(list.begin(), list.end()), list.end());
                        }
                        shapes[c]->surface.assign(P.surface.begin() + p0, P.surface.begin() + P.patch_first[c + 1]);
                    }
                });
                rep.seconds_unpack_tasks = seconds_since(t_tasks);
                for (std::size_t c = 0; c < cells; ++c) {
                    result[taken[c]] = std::move(shapes[c]);
                }
                rep.seconds_unpack = seconds_since(t_unpack);
                for (const auto& r : result) {
                    rep.declined += r ? 0 : 1;
                }
                return result;
            }

        private:
            DevicePatchReport* report_;
            bool boxes_;
        };

    }  // namespace

    std::unique_ptr<PatchMaker> make_device_patch_maker(DevicePatchReport* report, bool boxes) {
        return std::make_unique<DevicePatchMaker>(report, boxes);
    }

}  // namespace bolt::detail
