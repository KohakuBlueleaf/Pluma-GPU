#include "../stage_options.hpp"
#include "../assembly_parallel.hpp"
#include "settings.hpp"
#include "bolt/backend/assembly/assemble.hpp"

#include "../assembly_phases.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <future>
#include <stdexcept>

namespace bolt {

    namespace {

        // The pieces of one list as its cell numbers them, in its order.
        std::vector<EntryNeighbour> in_cell(const std::vector<Neighbour>& list,
                                            const std::vector<int>& local_of_piece) {
            std::vector<EntryNeighbour> out;
            out.reserve(list.size());
            for (const Neighbour& n : list) {
                out.push_back({local_of_piece[n.piece], n.length});
            }
            std::sort(out.begin(), out.end(),
                      [](const EntryNeighbour& x, const EntryNeighbour& y) { return x.piece < y.piece; });
            return out;
        }

        // Each interface cell's pieces by face, then grid cell (iu + n_u iv), then the interface's order (the piece's
        // rank); `local_of_piece` (by interface piece) is filled with the piece's number in its cell.
        std::vector<std::vector<int>> pieces_by_cell(const Interface& itf, std::vector<int>& local_of_piece) {
            std::vector<std::vector<int>> of(itf.regions.size());
            for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
                of[itf.pieces[p].cell].push_back(p);
            }
#pragma omp parallel for schedule(dynamic, 16)
            for (std::size_t c = 0; c < of.size(); ++c) {
                const auto key = [&](int p) {
                    const PositionPiece& q = itf.pieces[p];
                    const int fi = itf.face_index(static_cast<int>(c), q.face);
                    return std::array<int, 3>{q.face, q.iu + itf.face_nu[fi] * q.iv, p};
                };
                std::sort(of[c].begin(), of[c].end(), [&](int a, int b) { return key(a) < key(b); });
                for (std::size_t i = 0; i < of[c].size(); ++i) {
                    local_of_piece[of[c][i]] = static_cast<int>(i);
                }
            }
            return of;
        }

        // Room for the entries of a cell of `pieces` pieces of KK squares each.
        CellEntries room_for(std::size_t pieces, int KK) {
            CellEntries e;
            const std::size_t entries = pieces * static_cast<std::size_t>(KK);
            e.pieces.resize(pieces);
            e.neighbours.resize(pieces);
            e.across.resize(pieces);
            for (std::vector<EntryGroup>* g : {&e.in_group, &e.out_group}) {
                g->resize(pieces);
            }
            for (std::vector<EntryRef>* r : {&e.in_ref, &e.out_ref}) {
                r->resize(entries);
            }
            for (std::vector<Real>* m : {&e.in_measure, &e.out_measure}) {
                m->resize(entries);
            }
            return e;
        }

        // Interface piece p as piece i of cell u: its entries in `e` (in- and out-entries numbered apart from 0 in the
        // order of the groups) and their numbers.
        void number_piece(const Interface& itf, int p, int i, int u, const PieceNeighbours& near,
                          const std::vector<int>& local_of_piece, CellEntries& e, EntryNumbering& num) {
            const PositionPiece& q = itf.pieces[p];
            const int KK = itf.squares_of(q.cell), first = i * KK;
            e.pieces[i] = {q.face, q.iu, q.iv, q.polygons, q.area};
            e.neighbours[i] = in_cell(near.same[p], local_of_piece);
            e.across[i] = in_cell(near.across[p], local_of_piece);
            e.in_group[i] = e.out_group[i] = {first, KK};
            const Real measure = itf.measure(itf.entry(p, SIDE_IN, 0));
            for (int k = 0; k < KK; ++k) {
                e.in_ref[first + k] = e.out_ref[first + k] = {i, k};
                e.in_measure[first + k] = e.out_measure[first + k] = measure;
            }
            for (const int side : {SIDE_IN, SIDE_OUT}) {
                std::vector<int>& global = (side == SIDE_IN ? num.in_global : num.out_global)[u];
                for (int k = 0; k < KK; ++k) {
                    const int g = itf.entry(p, side, k);
                    global[first + k] = g;
                    num.cell_of[g] = u;
                    num.local_of[g] = first + k;
                    num.side_of[g] = static_cast<char>(side);
                }
            }
        }

        // The scene from the interface of its cells with a region; `face_cell_of` is by
        // cell given (-1: no region).
        AssembledScene assembled(assembly_phases::Clock::time_point start, const std::vector<AssemblyCell>& cells,
                                 const std::vector<int>& face_cell_of, int handover_m, int table_s, Real table_c,
                                 bool retain_cover = false, const EmptyTableMaker& table = {},
                                 const NeighbourMaker& near = {}, const ClassMerger& merger = {},
                                 const PieceMaker& pieces = {}, const HandOverMaker& hand = {}) {
            using namespace assembly_phases;
            const auto input = Clock::now();
            InterfaceTimes times;
            Interface itf = build(cells, times, merger, pieces);
            const auto interface = Clock::now();
            AssembledScene out;
            out.faces = std::move(itf);
            const Interface& f = out.faces;
            out.face_cell_of = face_cell_of;
            out.cell_of_face_cell.assign(f.regions.size(), -1);
            for (std::size_t u = 0; u < face_cell_of.size(); ++u) {
                if (face_cell_of[u] >= 0) {
                    out.cell_of_face_cell[face_cell_of[u]] = static_cast<int>(u);
                }
            }
            const auto mapped = Clock::now();
            std::future<Triplets> handed;
            if (hand) {
                handed = std::async(std::launch::async, [&] { return hand(f, handover_m); });
            } else if (assembly2::enabled() && gpu_default_on("BOLT_GPU_ASSEMBLY2_STAGING") && !retain_cover) {
                handed = std::async(std::launch::async, [&f, handover_m] { return hand_over(f, handover_m); });
            } else {
                out.handover = hand_over(f, handover_m);
            }
            out.handover_m = handover_m;
            const auto hand_done = Clock::now();
            out.table =
                table && !retain_cover ? table(f, table_s, table_c) : empty_table(f, table_s, table_c, retain_cover);
            const auto empty = Clock::now();
            // The cells' entries and the numbering.
            EntryNumbering& num = out.numbering;
            num.entry_count = f.entry_count();
            num.in_global.assign(face_cell_of.size(), {});
            num.out_global.assign(face_cell_of.size(), {});
            num.cell_of.assign(num.entry_count, -1);
            num.local_of.assign(num.entry_count, -1);
            num.side_of.assign(num.entry_count, 0);
            num.unknown_count = num.entry_count;
            out.cell_entries.assign(face_cell_of.size(), {});
            const auto allocated = Clock::now();
            PieceNeighbours found = near ? near(f) : PieceNeighbours{piece_neighbours(f), piece_neighbours_across(f)};
            const auto adjacent = Clock::now();
            std::vector<int> local_of_piece(f.pieces.size(), -1);
            const std::vector<std::vector<int>> cell_pieces = pieces_by_cell(f, local_of_piece);
            for (std::size_t u = 0; u < face_cell_of.size(); ++u) {
                const int c = face_cell_of[u];
                if (c < 0) {
                    continue;
                }
                out.cell_entries[u] = room_for(cell_pieces[c].size(), f.squares_of(c));
                num.in_global[u].resize(out.cell_entries[u].in_ref.size());
                num.out_global[u].resize(out.cell_entries[u].out_ref.size());
            }
            // The pieces of all cells in one loop: there may be many cells of few pieces.
#pragma omp parallel for schedule(static, 64)
            for (int p = 0; p < static_cast<int>(f.pieces.size()); ++p) {
                const int u = out.cell_of_face_cell[f.pieces[p].cell];
                number_piece(f, p, local_of_piece[p], u, found, local_of_piece, out.cell_entries[u], num);
            }
            if (handed.valid()) {
                out.handover = handed.get();
            }
            if (stage_options::fast()) {
                out.correction_neighbours = std::move(found.same);
            }
            if (!assembly_phases::enabled() && !assembly2::enabled()) {
                return out;
            }
            const auto done = Clock::now();
            const auto& n = out.table.counts;
            std::fprintf(stderr,
                         "ASSEMBLY_PHASES total_ms=%.3f input_ms=%.3f interface_ms=%.3f grids_ms=%.3f shared_ms=%.3f "
                         "exposed_ms=%.3f supports_ms=%.3f cuts_ms=%.3f pieces_ms=%.3f twins_ms=%.3f number_ms=%.3f "
                         "map_ms=%.3f handover_ms=%.3f table_ms=%.3f setup_ms=%.3f loop_ms=%.3f merge_ms=%.3f "
                         "allocate_ms=%.3f neighbours_ms=%.3f entries_ms=%.3f directions=%ld decision_lines=%ld\n",
                         ms(start, done), ms(start, input), ms(input, interface), times.grids, times.shared,
                         times.exposed, times.supports, times.cuts, times.pieces, times.twins, times.number,
                         ms(interface, mapped), ms(mapped, hand_done), ms(hand_done, empty), n.set_up_seconds * 1000.,
                         n.loop_seconds * 1000., n.merge_seconds * 1000., ms(empty, allocated), ms(allocated, adjacent),
                         ms(adjacent, done), n.directions, n.decision_lines);
            return out;
        }

    }  // namespace

    AssemblyCell assembly_cell(const UnifiedCell& u) {
        AssemblyCell c;
        const CellGeometry& g = u.geometry;
        for (const FaceGeometry& f : g.faces) {
            const Vec3 normal = f.normal();
            const Frame frame = f.frame();
            c.region.planes.push_back({normal, f.origin, frame.t1, true, frame.t2});
            c.region.rectangles.push_back({f.origin, f.eu, f.ev, normal});
            std::vector<Vec3> corners;
            for (const Vec2 st : f.polygon) {
                corners.push_back(f.point(st));
            }
            c.region.polygons.push_back(std::move(corners));
            c.face_polygons.push_back(f.polygon);
            c.blocked.push_back(f.blocked);
            c.footprint.push_back(f.footprint);
            c.grid_counts.push_back({f.grid.nu, f.grid.nv});
        }
        c.K = g.K;
        c.pose.axes = u.placement.axis;
        c.pose.shift = u.placement.origin;
        return c;
    }

    AssembledScene assemble(const std::vector<UnifiedCell>& cells, int handover_m, int table_s, Real table_c,
                            bool retain_cover, const EmptyTableMaker& table, const NeighbourMaker& near,
                            const ClassMerger& merger, const PieceMaker& pieces, const HandOverMaker& hand) {
        const auto start = assembly_phases::Clock::now();
        std::vector<AssemblyCell> in;
        std::vector<int> face_cell_of(cells.size(), -1);
        for (std::size_t u = 0; u < cells.size(); ++u) {
            if (cells[u].geometry.has_region()) {
                face_cell_of[u] = static_cast<int>(in.size());
                in.push_back(assembly_cell(cells[u]));
            }
        }
        return assembled(start, in, face_cell_of, handover_m, table_s, table_c, retain_cover, table, near, merger,
                         pieces, hand);
    }

    AssembledScene assemble(const std::vector<AssemblyCell>& cells, int handover_m, int table_s, Real table_c) {
        std::vector<int> face_cell_of(cells.size());
        for (std::size_t u = 0; u < cells.size(); ++u) {
            face_cell_of[u] = static_cast<int>(u);
        }
        return assembled(assembly_phases::Clock::now(), cells, face_cell_of, handover_m, table_s, table_c);
    }

    void number_private_unknowns(AssembledScene& scene, const std::vector<UnifiedCell>& cells) {
        if (cells.size() != scene.face_cell_of.size()) {
            throw std::invalid_argument("number_private_unknowns: the cells of the assembly");
        }
        EntryNumbering& num = scene.numbering;
        num.private_first.assign(cells.size(), {});
        int next = num.entry_count;
        for (std::size_t u = 0; u < cells.size(); ++u) {
            for (const PrivateSet& set : cells[u].field.sets) {
                num.private_first[u].push_back(next);
                next += set.count;
            }
        }
        num.unknown_count = next;
    }

}  // namespace bolt
