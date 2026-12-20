// A same-machine byte comparison before the builder touches the table.
// Serialize values and vector lengths, never pointers, padding or wall clocks.
#include "assembly_inputs.hpp"
#include <fstream>
#include <iostream>
#include <type_traits>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"

namespace {
    using namespace bolt;

    struct Snapshot {
        std::ofstream file;

        template <class... T> void fields(const T&... x) { (put(x), ...); }
        template <class T> void put(const T& x) {
            if constexpr (std::is_arithmetic_v<T>) {
                file.write(reinterpret_cast<const char*>(&x), sizeof x);
            } else {
                put(x.size());
                if constexpr (std::is_arithmetic_v<typename T::value_type>) {
                    if (!x.empty())
                        file.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(x[0]));
                } else {
                    for (const auto& v : x)
                        put(v);
                }
            }
        }
        void put(const Vec2& v) { fields(v.x, v.y); }
        void put(const Vec3& v) { fields(v.x, v.y, v.z); }
        void put(const RegionPlane& p) { fields(p.normal, p.point, p.u, p.own_v, p.v); }
        void put(const RegionFace& f) { fields(f.origin, f.eu, f.ev, f.normal); }
        void put(const Region& r) {
            fields(r.name, r.centre, r.axis, r.half, r.n, r.K, r.planes, r.polygons, r.rectangles);
        }
        void put(const Part& p) {
            fields(p.shared, p.cell_a, p.face_a, p.cell_b, p.face_b, p.region, p.open, p.classes, p.area, p.open_area);
        }
        void put(const PositionPiece& p) { fields(p.cell, p.face, p.part, p.iu, p.iv, p.polygons, p.area); }
        void put(const DroppedPiece& p) { fields(p.cell, p.face, p.part, p.iu, p.iv, p.area); }
        void put(const FaceCut& f) { fields(f.line.n, f.line.q, f.a, f.b); }
        void put(const Interface& f) {
            const auto& c = f.counts;
            fields(f.n, f.K, f.cell_n, f.cell_K, f.piece_entry_start, f.entry_piece_of, f.face_nu, f.face_nv, f.regions,
                   f.parts, f.pieces, f.dropped, f.twin, f.face_parts, f.face_cuts, f.grid, f.face_start, c.face_pairs,
                   c.shared, c.shared_scanned, c.subtractions, c.grid_cells, c.cut_lines);
        }
        void put(const EntryPiece& p) { fields(p.face, p.iu, p.iv, p.polygons, p.area); }
        void put(const EntryNeighbour& n) { fields(n.piece, n.length); }
        void put(const EntryRef& r) { fields(r.piece, r.square); }
        void put(const EntryGroup& g) { fields(g.first, g.count); }
        void put(const CellEntries& e) {
            fields(e.pieces, e.in_group, e.out_group, e.in_ref, e.out_ref, e.in_measure, e.out_measure, e.neighbours,
                   e.across);
        }
        void put(const EntryNumbering& n) {
            fields(n.entry_count, n.in_global, n.out_global, n.cell_of, n.local_of, n.side_of, n.private_first,
                   n.unknown_count);
        }
        void put(const Triplets& t) { fields(t.rows, t.cols, t.vals); }
        void put(const EmptyTable::Cover& c) {
            fields(c.end, c.node, c.fraction, c.patches, c.clips, c.polygon_tests, c.fan_triangles, c.moment_terms,
                   c.max_error, c.invalid);
        }
        void put(const EmptyTable& t) {
            const auto& c = t.counts;
            fields(t.cover, t.cover_support_tests, t.s, t.c, t.G, t.M, t.sink_moment, t.lost_moment, t.sink, t.lines,
                   t.landing_enabled, t.retained, t.geometric_sink, t.lines_moment, t.spread, t.distance, t.lost,
                   c.directions, c.faces_tested, c.receivers, c.receivers_idle, c.splits, c.splits_idle, c.piece_tests,
                   c.values, c.strata_samples, c.strata, c.at_cap, c.cap_weight, c.sub_directions, c.visits,
                   c.decision_lines, c.decision_finds);
        }
        void put(const AssembledScene& s) {
            fields(s.faces, s.cell_entries, s.numbering, s.face_cell_of, s.cell_of_face_cell, s.handover, s.handover_m,
                   s.table);
        }
    };
}  // namespace

int main(int argc, char** argv) {
    if ((argc != 5 && argc != 6) || (argc == 6 && std::string(argv[5]) != "cover")) {
        std::cerr << "Usage: assembly_snapshot SCENE WIDTH HEIGHT FILE [cover]\n";
        return 2;
    }
    auto save = [&](const AssembledScene& assembled) {
        Snapshot snapshot;
        snapshot.file.exceptions(std::ios::failbit | std::ios::badbit);
        snapshot.file.open(argv[4], std::ios::binary);
        snapshot.put(assembled);
        snapshot.file.close();
    };
    if (auto path = std::getenv("BOLT_ASSEMBLY_REPLAY"))
        return assembly_inputs::replay(path, argc == 6, save);
    const auto scene = std::make_shared<const Scene>(load_scene(argv[1], std::stoi(argv[2]), std::stoi(argv[3])));
    UnifiedScene inputs = unified_scene(scene, 8, 4);
    if (auto path = std::getenv("BOLT_ASSEMBLY_SAVE")) {
        assembly_inputs::File<false>(path).transfer(inputs.cells);
        return 0;
    }
    const auto assembled = assemble(inputs.cells, 8, 8, EMPTY_TABLE_C_DEFAULT, argc == 6);
    save(assembled);
}
