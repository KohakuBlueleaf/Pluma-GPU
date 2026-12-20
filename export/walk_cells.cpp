// The cells: placement, faces, entries and their numbering, the carrier, the locators and reconstructions.
#include "walk.hpp"

namespace exporter {

    void walk_cells(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const bolt::CellEntries* none = nullptr;
        (void)none;
        // --- the cell record
        Buf& ci = s.sec("cell.i", Type::I32, 8,
                        D("[cells]", "kind(0 empty space,1 formula) pieces faces in_entries out_entries K private_sets rays_present", "", "",
                          "unified/unified_cell.hpp, unified/geometry.hpp CellGeometry::K"));
        Buf& cfl = s.sec("cell.flags", Type::U32, 1, D("[cells]", "Abilities::flags bit set (Ability enum)", "", "", "unified/abilities.hpp"));
        Buf& cp = s.sec("cell.placement", Type::F32, 12,
                        D("[cells]", "axis(3x3) origin(3): world = origin + sum axis_k * local_k", "m", "cell to world", "unified/geometry.hpp Placement"));
        Buf& setf = s.sec("set.first", Type::I32, 1, D("[cells] + 1", "first private set of each cell", "", "", "unified/field_part.hpp FieldPart::sets", Ref::FIRST, "set.i", "cell.i"));
        Buf& seti = s.sec("set.i", Type::I32, 2, D("[private sets]", "count group", "", "", "unified/field_part.hpp PrivateSet"));
        Ragged sets(setf, seti);
        Buf& facef = s.sec("face.first", Type::I32, 1, D("[cells] + 1", "first face of each cell", "", "", "unified/geometry.hpp CellGeometry::faces", Ref::FIRST, "face.f", "cell.i"));
        Buf& facef_data = s.sec("face.f", Type::F32, 9, D("[faces]", "origin(3) eu(3) ev(3): the face is origin + s eu + t ev", "m", "cell", "unified/geometry.hpp FaceGeometry"));
        Buf& facei = s.sec("face.i", Type::I32, 3, D("[faces]", "hand nu nv (position grid)", "", "", "unified/geometry.hpp FaceGeometry::hand, grid"));
        Ragged faces(facef, facef_data);
        Buf& pf = s.sec("face.poly_first", Type::I32, 1, D("[faces] + 1", "first vertex of each face's polygon", "", "", "unified/geometry.hpp FaceGeometry::polygon", Ref::FIRST, "face.poly", "face.f"));
        Buf& pv = s.sec("face.poly", Type::F32, 2, D("[vertices]", "the face's polygon (s t)", "face units", "face s,t", "unified/geometry.hpp FaceGeometry::polygon"));
        Ragged poly(pf, pv);
        // blocked and footprint: convex sets by face.
        const SetSections blocked = declare_set(s, "face.blocked", "face.f", "face", "unified/geometry.hpp FaceGeometry::blocked");
        const SetSections foot = declare_set(s, "face.footprint", "face.f", "face", "unified/geometry.hpp FaceGeometry::footprint");
        Buf& bpolys = *blocked.polys;
        Buf& fpolys = *foot.polys;
        Ragged b_owner(*blocked.owner_first, bpolys), b_poly(*blocked.poly_first, *blocked.vertices);
        Ragged f_owner(*foot.owner_first, fpolys), f_poly(*foot.poly_first, *foot.vertices);

        Buf& wcf = s.sec("world.cell.f", Type::F32, 7, D("[cells]", "lo(3) hi(3) scale of the cell's world box", "m", "world", "backend/carry/carrier.hpp WorldCell"));
        Buf& wff = s.sec("world.face.first", Type::I32, 1, D("[cells] + 1", "first world face of each cell", "", "", "carrier.hpp WorldCell::faces", Ref::FIRST, "world.face.f", "cell.i"));
        Buf& wf = s.sec("world.face.f", Type::F32, 12, D("[world faces]", "point(3) normal(3) lo(3) hi(3)", "m", "world", "carrier.hpp WorldFace"));
        Buf& waf = s.sec("world.across.first", Type::I32, 1, D("[world faces] + 1", "first neighbour of each world face", "", "", "carrier.hpp WorldFace::across", Ref::FIRST, "world.across.cell", "world.face.f"));
        Buf& wa = s.sec("world.across.cell", Type::I32, 1, D("[across pairs]", "the cell lying across", "", "", "carrier.hpp WorldFace::across", Ref::INDEX, "cell.i"));
        Buf& wa_face = s.sec("world.across.face", Type::I32, 1, D("[across pairs]", "the face of that cell (local)", "", "", "carrier.hpp WorldFace::across", Ref::INDEX, "face.f"));
        Ragged world_faces(wff, wf), world_across(waf, wa);
        Buf& ord = s.sec("carrier.order", Type::I32, 1, D("[cells in the tree]", "cell numbers in tree order", "", "", "carrier.hpp Carrier::order_", Ref::INDEX, "cell.i"));
        Buf& nf = s.sec("carrier.node.f", Type::F32, 6, D("[tree nodes]", "lo(3) hi(3)", "m", "world", "carrier.hpp Node"));
        Buf& ni = s.sec("carrier.node.i", Type::I32, 4, D("[tree nodes]", "first count left right (children: -1 none)", "", "", "carrier.hpp Node", Ref::NONE));

        for (int k = 0; k < N; ++k) {
            const bolt::UnifiedCell& cell = c.carrier->cell(k);
            const bolt::xport::CellView& view = c.views[static_cast<std::size_t>(k)];
            const bolt::CellEntries& entries = c.assembled->cell_entries[static_cast<std::size_t>(k)];
            const bool formula = view.formula.present;
            ci.i(formula ? 1 : 0);
            ci.i(static_cast<long long>(view.formula.present ? view.formula.pieces.size() : 0));
            ci.i(static_cast<long long>(cell.geometry.faces.size()));
            ci.i(entries.in_count());
            ci.i(entries.out_count());
            ci.i(cell.geometry.K);
            ci.i(static_cast<long long>(cell.field.sets.size()));
            ci.i(cell.rays.present() ? 1 : 0);
            cfl.i(cell.abilities.flags);
            for (int a = 0; a < 3; ++a) {
                cp.v3(cell.placement.axis[static_cast<std::size_t>(a)]);
            }
            cp.v3(cell.placement.origin);
            for (const bolt::PrivateSet& ps : cell.field.sets) {
                seti.i(ps.count);
                seti.i(ps.group);
            }
            sets.end();
            for (const bolt::FaceGeometry& f : cell.geometry.faces) {
                facef_data.v3(f.origin);
                facef_data.v3(f.eu);
                facef_data.v3(f.ev);
                facei.i(f.hand);
                facei.i(f.grid.nu);
                facei.i(f.grid.nv);
                for (const bolt::Vec2& p : f.polygon) {
                    pv.v2(p);
                }
                poly.end();
                for (const bolt::Polygon& pg : f.blocked) {
                    bpolys.i(static_cast<long long>(pg.size()));
                    for (const bolt::Vec2& p : pg) {
                        blocked.vertices->v2(p);
                    }
                    b_poly.end();
                }
                b_owner.end();
                for (const bolt::Polygon& pg : f.footprint) {
                    fpolys.i(static_cast<long long>(pg.size()));
                    for (const bolt::Vec2& p : pg) {
                        foot.vertices->v2(p);
                    }
                    f_poly.end();
                }
                f_owner.end();
            }
            faces.end();
            const bolt::xport::WorldCellV& w = c.carrier_view.cells[static_cast<std::size_t>(k)];
            wcf.v3(w.lo);
            wcf.v3(w.hi);
            wcf.f(w.scale);
            for (const auto& wface : w.faces) {
                wf.v3(wface.point);
                wf.v3(wface.normal);
                wf.v3(wface.lo);
                wf.v3(wface.hi);
                for (const auto& pr : wface.across) {
                    wa.i(pr.first);
                    wa_face.i(pr.second);
                }
                world_across.end();
            }
            world_faces.end();
        }
        for (const int o : c.carrier_view.order) {
            ord.i(o);
        }
        for (const auto& n : c.carrier_view.nodes) {
            nf.v3(n.lo);
            nf.v3(n.hi);
            ni.i(n.first);
            ni.i(n.count);
            ni.i(n.left);
            ni.i(n.right);
        }
    }

}  // namespace exporter
