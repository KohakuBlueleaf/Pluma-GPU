// The cells' pieces and what the triangle cell keeps over them: faces' piece lists, the tree, the emitters, the
// glass bodies; and the formula cell's solid tree and counts.
#include "walk.hpp"

#include <stdexcept>

namespace exporter {

    namespace {

        void same(bool ok, int cell, const char* what) {
            if (!ok) {
                throw std::runtime_error(std::string("cell ") + std::to_string(cell) + ": the formula cell's pieces and the triangle cell's differ in " + what);
            }
        }

    }  // namespace

    // The pieces are three walks (the sections of each are its own, in the order of the container): the pieces' corners, frames and face coordinates; the rest of what a piece has; and the face lists, trees, emitters, bodies and solids.
    void walk_pieces_corners(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string src = "frontend/triangles/ownership.hpp Piece";
        Buf& pf = s.sec("piece.first", Type::I32, 1, D("[cells] + 1", "first piece of each cell", "", "", "frontend/formula/formula_cell.cpp State::pieces", Ref::FIRST, "piece.p", "cell.i"));
        Buf& pp = s.sec("piece.p", Type::F32, 9, D("[pieces]", "the three corners (the part of a scene triangle the region owns)", "m", "cell (world translated to the region's centre)", src + "::p"));
        Buf& pfr = s.sec("piece.frame", Type::F32, 9, D("[pieces]", "frame t1(3) t2(3) m(3): m the front normal", "", "world axes", src + "::frame"));
        Buf& pst = s.sec("piece.st", Type::F32, 6, D("[pieces]", "face coordinates (s t) of the three corners, for a piece lying in a face", "face units", "face s,t", src + "::st"));
        Ragged pieces(pf, pp);
        std::size_t total_pieces = 0;
        for (int k = 0; k < N; ++k) {
            total_pieces += c.views[static_cast<std::size_t>(k)].formula.pieces.size();
        }
        pp.reserve_elements(total_pieces * 9);
        pfr.reserve_elements(total_pieces * 9);
        pst.reserve_elements(total_pieces * 6);
        for (int k = 0; k < N; ++k) {
            const bolt::xport::CellView& v = c.views[static_cast<std::size_t>(k)];
            const bolt::xport::BaseV& b = v.base;
            const bolt::xport::FormulaV& f = v.formula;
            if (b.has_medium != 0) {
                throw std::runtime_error("cell " + std::to_string(k) + ": a medium fills the region; media are not read yet");
            }
            const std::size_t np = f.pieces.size();
            if (f.present) {
                same(b.pieces.size() == np, k, "the piece count");
            }
            for (std::size_t i = 0; i < np; ++i) {
                const bolt::Piece& q = f.pieces[i];
                if (!b.pieces.empty()) {
                    const bolt::Piece& r = b.pieces[i];
                    same(q.triangle == r.triangle && q.material == r.material && q.mesh == r.mesh && q.plane == r.plane &&
                             q.face == r.face && q.back_across == r.back_across,
                         k, "an index field");
                    for (int a = 0; a < 3; ++a) {
                        same(q.p[static_cast<std::size_t>(a)].x == r.p[static_cast<std::size_t>(a)].x &&
                                 q.p[static_cast<std::size_t>(a)].y == r.p[static_cast<std::size_t>(a)].y &&
                                 q.p[static_cast<std::size_t>(a)].z == r.p[static_cast<std::size_t>(a)].z,
                             k, "a corner");
                    }
                }
                // (a row at a time: the same bytes as a value at a time)
                pp.append_v3(q.p.data(), 3);
                pfr.append_v3(&q.frame.t1, 1);
                pfr.append_v3(&q.frame.t2, 1);
                pfr.append_v3(&q.frame.m, 1);
                pst.append_f32(reinterpret_cast<const float*>(q.st.data()), 6);
            }
            pieces.end();
        }
    }

    void walk_pieces_rest(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string src = "frontend/triangles/ownership.hpp Piece";
        Buf& pa = s.sec("piece.area", Type::F32, 1, D("[pieces]", "area", "m^2", "", src + "::area"));
        Buf& ptri = s.sec("piece.tri", Type::I32, 1, D("[pieces]", "the scene triangle the piece is cut from", "", "", src + "::triangle", Ref::INDEX, "tri.p"));
        Buf& pmat = s.sec("piece.mat", Type::I32, 1, D("[pieces]", "material", "", "", src + "::material", Ref::INDEX, "material.f"));
        Buf& pface = s.sec("piece.face", Type::I32, 1, D("[pieces]", "the cell's face the piece lies in (local number), -1: none", "", "", src + "::face", Ref::INDEX_OR_NEG, "face.f"));
        Buf& pi = s.sec("piece.i", Type::I32, 5, D("[pieces]", "two_sided(formula cell) two_sided(triangle cell) mesh(-1 none) plane(group) back_across", "", "", src));
        Buf& ppart = s.sec("piece.partial", Type::U8, 1, D("[pieces]", "0 opaque, 1 partly covered, 2 alpha-tested", "", "", "frontend/triangles/region_content.hpp partial_"));
        Buf& psol = s.sec("piece.solid", Type::U8, 1, D("[pieces]", "1: the piece is of a closed mesh that transmits (a glass solid)", "", "", "formula_cell.cpp State::solid_piece"));

        std::size_t total_pieces = 0;
        for (int k = 0; k < N; ++k) {
            total_pieces += c.views[static_cast<std::size_t>(k)].formula.pieces.size();
        }
        pi.reserve_elements(total_pieces * 5);
        pa.reserve_elements(total_pieces);
        for (int k = 0; k < N; ++k) {
            const bolt::xport::CellView& v = c.views[static_cast<std::size_t>(k)];
            const bolt::xport::BaseV& b = v.base;
            const bolt::xport::FormulaV& f = v.formula;
            const std::size_t np = f.pieces.size();
            for (std::size_t i = 0; i < np; ++i) {
                const bolt::Piece& q = f.pieces[i];
                pa.f(q.area);
                ptri.i(q.triangle);
                pmat.i(q.material);
                pface.i(q.face);
                const int row[5] = {q.two_sided ? 1 : 0, b.pieces.empty() ? (q.two_sided ? 1 : 0) : (b.pieces[i].two_sided ? 1 : 0), q.mesh, q.plane, q.back_across ? 1 : 0};
                pi.append_int(row, 5);
                ppart.i(i < b.partial.size() ? b.partial[i] : 0);
                psol.i(i < f.solid_piece.size() ? f.solid_piece[i] : 0);
            }
        }
    }

    void walk_pieces_lists(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string src = "frontend/triangles/ownership.hpp Piece";
        Buf& ifc = s.sec("inface.cell_first", Type::I32, 1, D("[cells] + 1", "first face list of each cell", "", "", "region_content.hpp in_face_", Ref::FIRST_LISTS, "inface.first", "cell.i"));
        Buf& iff = s.sec("inface.first", Type::I32, 1, D("[face lists] + 1", "first piece of each face's list (pieces lying in the face)", "", "", "region_content.hpp in_face_", Ref::FIRST, "inface.piece", "face.f"));
        Buf& ifp = s.sec("inface.piece", Type::I32, 1, D("[list items]", "piece (the cell's local number)", "", "", "region_content.hpp in_face_", Ref::INDEX, "piece.p"));
        Ragged inface_cells(ifc, iff, true), inface_rows(iff, ifp);

        Buf& tmf = s.sec("ptree.member_first", Type::I32, 1, D("[cells] + 1", "first tree member of each cell", "", "", "frontend/triangles/piece_tree.hpp members_", Ref::FIRST, "ptree.member", "cell.i"));
        Buf& tm = s.sec("ptree.member", Type::I32, 1, D("[tree members]", "piece, in the order the leaves hold them", "", "", "piece_tree.hpp members_", Ref::INDEX, "piece.p"));
        Buf& tnf = s.sec("ptree.node_first", Type::I32, 1, D("[cells] + 1", "first tree node of each cell", "", "", "piece_tree.hpp nodes_", Ref::FIRST, "ptree.node_i", "cell.i"));
        Buf& tni = s.sec("ptree.node_i", Type::I32, 3, D("[tree nodes]", "first count second: leaf members first..first+count (local to the cell's members), second child node (local), 0: none", "", "", "piece_tree.hpp Node"));
        Buf& tnb = s.sec("ptree.node_f", Type::F32, 6, D("[tree nodes]", "lo(3) hi(3) of the box", "m", "cell", "piece_tree.hpp Node"));
        Buf& tol = s.sec("cell.tolerance", Type::F32, 1, D("[cells]", "length within which a point lies on a surface's plane", "m", "", "region_content.hpp tolerance_"));
        Ragged members(tmf, tm), nodes(tnf, tni);

        // Emitters.
        const std::string es = "frontend/triangles/region_emitters.hpp";
        Buf& ef = s.sec("emitter.first", Type::I32, 1, D("[cells] + 1", "first emitter of each cell", "", "", es + " list_", Ref::FIRST, "emitter.piece", "cell.i"));
        Buf& ep = s.sec("emitter.piece", Type::I32, 1, D("[emitters]", "the emitting piece (local to the cell)", "", "", es + " Emitter::piece", Ref::INDEX, "piece.p"));
        Buf& eb = s.sec("emitter.back", Type::U8, 1, D("[emitters]", "1: the emitting side is the back", "", "", es + " Emitter::back"));
        Buf& er = s.sec("emitter.f", Type::F32, 16, D("[emitters]", "radiance(3) area p0(3) p1(3) p2(3) normal(3)", "W/(sr m^2), m^2, m", "cell", es + " Emitter"));
        Buf& ecf = s.sec("emitter.cum_first", Type::I32, 1, D("[cells] + 1", "first cumulative value of each cell", "", "", es + " cumulative_", Ref::FIRST, "emitter.cumulative", "cell.i"));
        Buf& ec = s.sec("emitter.cumulative", Type::F32, 1, D("[cumulative values]", "the cumulative power share by emitter", "", "", es + " cumulative_"));
        Buf& esf = s.sec("emitter.share_first", Type::I32, 1, D("[cells] + 1", "first share of each cell", "", "", es + " share_", Ref::FIRST, "emitter.share", "cell.i"));
        Buf& esh = s.sec("emitter.share", Type::F32, 1, D("[shares]", "the power share by emitter", "", "", es + " share_"));
        Buf& etot = s.sec("emitter.total", Type::F32, 1, D("[cells]", "total power of the cell's emitters", "", "", es + " total_"));
        Buf& enf = s.sec("emitter.node_first", Type::I32, 1, D("[cells] + 1", "first emitter-tree node of each cell", "", "", es + " nodes_", Ref::FIRST, "emitter.node_i", "cell.i"));
        Buf& eni = s.sec("emitter.node_i", Type::I32, 4, D("[emitter nodes]", "left right first count (children local to the cell, -1: none; first/count into emitter.order of the cell)", "", "", es + " Node"));
        Buf& enb = s.sec("emitter.node_f", Type::F32, 8, D("[emitter nodes]", "lo(3) hi(3) share_min per_area_min", "m", "cell", es + " Node"));
        Buf& eof = s.sec("emitter.order_first", Type::I32, 1, D("[cells] + 1", "first order value of each cell", "", "", es + " order_", Ref::FIRST, "emitter.order", "cell.i"));
        Buf& eo = s.sec("emitter.order", Type::I32, 1, D("[order values]", "emitter numbers in tree order", "", "", es + " order_", Ref::INDEX, "emitter.piece"));
        Ragged emit_cells(ef, ep), cum_cells(ecf, ec), share_cells(esf, esh), node_cells(enf, eni), order_cells(eof, eo);

        // Glass bodies by face.
        const std::string bs = "frontend/triangles/blocked.hpp BodySection";
        Buf& bcf = s.sec("body.cell_first", Type::I32, 1, D("[cells] + 1", "first face list of each cell", "", "", "triangle_region.cpp Parts::bodies", Ref::FIRST_LISTS, "body.first", "cell.i"));
        Buf& bff = s.sec("body.first", Type::I32, 1, D("[face lists] + 1", "first body of each face (the transmitting closed meshes' cross sections that reach it)", "", "", "triangle_region.cpp Parts::bodies", Ref::FIRST, "body.mat", "face.f"));
        Buf& bm = s.sec("body.mat", Type::I32, 1, D("[bodies]", "the body's material", "", "", bs + "::material", Ref::INDEX, "material.f"));
        const SetSections bsec = declare_set(s, "body.section", "body.mat", "body", bs + "::section");
        Ragged body_cells(bcf, bff, true), body_faces(bff, bm), body_owner(*bsec.owner_first, *bsec.polys), body_poly(*bsec.poly_first, *bsec.vertices);

        // The formula cell's tree of solids and its counts.
        Buf& smf = s.sec("solid.member_first", Type::I32, 1, D("[cells] + 1", "first member of each cell's tree of glass solids", "", "", "formula_cell.cpp State::solid_index", Ref::FIRST, "solid.member", "cell.i"));
        Buf& sm = s.sec("solid.member", Type::I32, 1, D("[solid members]", "piece lying in no face of a transmitting closed mesh", "", "", "formula_cell.cpp SolidIndex", Ref::INDEX, "piece.p"));
        Buf& snf = s.sec("solid.node_first", Type::I32, 1, D("[cells] + 1", "first node of each cell's solid tree", "", "", "formula_geometry.hpp TriangleTree::nodes_", Ref::FIRST, "solid.node_i", "cell.i"));
        Buf& sni = s.sec("solid.node_i", Type::I32, 3, D("[solid nodes]", "first count second (as ptree.node_i)", "", "", "formula_geometry.hpp TriangleTree::Node"));
        Buf& snb = s.sec("solid.node_f", Type::F32, 6, D("[solid nodes]", "lo(3) hi(3)", "m", "cell", "formula_geometry.hpp TriangleTree::Node"));
        Ragged solid_members(smf, sm), solid_nodes(snf, sni);
        Buf& cc = s.sec("cell.counts", Type::I32, 6, D("[cells]", "l_p l_d l_u emitter_points order direction_tent", "", "", "include/bolt/frontend/formula/formula_cell.hpp FormulaCounts"));

        for (int k = 0; k < N; ++k) {
            const bolt::xport::CellView& v = c.views[static_cast<std::size_t>(k)];
            const bolt::xport::BaseV& b = v.base;
            const bolt::xport::FormulaV& f = v.formula;
            const std::size_t np = f.pieces.size();
            (void)np;
            const std::size_t nf = c.carrier->cell(k).geometry.faces.size();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (fi < b.in_face.size()) {
                    for (const int p : b.in_face[fi]) {
                        ifp.i(p);
                    }
                }
                inface_rows.end();
            }
            inface_cells.end();
            tm.append_int(b.tree_members.data(), b.tree_members.size());
            members.end();
            for (const auto& n : b.tree_nodes) {
                tni.i(n.first);
                tni.i(n.count);
                tni.i(n.second);
                tnb.v3(n.lo);
                tnb.v3(n.hi);
            }
            nodes.end();
            tol.f(b.tolerance);
            // emitters
            for (const auto& e : b.emitters) {
                ep.i(e.piece);
                eb.i(e.back);
                er.v3(e.radiance);
                er.f(e.area);
                for (const auto& p : e.p) {
                    er.v3(p);
                }
                er.v3(e.normal);
            }
            emit_cells.end();
            for (const bolt::Real x : b.cumulative) {
                ec.f(x);
            }
            cum_cells.end();
            for (const bolt::Real x : b.share) {
                esh.f(x);
            }
            share_cells.end();
            etot.f(b.total);
            for (const auto& n : b.emitter_nodes) {
                eni.i(n.left);
                eni.i(n.right);
                eni.i(n.first);
                eni.i(n.count);
                enb.v3(n.lo);
                enb.v3(n.hi);
                enb.f(n.share_min);
                enb.f(n.per_area_min);
            }
            node_cells.end();
            for (const int o : b.emitter_order) {
                eo.i(o);
            }
            order_cells.end();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (fi < b.bodies.size()) {
                    for (const auto& body : b.bodies[fi]) {
                        bm.i(body.material);
                        for (const bolt::Polygon& pg : body.section) {
                            bsec.polys->i(static_cast<long long>(pg.size()));
                            for (const bolt::Vec2& p : pg) {
                                bsec.vertices->v2(p);
                            }
                            body_poly.end();
                        }
                        body_owner.end();
                    }
                }
                body_faces.end();
            }
            body_cells.end();
            for (const int m : f.solid.members) {
                sm.i(m);
            }
            solid_members.end();
            for (const auto& n : f.solid.nodes) {
                sni.i(n.first);
                sni.i(n.count);
                sni.i(n.second);
                snb.v3(n.lo);
                snb.v3(n.hi);
            }
            solid_nodes.end();
            cc.i(f.l_p);
            cc.i(f.l_d);
            cc.i(f.l_u);
            cc.i(f.emitter_points);
            cc.i(f.order);
            cc.i(f.direction_tent);
        }
    }

    void walk_pieces(Sink& s, const Ctx& c) {
        walk_pieces_corners(s, c);
        walk_pieces_rest(s, c);
        walk_pieces_lists(s, c);
    }

}  // namespace exporter
