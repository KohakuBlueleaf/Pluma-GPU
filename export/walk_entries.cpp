// The entries of each cell (the unknowns on its faces), their numbering, the locator and the reconstruction.
#include "walk.hpp"

namespace exporter {

    void walk_entries(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string src = "unified/entries.hpp";
        // Entry pieces by cell: face, iu, iv, area and their polygons.
        Buf& epf = s.sec("entry.piece.first", Type::I32, 1, D("[cells] + 1", "first entry piece of each cell", "", "", src + " CellEntries::pieces", Ref::FIRST, "entry.piece.i", "cell.i"));
        Buf& epi = s.sec("entry.piece.i", Type::I32, 3, D("[entry pieces]", "face iu iv", "", "", src + " EntryPiece", Ref::NONE));
        Buf& epa = s.sec("entry.piece.area", Type::F32, 1, D("[entry pieces]", "area", "face units^2", "face s,t", src + " EntryPiece::area"));
        Buf& epp = s.sec("entry.piece.poly_first", Type::I32, 1, D("[entry pieces] + 1", "first polygon of each entry piece", "", "", src + " EntryPiece::polygons", Ref::FIRST, "entry.poly.v_count", "entry.piece.i"));
        Buf& evc = s.sec("entry.poly.v_count", Type::I32, 1, D("[polygons]", "vertex count of the polygon", "", "", src + " EntryPiece::polygons"));
        Buf& evf = s.sec("entry.poly.v_first", Type::I32, 1, D("[polygons] + 1", "first vertex of each polygon", "", "", src, Ref::FIRST, "entry.poly.v", "entry.poly.v_count"));
        Buf& ev = s.sec("entry.poly.v", Type::F32, 2, D("[vertices]", "vertex (s t)", "face units", "face s,t", src + " EntryPiece::polygons"));
        Ragged ep_cells(epf, epi), ep_polys(epp, evc), ep_verts(evf, ev);
        // Groups and refs of the in side and the out side.
        for (int side = 0; side < 2; ++side) {
            const std::string n = side == 0 ? "in" : "out";
            const std::string sd = side == 0 ? "in" : "out";
            (void)sd;
        }
        Buf& gif = s.sec("entry.in_group.first", Type::I32, 1, D("[cells] + 1", "first in-group of each cell", "", "", src + " in_group", Ref::FIRST, "entry.in_group", "cell.i"));
        Buf& gi = s.sec("entry.in_group", Type::I32, 2, D("[in groups]", "first count (entries of the group)", "", "", src + " EntryGroup"));
        Buf& gof = s.sec("entry.out_group.first", Type::I32, 1, D("[cells] + 1", "first out-group of each cell", "", "", src + " out_group", Ref::FIRST, "entry.out_group", "cell.i"));
        Buf& go = s.sec("entry.out_group", Type::I32, 2, D("[out groups]", "first count (entries of the group)", "", "", src + " EntryGroup"));
        Buf& rif = s.sec("entry.in_ref.first", Type::I32, 1, D("[cells] + 1", "first in-entry of each cell", "", "", src + " in_ref", Ref::FIRST, "entry.in_ref", "cell.i"));
        Buf& ri = s.sec("entry.in_ref", Type::I32, 2, D("[in entries of all cells]", "entry piece, square (local to the cell)", "", "", src + " EntryRef"));
        Buf& rof = s.sec("entry.out_ref.first", Type::I32, 1, D("[cells] + 1", "first out-entry of each cell", "", "", src + " out_ref", Ref::FIRST, "entry.out_ref", "cell.i"));
        Buf& ro = s.sec("entry.out_ref", Type::I32, 2, D("[out entries of all cells]", "entry piece, square (local to the cell)", "", "", src + " EntryRef"));
        Buf& mif = s.sec("entry.in_measure.first", Type::I32, 1, D("[cells] + 1", "first in-measure of each cell", "", "", src + " in_measure", Ref::FIRST, "entry.in_measure", "cell.i"));
        Buf& mi = s.sec("entry.in_measure", Type::F32, 1, D("[in entries of all cells]", "the entry's measure", "m^2 sr", "cell", src + " in_measure"));
        Buf& mof = s.sec("entry.out_measure.first", Type::I32, 1, D("[cells] + 1", "first out-measure of each cell", "", "", src + " out_measure", Ref::FIRST, "entry.out_measure", "cell.i"));
        Buf& mo = s.sec("entry.out_measure", Type::F32, 1, D("[out entries of all cells]", "the entry's measure", "m^2 sr", "cell", src + " out_measure"));
        Ragged gin(gif, gi), gout(gof, go), rin(rif, ri), rout(rof, ro), min(mif, mi), mout(mof, mo);
        // Neighbours and across: lists by entry piece.
        const char* names[2] = {"neighbours", "across"};
        Buf* nb_cell[2];
        Buf* nb_first[2];
        Buf* nb_piece[2];
        Buf* nb_len[2];
        for (int k = 0; k < 2; ++k) {
            const std::string p = std::string("entry.") + names[k];
            nb_piece[k] = &s.sec(p + ".piece", Type::I32, 1, D("[list items]", "entry piece of the neighbour", "", "", src + " EntryNeighbour", Ref::INDEX, "entry.piece.i"));
            nb_len[k] = &s.sec(p + ".length", Type::F32, 1, D("[list items]", "shared length", "face units", "face", src + " EntryNeighbour::length"));
            nb_first[k] = &s.sec(p + ".first", Type::I32, 1, D("[lists] + 1", "first item of each list (one list per entry piece)", "", "", src + " CellEntries::" + names[k], Ref::FIRST, p + ".piece", "entry.piece.i"));
            nb_cell[k] = &s.sec(p + ".cell_first", Type::I32, 1, D("[cells] + 1", "first list of each cell", "", "", src, Ref::FIRST_LISTS, p + ".first", "cell.i"));
        }
        // The first array of a list of lists counts lists, so its owner is the lists' own section: use item sections.
        Ragged nb_rows[2] = {Ragged(*nb_first[0], *nb_piece[0]), Ragged(*nb_first[1], *nb_piece[1])};
        Ragged nb_cells[2] = {Ragged(*nb_cell[0], *nb_first[0], true), Ragged(*nb_cell[1], *nb_first[1], true)};
        // Numbering.
        Buf& igf = s.sec("num.in_global.first", Type::I32, 1, D("[cells] + 1", "first in-entry of each cell", "", "", "backend/assembly/assembled.hpp EntryNumbering::in_global", Ref::FIRST, "num.in_global", "cell.i"));
        Buf& ig = s.sec("num.in_global", Type::I32, 1, D("[in entries of all cells]", "global entry number of the cell's local in-entry", "", "", "assembled.hpp EntryNumbering::in_global", Ref::INDEX, "num.cell_of"));
        Buf& ogf = s.sec("num.out_global.first", Type::I32, 1, D("[cells] + 1", "first out-entry of each cell", "", "", "assembled.hpp EntryNumbering::out_global", Ref::FIRST, "num.out_global", "cell.i"));
        Buf& og = s.sec("num.out_global", Type::I32, 1, D("[out entries of all cells]", "global entry number of the cell's local out-entry", "", "", "assembled.hpp EntryNumbering::out_global", Ref::INDEX, "num.cell_of"));
        Buf& cof = s.sec("num.cell_of", Type::I32, 1, D("[entries]", "cell of the global entry", "", "", "assembled.hpp EntryNumbering::cell_of", Ref::INDEX, "cell.i"));
        Buf& lof = s.sec("num.local_of", Type::I32, 1, D("[entries]", "local number of the global entry in its cell and side", "", "", "assembled.hpp EntryNumbering::local_of"));
        Buf& sof = s.sec("num.side_of", Type::I8, 1, D("[entries]", "0 in-entry, 1 out-entry", "", "", "assembled.hpp EntryNumbering::side_of"));
        Buf& pff = s.sec("num.private_first.first", Type::I32, 1, D("[cells] + 1", "first private set of each cell", "", "", "assembled.hpp EntryNumbering::private_first", Ref::FIRST, "num.private_first", "cell.i"));
        Buf& pfv = s.sec("num.private_first", Type::I32, 1, D("[private sets of all cells]", "global unknown number of the set's first unknown", "", "", "assembled.hpp EntryNumbering::private_first"));
        Ragged ing(igf, ig), outg(ogf, og), priv(pff, pfv);

        // The locator and the reconstruction.
        Buf& lff = s.sec("loc.face.first", Type::I32, 1, D("[cells] + 1", "first locator face of each cell", "", "", "unified/locate.hpp EntryLocator::faces_", Ref::FIRST, "loc.face.f", "cell.i"));
        Buf& lf = s.sec("loc.face.f", Type::F32, 13, D("[locator faces]", "lo(2) hi(2) frame t1(3) t2(3) m(3) of the face's lookup grid", "face units", "face", "unified/locate.hpp EntryLocator::Face"));
        Buf& lgf = s.sec("loc.grid.first", Type::I32, 1, D("[locator faces] + 1", "first grid cell of each face", "", "", "locate.hpp Face::pieces", Ref::FIRST_LISTS, "loc.list.first", "loc.face.f"));
        Buf& llf = s.sec("loc.list.first", Type::I32, 1, D("[grid cells] + 1", "first entry-piece number of each grid cell's list", "", "", "locate.hpp Face::pieces", Ref::FIRST, "loc.list", "loc.grid.count"));
        Buf& lgc = s.sec("loc.grid.count", Type::I32, 1, D("[grid cells]", "the number of entry pieces of each lookup grid cell's list", "", "", "locate.hpp Face::pieces"));
        Buf& ll = s.sec("loc.list", Type::I32, 1, D("[list items]", "entry piece (the cell's local number)", "", "", "locate.hpp Face::pieces", Ref::INDEX, "entry.piece.i"));
        Ragged loc_faces(lff, lf), loc_grid(lgf, llf, true), loc_list(llf, ll);
        struct Side {
            Buf *af, *ai, *aff, *lcf, *lf, *lp, *ll;
        };
        Side sd[2];
        for (int k = 0; k < 2; ++k) {
            const std::string p = std::string("recon.") + (k == 0 ? "out" : "in");  // the CPU's axes_[side]: side 1 is the in-entries (reconstruct.cpp)
            sd[k].ai = &s.sec(p + ".axis_i", Type::I32, 4, D("[entry pieces]", "lo(2) hi(2): the neighbour entry piece along each axis", "", "", "backend/read/reconstruct.hpp AxisInfo::lo, hi"));
            sd[k].aff = &s.sec(p + ".axis_f", Type::F32, 9, D("[entry pieces]", "d_lo(2) d_hi(2) centre(2) extent(2) reach", "face units", "face", "reconstruct.hpp AxisInfo"));
            sd[k].af = &s.sec(p + ".axis_first", Type::I32, 1, D("[cells] + 1", "first axis record of each cell", "", "", "reconstruct.hpp axes_", Ref::FIRST, p + ".axis_i", "cell.i"));
            sd[k].lp = &s.sec(p + ".link_piece", Type::I32, 1, D("[link items]", "linked entry piece", "", "", "reconstruct.hpp link_", Ref::INDEX, "entry.piece.i"));
            sd[k].ll = &s.sec(p + ".link_length", Type::F32, 1, D("[link items]", "length of the shared edge", "face units", "face", "reconstruct.hpp link_"));
            sd[k].lf = &s.sec(p + ".link_first", Type::I32, 1, D("[links] + 1", "first item of each link list", "", "", "reconstruct.hpp link_", Ref::FIRST, p + ".link_piece", p + ".axis_i"));
            sd[k].lcf = &s.sec(p + ".link_cell_first", Type::I32, 1, D("[cells] + 1", "first link list of each cell", "", "", "reconstruct.hpp link_", Ref::FIRST_LISTS, p + ".link_first", "cell.i"));
        }
        Ragged axis_cells[2] = {Ragged(*sd[0].af, *sd[0].ai), Ragged(*sd[1].af, *sd[1].ai)};
        Ragged link_rows[2] = {Ragged(*sd[0].lf, *sd[0].lp), Ragged(*sd[1].lf, *sd[1].lp)};
        Ragged link_cells[2] = {Ragged(*sd[0].lcf, *sd[0].lf, true), Ragged(*sd[1].lcf, *sd[1].lf, true)};

        const bolt::EntryNumbering& num = c.assembled->numbering;
        for (int k = 0; k < N; ++k) {
            const bolt::CellEntries& e = c.assembled->cell_entries[static_cast<std::size_t>(k)];
            for (const bolt::EntryPiece& p : e.pieces) {
                epi.i(p.face);
                epi.i(p.iu);
                epi.i(p.iv);
                epa.f(p.area);
                for (const bolt::Polygon& pg : p.polygons) {
                    evc.i(static_cast<long long>(pg.size()));
                    for (const bolt::Vec2& v : pg) {
                        ev.v2(v);
                    }
                    ep_verts.end();
                }
                ep_polys.end();
            }
            ep_cells.end();
            for (const bolt::EntryGroup& g : e.in_group) {
                gi.i(g.first);
                gi.i(g.count);
            }
            gin.end();
            for (const bolt::EntryGroup& g : e.out_group) {
                go.i(g.first);
                go.i(g.count);
            }
            gout.end();
            for (const bolt::EntryRef& r : e.in_ref) {
                ri.i(r.piece);
                ri.i(r.square);
            }
            rin.end();
            for (const bolt::EntryRef& r : e.out_ref) {
                ro.i(r.piece);
                ro.i(r.square);
            }
            rout.end();
            for (const bolt::Real m : e.in_measure) {
                mi.f(m);
            }
            min.end();
            for (const bolt::Real m : e.out_measure) {
                mo.f(m);
            }
            mout.end();
            const std::vector<std::vector<bolt::EntryNeighbour>>* lists[2] = {&e.neighbours, &e.across};
            for (int q = 0; q < 2; ++q) {
                for (const auto& list : *lists[q]) {
                    for (const bolt::EntryNeighbour& n : list) {
                        nb_piece[q]->i(n.piece);
                        nb_len[q]->f(n.length);
                    }
                    nb_rows[q].end();
                }
                nb_cells[q].end();
            }
            for (const int g : num.in_global[static_cast<std::size_t>(k)]) {
                ig.i(g);
            }
            ing.end();
            for (const int g : num.out_global[static_cast<std::size_t>(k)]) {
                og.i(g);
            }
            outg.end();
            for (const int g : num.private_first[static_cast<std::size_t>(k)]) {
                pfv.i(g);
            }
            priv.end();
            const bolt::xport::CellEntryV& ev2 = c.entry_views[static_cast<std::size_t>(k)];
            for (const auto& f : ev2.locator) {
                lf.v2(f.lo);
                lf.v2(f.hi);
                lf.v3(f.frame.t1);
                lf.v3(f.frame.t2);
                lf.v3(f.frame.m);
                for (const auto& gridcell : f.pieces) {
                    lgc.i(static_cast<long long>(gridcell.size()));
                    for (const int p : gridcell) {
                        ll.i(p);
                    }
                    loc_list.end();
                }
                loc_grid.end();
            }
            loc_faces.end();
            for (int q = 0; q < 2; ++q) {
                for (const auto& a : ev2.axes[q]) {
                    for (int j = 0; j < 2; ++j) {
                        sd[q].ai->i(a.lo[j]);
                    }
                    for (int j = 0; j < 2; ++j) {
                        sd[q].ai->i(a.hi[j]);
                    }
                    for (int j = 0; j < 2; ++j) {
                        sd[q].aff->f(a.d_lo[j]);
                    }
                    for (int j = 0; j < 2; ++j) {
                        sd[q].aff->f(a.d_hi[j]);
                    }
                    sd[q].aff->v2(a.centre);
                    sd[q].aff->v2(a.extent);
                    sd[q].aff->f(a.reach);
                }
                axis_cells[q].end();
                for (const auto& list : ev2.link[q]) {
                    for (const auto& l : list) {
                        sd[q].lp->i(l.piece);
                        sd[q].ll->f(l.length);
                    }
                    link_rows[q].end();
                }
                link_cells[q].end();
            }
        }
        for (int g = 0; g < num.entry_count; ++g) {
            cof.i(num.cell_of[static_cast<std::size_t>(g)]);
            lof.i(num.local_of[static_cast<std::size_t>(g)]);
            sof.i(num.side_of[static_cast<std::size_t>(g)]);
        }
        (void)ing;
        (void)outg;
    }

}  // namespace exporter
