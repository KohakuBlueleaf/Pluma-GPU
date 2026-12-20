// The formula cell's patches: planes, fragments, patches, the lookups that find a patch from a point.
#include "walk.hpp"

namespace exporter {

    // The patches are four walks (the sections of each are its own, in the order of the container): the planes and fragments, the patches and their adjacency, and the lookups; they run side by side.
    void walk_patches_fragments(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string fp = "frontend/formula/formula_patches.hpp";
        Buf& psi = s.sec("patchset.i", Type::I32, 5, D("[cells]", "present K leaving_count arriving_count first_box (first patch that is a box; box patches belong to media)", "", "", fp + " PatchSet, PatchShape::first_box"));
        // Planes.
        Flat planes(s, "plane.f", Type::F32, 4, "[planes]", "n(3) d: the plane n . x = d that cuts the pieces", "m", "cell", fp + " PatchShape::planes");
        // Fragments.
        Flat fragp(s, "frag.piece", Type::I32, 1, "[fragments]", "the piece the fragment is of (local)", "", "", fp + " Fragment::piece", Ref::INDEX, "piece.p");
        Buf& fi = s.sec("frag.i", Type::I32, 3, D("[fragments]", "entry_piece patch_front patch_back (local; -1 none)", "", "", fp + " Fragment"));
        Buf& ff = s.sec("frag.f", Type::F32, 7, D("[fragments]", "area centroid(3) normal(3)", "m^2, m", "cell", fp + " Fragment"));
        for (int k = 0; k < N; ++k) {
            const bolt::xport::PatchSetV& P = c.views[static_cast<std::size_t>(k)].formula.patches;
            psi.i(P.present ? 1 : 0);
            psi.i(P.K);
            psi.i(P.leaving_count);
            psi.i(P.arriving_count);
            psi.i(P.first_box);
            for (const auto& pl : P.planes) {
                planes.items().v3(pl.first);
                planes.items().f(pl.second);
            }
            planes.end_cell();
            for (const auto& f : P.fragments) {
                fragp.items().i(f.piece);
                const int ids[3] = {f.entry_piece, f.patch[0], f.patch[1]};
                fi.append_int(ids, 3);
                const float measures[7] = {f.area, f.centroid.x, f.centroid.y, f.centroid.z, f.normal.x, f.normal.y, f.normal.z};
                ff.append_f32(measures, 7);
            }
            fragp.end_cell();
        }
    }

    void walk_patches_polygons(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string fp = "frontend/formula/formula_patches.hpp";
        Nested st(s, "frag.st", Type::F32, 2, "frag.piece", "[vertices]", "the fragment's polygon in the face's coordinates (s t)", "face units", "face", fp + " Fragment::st");
        Nested poly(s, "frag.poly", Type::F32, 3, "frag.piece", "[vertices]", "the fragment's polygon in space", "m", "cell", fp + " Fragment::poly");
        for (int k = 0; k < N; ++k) {
            const bolt::xport::PatchSetV& P = c.views[static_cast<std::size_t>(k)].formula.patches;
            for (const auto& f : P.fragments) {
                st.items().append_f32(reinterpret_cast<const float*>(f.st.data()), 2 * f.st.size());
                st.end_list();
                poly.items().append_v3(f.poly.data(), f.poly.size());
                poly.end_list();
            }
            st.end_cell();
            poly.end_cell();
        }
    }

    void walk_patches_patches(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string fp = "frontend/formula/formula_patches.hpp";
        // Patches.
        Flat pm(s, "patch.mat", Type::I32, 1, "[patches]", "material", "", "", fp + " Patch::material", Ref::INDEX, "material.f");
        Buf& pi = s.sec("patch.i", Type::I32, 10, D("[patches]", "side face surface chart uniform diffuse_average box dark leaving_first arriving_first (indices local to the cell's patch set; first = first state of the patch among the cell's leaving / arriving states)", "", "", fp + " Patch, PatchSet::leaving_first_, arriving_first_, dark_"));
        Buf& pf = s.sec("patch.f", Type::F32, 30, D("[patches]", "area frame t1(3) t2(3) m(3) normal(3) rho(3) emitted(3) measure centroid(3) radius half(2) volume extent(3)", "m, m^2", "cell", fp + " Patch"));
        Nested pfr(s, "patch.frag", Type::I32, 1, "patch.mat", "[items]", "fragments of the patch (local)", "", "", fp + " Patch::fragments", Ref::INDEX, "frag.piece");
        Nested hull(s, "patch.hull", Type::F32, 3, "patch.mat", "[vertices]", "the patch's hull polygon", "m", "cell", fp + " Patch::hull");
        Nested nb(s, "patch.nb", Type::I32, 1, "patch.mat", "[items]", "neighbouring patches (local)", "", "", fp + " Patch::neighbours", Ref::INDEX, "patch.mat");
        Nested rnb(s, "patch.rnb", Type::I32, 1, "patch.mat", "[items]", "neighbouring patches of the rows (local)", "", "", fp + " Patch::row_neighbours", Ref::INDEX, "patch.mat");
        // The lookups.
        Nested adj(s, "patchset.adjacent", Type::I32, 1, "patch.mat", "[items]", "patches sharing an edge with the patch (local)", "", "", fp + " PatchShape::adjacent", Ref::INDEX, "patch.mat");
        for (int k = 0; k < N; ++k) {
            const bolt::xport::PatchSetV& P = c.views[static_cast<std::size_t>(k)].formula.patches;
            for (const auto& p : P.patches) {
                pm.items().i(p.material);
                pi.i(p.side);
                pi.i(p.face);
                pi.i(p.surface);
                pi.i(p.chart);
                pi.i(p.uniform);
                pi.i(p.diffuse_average);
                pi.i(p.box);
                pi.i(p.dark);
                pi.i(p.leaving_first);
                pi.i(p.arriving_first);
                pf.f(p.area);
                pf.v3(p.frame.t1);
                pf.v3(p.frame.t2);
                pf.v3(p.frame.m);
                pf.v3(p.normal);
                pf.v3(p.rho);
                pf.v3(p.emitted);
                pf.f(p.measure);
                pf.v3(p.centroid);
                pf.f(p.radius);
                pf.v2(p.half);
                pf.f(p.volume);
                pf.v3(p.extent);
                pfr.items().append_int(p.fragments.data(), p.fragments.size());
                pfr.end_list();
                hull.items().append_v3(p.hull.data(), p.hull.size());
                hull.end_list();
                nb.items().append_int(p.neighbours.data(), p.neighbours.size());
                nb.end_list();
                rnb.items().append_int(p.row_neighbours.data(), p.row_neighbours.size());
                rnb.end_list();
            }
            pm.end_cell();
            pfr.end_cell();
            hull.end_cell();
            nb.end_cell();
            rnb.end_cell();
            for (const auto& l : P.adjacent) {
                adj.items().append_int(l.data(), l.size());
                adj.end_list();
            }
            adj.end_cell();
        }
    }

    void walk_patches_lookups(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string fp = "frontend/formula/formula_patches.hpp";
        Nested cross(s, "patchset.crossing", Type::I32, 1, "piece.p", "[items]", "planes (local) that cross the piece, in the order of its fragment signs", "", "", fp + " PatchShape::crossing", Ref::INDEX, "plane.f");
        Nested pfrag(s, "patchset.piece_fragments", Type::I32, 1, "piece.p", "[items]", "fragments (local) of the piece", "", "", fp + " PatchShape::piece_fragments", Ref::INDEX, "frag.piece");
        Nested sign(s, "patchset.signs", Type::I8, 1, "frag.piece", "[items]", "the fragment's side of each plane of crossing[piece]: 1 or -1", "", "", fp + " PatchShape::signs");
        Flat bysigns(s, "patchset.by_signs", Type::I32, 1, "[items]", "the fragments the (piece, signs) table holds (its key: the fragment's piece and its signs), ascending", "", "", fp + " PatchShape::by_signs", Ref::INDEX, "frag.piece");
        Flat bek(s, "patchset.by_entry.key", Type::I32, 2, "[keys]", "piece, entry_piece of a key of the by_entry table, ascending by (piece, entry_piece)", "", "", fp + " PatchShape::by_entry");
        Nested bef(s, "patchset.by_entry.frag", Type::I32, 1, "patchset.by_entry.key", "[items]", "fragments of the key, in the table's order", "", "", fp + " PatchShape::by_entry", Ref::INDEX, "frag.piece");
        Flat bpk(s, "patchset.by_piece.key", Type::I32, 1, "[keys]", "entry piece of a key of the by_piece table, ascending", "", "", fp + " PatchShape::by_piece");
        Nested bpf(s, "patchset.by_piece.frag", Type::I32, 1, "patchset.by_piece.key", "[items]", "fragments whose entry piece is the key", "", "", fp + " PatchShape::by_piece", Ref::INDEX, "frag.piece");

        for (int k = 0; k < N; ++k) {
            const bolt::xport::PatchSetV& P = c.views[static_cast<std::size_t>(k)].formula.patches;
            const std::size_t np = c.views[static_cast<std::size_t>(k)].formula.pieces.size();
            for (std::size_t i = 0; i < np; ++i) {
                if (i < P.crossing.size()) {
                    cross.items().append_int(P.crossing[i].data(), P.crossing[i].size());
                }
                cross.end_list();
                if (i < P.piece_fragments.size()) {
                    pfrag.items().append_int(P.piece_fragments[i].data(), P.piece_fragments[i].size());
                }
                pfrag.end_list();
            }
            cross.end_cell();
            pfrag.end_cell();
            for (const auto& l : P.signs) {
                for (const char x : l) {
                    sign.items().i(x);
                }
                sign.end_list();
            }
            sign.end_cell();
            bysigns.items().append_int(P.by_signs.data(), P.by_signs.size());
            bysigns.end_cell();
            for (const auto& e : P.by_entry) {
                bek.items().i(e.piece);
                bek.items().i(e.entry);
                bef.items().append_int(e.fragments.data(), e.fragments.size());
                bef.end_list();
            }
            bek.end_cell();
            bef.end_cell();
            for (const auto& e : P.by_piece) {
                bpk.items().i(e.piece);
                bpf.items().append_int(e.fragments.data(), e.fragments.size());
                bpf.end_list();
            }
            bpk.end_cell();
            bpf.end_cell();
        }
    }

    void walk_patches(Sink& s, const Ctx& c) {
        walk_patches_fragments(s, c);
        walk_patches_polygons(s, c);
        walk_patches_patches(s, c);
        walk_patches_lookups(s, c);
    }

}  // namespace exporter
