#include "bolt/unified/answer_export.hpp"
#include "bolt/core/fast.hpp"
#include "bolt/unified/locate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        bool locate_fast() {
            static const bool on = [] {
                const char* v = fast_setting("BOLT_LOCATE_FAST");
                return v != nullptr && v[0] != '\0' && v[0] != '0';
            }();
            return on;
        }

        // polygon.cpp's own orient, the same arithmetic: cross(b - a, p - a) in one fixed order of the ends.
        Real orient(Vec2 a, Vec2 b, Vec2 p) {
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            if (forward) {
                return cross(b - a, p - a);
            }
            return -cross(a - b, p - b);
        }

        // inside_margin (polygon.cpp) with the edges' lengths given; it returns as soon as the running
        // minimum is below `floor` (a value below the floor, not the margin).
        Real margin_above(const Polygon& convex, const std::vector<Real>& lengths, Vec2 p, Real floor) {
            Real m = INFINITY;
            const size_t n = convex.size();
            for (size_t i = 0; i < n; ++i) {
                const Real len = lengths[i];
                if (len == 0.0) {
                    continue;
                }
                m = std::min(m, orient(convex[i], convex[(i + 1) % n], p) / len);
                if (m < floor) {
                    return m;
                }
            }
            return m;
        }

    }  // namespace

    EntryLocator::EntryLocator(const CellGeometry& geometry, const CellEntries& entries)
        : geometry_(&geometry), entries_(&entries) {
        faces_.resize(geometry.faces.size());
        for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
            const FaceGeometry& g = geometry.faces[f];
            Face& face = faces_[f];
            bounds(g.polygon, face.lo, face.hi);
            face.frame = g.frame();
            face.pieces.resize(static_cast<std::size_t>(g.grid.nu) * g.grid.nv);
        }
        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
            const EntryPiece& pc = entries.pieces[p];
            const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(pc.face)];
            faces_[static_cast<std::size_t>(pc.face)]
                .pieces[static_cast<std::size_t>(pc.iu + g.grid.nu * pc.iv)]
                .push_back(static_cast<int>(p));
        }
        fast_ = locate_fast();
        if (fast_) {
            lengths_.resize(entries.pieces.size());
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                for (const Polygon& poly : entries.pieces[p].polygons) {
                    std::vector<Real> l(poly.size());
                    for (std::size_t i = 0; i < poly.size(); ++i) {
                        const Vec2 e = poly[(i + 1) % poly.size()] - poly[i];
                        l[i] = std::sqrt(dot(e, e));
                    }
                    lengths_[p].push_back(std::move(l));
                }
            }
        }
    }

    int EntryLocator::find(int face, Vec2 st, Vec3 w, bool* out) const {
        const Face& fc = faces_[static_cast<std::size_t>(face)];
        const FaceGeometry& g = geometry_->faces[static_cast<std::size_t>(face)];
        const Real wn = dot(w, fc.frame.m);
        if (wn == 0.0 || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y)) {
            return -1;
        }
        const bool leaving = wn > 0.0;
        if (out) {
            *out = leaving;
        }
        const int nu = g.grid.nu, nv = g.grid.nv;
        const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
        const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
        const std::vector<int>& here = fc.pieces[static_cast<std::size_t>(iu + nu * iv)];
        // The pieces that hold the point closed; of several, the one the half-open rule
        // names; of none (a rounding gap), the nearest within the settle margin.
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        Real best = -std::numeric_limits<Real>::infinity();
        const Real settle = -numerics().entry_settle / std::max(nu, nv);
        for (const int pid : here) {
            Real margin = -std::numeric_limits<Real>::infinity();
            bool half = false;
            const std::vector<Polygon>& polygons = entries_->pieces[static_cast<std::size_t>(pid)].polygons;
            for (std::size_t k = 0; k < polygons.size(); ++k) {
                const Polygon& poly = polygons[k];
                if (fast_) {
                    // A margin below the settle margin names no piece (closed needs >= 0, the nearest
                    // needs >= settle, and a piece of a margin above it beats it); half-open needs >= 0.
                    const Real m = margin_above(poly, lengths_[static_cast<std::size_t>(pid)][k], st, settle);
                    margin = std::max(margin, m);
                    half = half || (m >= 0.0 && holds_half_open(poly, st));
                } else {
                    margin = std::max(margin, inside_margin(poly, st));
                    half = half || holds_half_open(poly, st);
                }
            }
            if (margin >= 0.0) {
                closed += 1;
                found = pid;
            }
            if (half) {
                open += 1;
                open_piece = pid;
            }
            if (margin > best) {
                best = margin;
                best_piece = pid;
            }
        }
        int piece = -1;
        if (closed == 1) {
            piece = found;
        } else if (closed > 1 && open == 1) {
            piece = open_piece;
        } else if (best_piece >= 0 && best >= settle) {
            piece = best_piece;
        }
        if (piece < 0) {
            return -1;
        }
        const int square = face_square_of(fc.frame, w, geometry_->K);
        const EntryGroup& group = leaving ? entries_->out_group[static_cast<std::size_t>(piece)]
                                          : entries_->in_group[static_cast<std::size_t>(piece)];
        return group.first + square;
    }

    void EntryLocator::export_to(AnswerTables* t) const {
        t->entry_settle = numerics().entry_settle;
        t->K = geometry_->K;
        t->cell_first.clear();
        t->cell_pieces.clear();
        if (answer_detail::AnswerExport::current) {
            size_t grid_cells = 0;
            for (const auto& face : faces_)
                grid_cells += face.pieces.size();
            t->cell_first.reserve(grid_cells + 1);
            t->entry_poly_first.reserve(entries_->pieces.size() + 1);
            t->in_group_first.reserve(entries_->in_group.size());
            t->out_group_first.reserve(entries_->out_group.size());
            t->in_ref_piece.reserve(entries_->in_ref.size());
            t->out_ref_piece.reserve(entries_->out_ref.size());
        }
        for (std::size_t f = 0; f < faces_.size(); ++f) {
            const Face& fc = faces_[f];
            AnswerTables::Face& out = t->faces.at(f);
            out.lo = fc.lo;
            out.hi = fc.hi;
            out.frame = fc.frame;
            out.nu = geometry_->faces[f].grid.nu;
            out.nv = geometry_->faces[f].grid.nv;
            out.cells_first = static_cast<int>(t->cell_first.size());
            for (const std::vector<int>& cell : fc.pieces) {
                t->cell_first.push_back(static_cast<int>(t->cell_pieces.size()));
                t->cell_pieces.insert(t->cell_pieces.end(), cell.begin(), cell.end());
            }
        }
        // One offset past the last cell: cell_first[c + 1] ends cell c of every face (cells are contiguous).
        t->cell_first.push_back(static_cast<int>(t->cell_pieces.size()));
        t->entry_poly_first.clear();
        t->poly_vertex_first.clear();
        for (const EntryPiece& pc : entries_->pieces) {
            t->entry_poly_first.push_back(static_cast<int>(t->poly_vertex_first.size()));
            for (const Polygon& poly : pc.polygons) {
                t->poly_vertex_first.push_back(static_cast<int>(t->vertices.size()));
                t->vertices.insert(t->vertices.end(), poly.begin(), poly.end());
            }
        }
        t->entry_poly_first.push_back(static_cast<int>(t->poly_vertex_first.size()));
        t->poly_vertex_first.push_back(static_cast<int>(t->vertices.size()));
        t->in_group_first.clear();
        t->out_group_first.clear();
        for (const EntryGroup& g : entries_->in_group) {
            t->in_group_first.push_back(g.first);
        }
        for (const EntryGroup& g : entries_->out_group) {
            t->out_group_first.push_back(g.first);
        }
        t->in_ref_piece.clear();
        t->out_ref_piece.clear();
        for (const EntryRef& r : entries_->in_ref) {
            t->in_ref_piece.push_back(r.piece);
        }
        for (const EntryRef& r : entries_->out_ref) {
            t->out_ref_piece.push_back(r.piece);
        }
    }

}  // namespace bolt
