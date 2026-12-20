// The entry locator (unified/locate.cpp EntryLocator::find): the entry piece of a face that holds a point (s t), by the
// face's lookup grid and the pieces' polygons.
#pragma once
#include "src/read/physics/cell.cuh"
#include "src/read/physics/face_tables.cuh"
#include "src/read/physics/walk_counters.cuh"
#include "src/read/physics/squares.cuh"
#include "src/read/physics/team.cuh"

namespace bcu {

    // The entry piece (the cell's local number) of `face` that holds st; -1 where none does, or w lies in the face, or st is
    // outside the face's box. `entry_settle`: the margin a point may lie outside every piece and still be settled into the
    // nearest (core/numerics.hpp). *leaves: w goes out of the cell through the face; *square: the direction's square.
    // The team goes through the pieces of the face's grid cell SIZE at a time (the answer is the same for any team). A thread alone with `few` >= 0: where it would go
    // through more pieces than that, LOCATE_LATER is the answer (a warp then takes the line).
    constexpr int LOCATE_LATER = -2;
    template <class Team>
    BCU_FN int locate_entry_piece(const Team& team, const SceneView& s, int cell, int face, float2 st, float3 w, float entry_settle, bool* leaves,
                                  int* square, int few = -1) {
        const int row = s.loc_face_first[cell] + face;
        const float* f = s.loc_face + 13 * row;
        const float2 lo = make2(f[0], f[1]), hi = make2(f[2], f[3]);
        const float3 m = make3(f[10], f[11], f[12]);
        const float wn = dot(w, m);
        if (wn == 0.0f || !(st.x >= lo.x && st.x <= hi.x && st.y >= lo.y && st.y <= hi.y)) {
            return -1;
        }
        *leaves = wn > 0.0f;
        const int frow = s.face_first[cell] + face;
        const int nu = s.face_i[3 * frow + 1], nv = s.face_i[3 * frow + 2];
        const int iu = interval_of((st.x - lo.x) / (hi.x - lo.x), nu);
        const int iv = interval_of((st.y - lo.y) / (hi.y - lo.y), nv);
        const int grid = s.loc_grid_first[row] + iu + nu * iv;
        const int begin = s.loc_list_first[grid], count = s.loc_grid_count[grid];
        // The pieces that hold the point closed; of several, the one the half-open rule names; of none (a rounding gap),
        // the nearest within the settle margin.
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        float best = -INF;
        // margins: the margin of each piece is wanted too (the nearest piece, where none holds the point); else only whether it holds it.
        const auto account = [&](int pid, float margin, bool is_closed, bool half) {
            if (is_closed) {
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
        };
        // The tests of one polygon of a piece: with margins the margin and the half-open rule, else whether it holds the point.
        const auto test_polygon = [&](int poly, bool margins, float* margin, bool* is_closed, bool* half) {
            const float* v = s.entry_poly_v + 2 * s.entry_poly_vfirst[poly];
            const int vn = s.entry_poly_count[poly];
            if (margins) {
                polygon_tests(v, vn, st, margin, half);
                *is_closed = *margin >= 0.0f;
            } else {
                *is_closed = polygon_closed(v, vn, st, half);
            }
        };
        // The pieces of a chunk of the list (one a lane) are accounted together, in the order of the list: the closed ones counted and the last of them kept, the half-open
        // likewise, and the first of those with the largest margin where it beats the best so far.
        const auto account_chunk = [&](int pid, float margin, bool is_closed, bool half, bool valid) {
            const unsigned closed_mask = team.ballot(valid && is_closed), half_mask = team.ballot(valid && half);
            if (closed_mask != 0u) {
                closed += count_lanes(closed_mask);
                found = team.pick(pid, last_lane(closed_mask));
            }
            if (half_mask != 0u) {
                open += count_lanes(half_mask);
                open_piece = team.pick(pid, last_lane(half_mask));
            }
            const float top = team.largest(valid ? margin : -INF);
            if (top > best) {
                best = top;
                best_piece = team.pick(pid, first_lane(team.ballot(valid && margin == top)));
            }
        };
        const auto scan = [&](const int* pieces, int n, bool margins) {
            for (int base = 0; base < n; base += Team::SIZE) {
                const int k = base + team.lane();
                const bool valid = k < n;
                const int pid = valid ? pieces[k] : -1;
                float margin = -INF;
                bool is_closed = false, half = false;
                if (valid) {
                    const int entry = s.entry_piece_first[cell] + pid;
                    walk_add(WC_CLS_LOC_PIECES, 1);
                    cls_count(0, 1);
                    walk_add(WC_CLS_LOC_POLYS, s.entry_poly_first[entry + 1] - s.entry_poly_first[entry]);
                    cls_count(1, s.entry_poly_first[entry + 1] - s.entry_poly_first[entry]);
                    for (int poly = s.entry_poly_first[entry]; poly < s.entry_poly_first[entry + 1]; ++poly) {
                        float m = -INF;
                        bool c, h;
                        test_polygon(poly, margins, &m, &c, &h);
                        margin = fmaxf(margin, m);
                        is_closed = is_closed || c;
                        half = half || h;
                    }
                }
                account_chunk(pid, margin, is_closed, half, valid);
            }
        };
        // The records of a finer cell: a piece (its number in the cell), how many of its polygons the cell touches, and those polygons, in order.
        const auto scan_records = [&](const int* record, int ints) {  // (no margins: the records are the first look)
            for (int at = 0; at < ints;) {
                const int pid = record[at], polygons = record[at + 1];
                walk_add(WC_CLS_LOC_PIECES, 1);
                cls_count(0, 1);
                walk_add(WC_CLS_LOC_POLYS, polygons);
                cls_count(1, polygons);
                float margin = -INF;
                bool is_closed = false, half = false;
                for (int j = 0; j < polygons; ++j) {
                    float m = -INF;
                    bool c, h;
                    test_polygon(record[at + 2 + j], false, &m, &c, &h);
                    is_closed = is_closed || c;
                    half = half || h;
                }
                account(pid, margin, is_closed, half);
                at += 2 + polygons;
            }
        };
        // The finer cell of the point (face_tables.cpp) lists, in the same order, every piece of the coarse cell's list that could hold it, with the polygons of it the cell
        // touches: where a piece does hold it, the answer is the full list's; where none does (a rounding gap, a point outside every piece), the full list is compared.
        const FaceGrid fg = s.ft_loc_grid[row];
        bool whole = true;
        if (fg.refine > 1) {
            const int r = fg.refine;
            const float fx = (st.x - lo.x) / (hi.x - lo.x) * static_cast<float>(nu) - static_cast<float>(iu);
            const float fy = (st.y - lo.y) / (hi.y - lo.y) * static_cast<float>(nv) - static_cast<float>(iv);
            const int sx = static_cast<int>(fx * static_cast<float>(r)), sy = static_cast<int>(fy * static_cast<float>(r));
            const int su = sx < 0 ? 0 : (sx > r - 1 ? r - 1 : sx), sv = sy < 0 ? 0 : (sy > r - 1 ? r - 1 : sy);
            const int fine = fg.first + (iu * r + su) + fg.nu * (iv * r + sv);
            scan_records(s.ft_loc_list + s.ft_loc_first[fine], s.ft_loc_first[fine + 1] - s.ft_loc_first[fine]);
            whole = closed == 0;
            if (whole) {
                found = -1, open = 0, open_piece = -1, best_piece = -1;
                best = -INF;
                walk_add(WC_CLS_LOC_WHOLE, 1);
            }
        }
        if (whole) {
            if (few >= 0 && count > few) {
                return LOCATE_LATER;
            }
            scan(s.loc_list + begin, count, false);
        }
        if (closed == 0) {
            scan(s.loc_list + begin, count, true);  // (none holds it: the nearest piece, by the margins)
        }
        int piece = -1;
        if (closed == 1) {
            piece = found;
        } else if (closed > 1 && open == 1) {
            piece = open_piece;
        } else if (best_piece >= 0 && best >= -entry_settle / static_cast<float>(nu > nv ? nu : nv)) {
            piece = best_piece;
        }
        if (piece >= 0) {
            *square = face_square_of(make3(f[4], f[5], f[6]), make3(f[7], f[8], f[9]), w, s.cell_i[8 * cell + col::CELL_K]);
        }
        return piece;
    }

    // The entry piece the line of direction w is in at `face` (the piece of the entry the locator names: an out-entry
    // where the line leaves the cell there, an in-entry where it enters); -1 none (formula_cell.cpp, the row's entry).
    template <class Team>
    BCU_FN int line_entry_piece(const Team& team, const SceneView& s, int cell, int face, float2 st, float3 w, float entry_settle, int few = -1) {
        bool leaves = false;
        int square = 0;
        const int piece = locate_entry_piece(team, s, cell, face, st, w, entry_settle, &leaves, &square, few);
        if (piece < 0) {
            return piece == LOCATE_LATER ? LOCATE_LATER : -1;
        }
        if (leaves) {
            const int group = s.entry_out_group_first[cell] + piece;
            const int ref = s.entry_out_ref_first[cell] + s.entry_out_group[2 * group] + square;
            return s.entry_out_ref[2 * ref];
        }
        const int group = s.entry_in_group_first[cell] + piece;
        const int ref = s.entry_in_ref_first[cell] + s.entry_in_group[2 * group] + square;
        return s.entry_in_ref[2 * ref];
    }

}  // namespace bcu
