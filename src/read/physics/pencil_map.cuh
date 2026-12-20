// The visibility maps of the pencils as the direct term reads them (backend/pencil/pencil.hpp, visibility_map.hpp, lookup.cpp, surface.cpp):
// the views' lattices, the first meetings, the lattice cells' planes and surfaces, the three-valued look-up (SEEN, HIDDEN, UNSURE, with the
// reason of the last) and the edge fields. Compiles for the host and the device; no trace call inside (the line of an unsure look-up is the
// caller's).
#pragma once
#include <cfloat>
#include "src/read/physics/cell.cuh"
#include "src/read/physics/scene.cuh"

namespace bcu {

    enum Sight : int { SIGHT_SEEN = 0, SIGHT_HIDDEN = 1, SIGHT_UNSURE = 2 };

    // Why a look-up is unsure (Unsure of lookup.hpp, in its order).
    enum Unsure : int {
        UNSURE_NOT = 0,
        UNSURE_UNCOVERED,
        UNSURE_NO_CELLS,
        UNSURE_UNLENT,
        UNSURE_MANY_PLANES,
        UNSURE_PARTIAL,
        UNSURE_ON_PLANE,
        UNSURE_SURFACE_EDGE,
        UNSURE_SURFACE_FOLD,
        UNSURE_SURFACE_OTHER,
        UNSURE_NO_OWN,
        UNSURE_KINDS
    };

    // A view of a pencil (PencilView): a lattice of lines.
    struct MapView {
        int gv, kind, width, height, border;
        float3 origin, forward, ax, ay;
        float b_lo, b_hi, shift_a, shift_b;
    };

    BCU_FN MapView load_map_view(const SceneView& s, int gv) {
        MapView v;
        const float* f = s.lview_f + 16 * gv;
        const int* i = s.lview_i + 5 * gv;
        v.gv = gv;
        v.kind = i[0];
        v.width = i[1];
        v.height = i[2];
        v.border = i[3];
        v.origin = make3(f[0], f[1], f[2]);
        v.forward = make3(f[3], f[4], f[5]);
        v.ax = make3(f[6], f[7], f[8]);
        v.ay = make3(f[9], f[10], f[11]);
        v.b_lo = f[12];
        v.b_hi = f[13];
        v.shift_a = f[14];
        v.shift_b = f[15];
        return v;
    }

    BCU_FN bool is_parallel(const MapView& v) { return v.kind == 1; }
    BCU_FN float step_a(const MapView& v) { return 2.0f / static_cast<float>(v.width - v.border); }
    BCU_FN float step_b(const MapView& v) { return (v.b_hi - v.b_lo) / static_cast<float>(v.height - v.border); }
    BCU_FN float half_a(const MapView& v) { return 0.5f * step_a(v); }
    BCU_FN float half_b(const MapView& v) { return 0.5f * step_b(v); }
    BCU_FN bool in_face(const MapView& v, float a, float b) { return a >= -1.0f && a <= 1.0f && b >= v.b_lo && b <= v.b_hi; }
    BCU_FN float coord_a(const MapView& v, float i) { return -1.0f + step_a(v) * (i + (v.border ? 0.0f : 0.5f)) + v.shift_a; }
    BCU_FN float coord_b(const MapView& v, float j) { return v.b_lo + step_b(v) * (j + (v.border ? 0.0f : 0.5f)) + v.shift_b; }
    BCU_FN float index_i(const MapView& v, float a) { return (a - v.shift_a + 1.0f) / step_a(v) - (v.border ? 0.0f : 0.5f); }
    BCU_FN float index_j(const MapView& v, float b) { return (b - v.shift_b - v.b_lo) / step_b(v) - (v.border ? 0.0f : 0.5f); }
    BCU_FN float3 view_start(const MapView& v, float a, float b) { return is_parallel(v) ? v.origin + a * v.ax + b * v.ay : v.origin; }
    BCU_FN float3 view_direction(const MapView& v, float a, float b) { return is_parallel(v) ? v.forward : normalize(v.forward + a * v.ax + b * v.ay); }
    BCU_FN float3 view_start_at(const MapView& v, int i, int j) {
        return view_start(v, coord_a(v, static_cast<float>(i)), coord_b(v, static_cast<float>(j)));
    }
    BCU_FN float3 view_direction_at(const MapView& v, int i, int j) {
        return view_direction(v, coord_a(v, static_cast<float>(i)), coord_b(v, static_cast<float>(j)));
    }

    // The first meeting of lattice point (i, j) of the view (PencilHit): its kind, cell, distance and normal.
    struct MapHit {
        int kind, cell;
        float distance;
        float3 normal;
    };

    BCU_FN MapHit load_hit(const SceneView& s, const MapView& v, int i, int j) {
        const int p = s.lhit_cell_first[v.gv] + j * v.width + i;
        MapHit h;
        h.kind = s.lhit_i[3 * p];
        h.cell = s.lhit_cell[p];
        h.distance = s.lhit_f[7 * p + 3];
        h.normal = make3(s.lhit_f[7 * p + 4], s.lhit_f[7 * p + 5], s.lhit_f[7 * p + 6]);
        return h;
    }

    // Whether the first meetings of two lattice cells of one view are not one continuous surface (surface_changes).
    BCU_FN bool surface_changes(const MapView& v, const MapHit& a, int ax, int ay, const MapHit& b, int bx, int by) {
        const bool ha = a.kind != 0, hb = b.kind != 0;
        if (ha != hb) {
            return true;
        }
        if (!ha) {
            return false;
        }
        const bool known = (a.normal.x != 0.0f || a.normal.y != 0.0f || a.normal.z != 0.0f) &&
                           (b.normal.x != 0.0f || b.normal.y != 0.0f || b.normal.z != 0.0f);
        if (!known) {
            return a.cell != b.cell;
        }
        const float3 pa = view_start_at(v, ax, ay) + a.distance * view_direction_at(v, ax, ay);
        const float3 pb = view_start_at(v, bx, by) + b.distance * view_direction_at(v, bx, by);
        const float across = fmaxf(step_a(v) * length(v.ax), step_b(v) * length(v.ay));
        const float size = is_parallel(v) ? across : across * fmaxf(a.distance, b.distance);
        const float3 d = pb - pa;
        return fmaxf(fabsf(dot(a.normal, d)), fabsf(dot(b.normal, d))) > size;
    }

    // The lattice coordinates (a, b) of the point in the view and its distance along the line (perspective) or from the lattice's plane
    // (parallel); false when the point is not ahead of the origin or lies outside the lattice (locate).
    BCU_FN bool locate(const MapView& v, float3 point, float* a, float* b, float* distance) {
        const float3 rel = point - v.origin;
        if (!is_parallel(v)) {
            const float lambda = dot(rel, v.forward);
            if (!(lambda > 0.0f)) {
                return false;
            }
            *a = dot(rel, v.ax) / (lambda * dot(v.ax, v.ax));
            *b = dot(rel, v.ay) / (lambda * dot(v.ay, v.ay));
            *distance = length(rel);
        } else {
            *distance = dot(rel, v.forward);
            if (!(*distance > 0.0f)) {
                return false;
            }
            *a = dot(rel, v.ax) / dot(v.ax, v.ax);
            *b = dot(rel, v.ay) / dot(v.ay, v.ay);
        }
        return in_face(v, *a, *b);
    }

    BCU_FN int nearest_index(float index, int count) {
        const int r = static_cast<int>(lroundf(fminf(fmaxf(index, -1.0e9f), 1.0e9f)));
        return min(max(r, 0), count - 1);
    }

    // The target of the segment from a point to the pencil's source: the origin (perspective), or the point's foot on the plane of the
    // lattice (parallel) (pencil_target).
    BCU_FN float3 pencil_target(const MapView& v, float3 point) {
        if (!is_parallel(v)) {
            return v.origin;
        }
        return point - dot(point - v.origin, v.forward) * v.forward;
    }

    // The number of a lent triangle of the map's table: by (cell, key), -1 where it has none (PencilMap::triangle_of).
    BCU_FN int triangle_of(const SceneView& s, int row, int cell, std::uint64_t key) {
        const int table = s.lmap_i[4 * row + 3];
        if (table < 0) {
            return -1;
        }
        int lo = s.ltri_index_first[table], hi = s.ltri_index_first[table + 1];
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int c = s.ltri_cell[mid];
            const std::uint64_t k = s.ltri_key[mid];
            if (c == cell && k == key) {
                return s.ltri_index[mid];
            }
            if (c < cell || (c == cell && k < key)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return -1;
    }

    // The rule by surface (by_surface): the point's own component, its distance and the lattice cell's groups.
    BCU_FN int by_surface(const SceneView& s, int lcell, int own, float distance, int* why) {
        *why = UNSURE_NO_OWN;
        const int* ci = s.lcell_i + 5 * lcell;
        if (ci[3] != 0) {
            *why = UNSURE_MANY_PLANES;
            return SIGHT_UNSURE;
        }
        const float slack = s.pencil_distance_round * distance;
        bool own_found = false, own_single = false, own_open = false, may_stand = false;
        const int g0 = s.lcell_group_f_first[lcell];
        for (int k = 0; k < ci[4]; ++k) {
            const float nearest = s.lcell_group_f[2 * (g0 + k)], farthest = s.lcell_group_f[2 * (g0 + k) + 1];
            const int* gi = s.lcell_group_i + 3 * (g0 + k);
            const int component = gi[0];
            const bool open = gi[1] != 0;
            const int sheets = gi[2];
            if (component == own) {
                own_found = true;
                own_open = open;
                own_single = !open && sheets == 1;
                continue;
            }
            if (nearest >= distance - slack) {
                continue;
            }
            if (!open && sheets >= 1 && farthest < distance - slack) {
                *why = UNSURE_NOT;
                return SIGHT_HIDDEN;
            }
            may_stand = true;
        }
        if (!own_found) {
            return SIGHT_UNSURE;
        }
        if (!own_single) {
            *why = own_open ? UNSURE_SURFACE_EDGE : UNSURE_SURFACE_FOLD;
            return SIGHT_UNSURE;
        }
        if (may_stand) {
            *why = UNSURE_SURFACE_OTHER;
            return SIGHT_UNSURE;
        }
        *why = UNSURE_NOT;
        return SIGHT_SEEN;
    }

    struct LookupResult {
        bool covered;
        int sight, why, view, i, j;
        float factor;
    };

    // The map's look-up of a point (lookup): SEEN, HIDDEN or UNSURE with the reason. `row`: the map's row in lmap.i; the point's own
    // triangle (cell, key) is the event's, for the rule by surface.
    BCU_FN LookupResult map_lookup(const SceneView& s, int row, float3 point, int own_cell, std::uint64_t own_key) {
        LookupResult r;
        r.covered = false;
        r.sight = SIGHT_UNSURE;
        r.why = UNSURE_UNCOVERED;
        r.view = 0;
        r.i = r.j = 0;
        r.factor = 1.0f;
        const int first_view = s.lview_f_first[row], views = s.lview_f_first[row + 1] - first_view;
        for (int w = 0; w < views; ++w) {
            const int gv = first_view + w;
            const MapView v = load_map_view(s, gv);
            float a, b, distance;
            if (!locate(v, point, &a, &b, &distance)) {
                continue;
            }
            r.covered = true;
            r.view = w;
            r.i = nearest_index(index_i(v, a), v.width);
            r.j = nearest_index(index_j(v, b), v.height);
            if (s.lcell_i_first[gv + 1] == s.lcell_i_first[gv]) {
                r.why = UNSURE_NO_CELLS;
                return r;
            }
            const int lcell = s.lcell_i_first[gv] + r.j * v.width + r.i;
            const int* ci = s.lcell_i + 5 * lcell;
            const bool partial = ci[0] != 0, overflow = ci[2] != 0;
            const int count = ci[1];
            if (overflow && partial) {
                r.why = UNSURE_MANY_PLANES;
                return r;
            }
            const bool have_components = s.lview_component_first[s.lview_component_of[gv] + 1] > s.lview_component_first[s.lview_component_of[gv]];
            if (overflow) {
                // The planes do not tell; the surfaces may.
                int why, component = -1;
                const int t = triangle_of(s, row, own_cell, own_key);
                if (t >= 0 && have_components) {
                    component = s.lview_component[s.lview_component_first[s.lview_component_of[gv]] + t];
                }
                const int by = by_surface(s, lcell, component, distance, &why);
                r.why = UNSURE_MANY_PLANES;
                if (by != SIGHT_UNSURE) {
                    r.sight = by;
                    r.why = UNSURE_NOT;
                } else {
                    r.why = why;
                }
                return r;
            }
            // Each plane that overlaps the cell is behind the point, or the segment crosses it: it blocks when one triangle covers the cell, and
            // may when none does.
            const float3 target = pencil_target(v, point);
            const float tol = s.pencil_distance_round * (length(point) + length(target));
            bool may_block = false, may_partial = false;
            float factor = 1.0f;
            r.sight = SIGHT_SEEN;
            r.why = UNSURE_NOT;
            const int p0 = s.lcell_plane_f_first[lcell];
            for (int k = 0; k < count; ++k) {
                const float* pf = s.lcell_plane_f + 5 * (p0 + k);
                const int* pi = s.lcell_plane_i + 2 * (p0 + k);
                const float3 normal = make3(pf[0], pf[1], pf[2]);
                const float offset = pf[3], cover = pf[4];
                const bool covered = pi[0] != 0, varies = pi[1] != 0;
                const float from_target = dot(normal, target) - offset;
                const float from_point = dot(normal, point) - offset;
                const float scale = tol + s.pencil_distance_round * fabsf(offset);
                if (fabsf(from_target) <= scale) {
                    r.sight = SIGHT_UNSURE;
                    r.why = UNSURE_ON_PLANE;
                    return r;
                }
                const float in_front = from_target > 0.0f ? from_point : -from_point;
                if (in_front >= -scale) {
                    continue;
                }
                // A partly covered plane is never an opaque blocker.
                if (varies || cover < 1.0f) {
                    if (!varies && covered) {
                        factor *= 1.0f - cover;
                    } else {
                        may_block = true;
                        may_partial = true;
                    }
                    continue;
                }
                if (covered) {
                    r.sight = SIGHT_HIDDEN;
                    return r;
                }
                may_block = true;
            }
            if (may_block) {
                r.sight = SIGHT_UNSURE;
                r.why = UNSURE_PARTIAL;
            }
            if (r.sight != SIGHT_UNSURE) {
                r.factor = factor;
                return r;
            }
            if (may_partial || partial) {
                return r;
            }
            int why, component = -1;
            const int t = triangle_of(s, row, own_cell, own_key);
            if (t >= 0 && have_components) {
                component = s.lview_component[s.lview_component_first[s.lview_component_of[gv]] + t];
            }
            const int by = by_surface(s, lcell, component, distance, &why);
            if (by != SIGHT_UNSURE) {
                r.sight = by;
                r.why = UNSURE_NOT;
            } else {
                r.why = why;
            }
            return r;
        }
        return r;
    }

    // Whether the segment from a to b meets the cell's region (segment_crosses_region).
    BCU_FN bool segment_crosses_region(const SceneView& s, int cell, float3 a, float3 b) {
        const Placement C = load_placement(s, cell);
        const float3 o = to_local(C, a);
        const float3 span = to_local(C, b) - o;
        const float len = length(span);
        if (!(len > 0.0f)) {
            return false;
        }
        const float3 d = (1.0f / len) * span;
        float t_in = -INF, t_out = INF;
        const int faces = face_count(s, cell);
        for (int f = 0; f < faces; ++f) {
            const FaceFrame fg = load_face(s, cell, f);
            const float3 m = face_normal(fg);
            const float dn = dot(d, m), num = dot(fg.origin - o, m);
            if (dn < 0.0f) {
                t_in = fmaxf(t_in, num / dn);
            } else if (dn > 0.0f) {
                t_out = fminf(t_out, num / dn);
            } else if (num < 0.0f) {
                return false;
            }
        }
        return t_in < t_out && t_out > 0.0f && t_in < len;
    }

    // The look-up of a point with the cells that do not lend (visible): unsure where the segment crosses one of them.
    BCU_FN LookupResult map_visible(const SceneView& s, int row, float3 point, int own_cell, std::uint64_t own_key) {
        LookupResult r = map_lookup(s, row, point, own_cell, own_key);
        if (r.sight == SIGHT_UNSURE) {
            return r;
        }
        const MapView v = load_map_view(s, s.lview_f_first[row] + r.view);
        const float3 target = pencil_target(v, point);
        for (int q = s.lmap_unlent_first[row]; q < s.lmap_unlent_first[row + 1]; ++q) {
            if (segment_crosses_region(s, s.lmap_unlent[q], point, target)) {
                r.sight = SIGHT_UNSURE;
                r.why = UNSURE_UNLENT;
                break;
            }
        }
        return r;
    }

    // An opaque plane that covers the lattice cell shuts a segment even when the cell holds more planes than it keeps (opaque_crossing, a
    // one-sided proof). `centre`, `radius`: the scene's sphere the source stands on.
    BCU_FN bool opaque_crossing(const SceneView& s, int row, const LookupResult& hit, float3 x, float3 target, float3 centre, float radius) {
        if (!hit.covered) {
            return false;
        }
        const int gv = s.lview_f_first[row] + hit.view;
        const MapView v = load_map_view(s, gv);
        if (s.lcell_i_first[gv + 1] == s.lcell_i_first[gv] || !is_parallel(v)) {
            return false;
        }
        const int lcell = s.lcell_i_first[gv] + hit.j * v.width + hit.i;
        const int* ci = s.lcell_i + 5 * lcell;
        if (ci[2] == 0) {
            return false;
        }
        const auto inside = [&](float3 pos) {
            const float3 rel = pos - v.origin;
            const float a = dot(rel, v.ax) / dot(v.ax, v.ax);
            const float b = dot(rel, v.ay) / dot(v.ay, v.ay);
            return fabsf(a - coord_a(v, static_cast<float>(hit.i))) < half_a(v) && fabsf(b - coord_b(v, static_cast<float>(hit.j))) < half_b(v);
        };
        if (!(radius > 0.0f) || !inside(x) || !inside(target)) {
            return false;
        }
        const float bound = radius + fmaxf(length(centre), length(centre - v.origin));
        const float scale = length(x) + length(target) + fmaxf(length(x), length(target)) + bound;
        const int p0 = s.lcell_plane_f_first[lcell];
        for (int k = 0; k < ci[1]; ++k) {
            const float* pf = s.lcell_plane_f + 5 * (p0 + k);
            const int* pi = s.lcell_plane_i + 2 * (p0 + k);
            const bool covered = pi[0] != 0, varies = pi[1] != 0;
            if (!covered || varies || pf[4] != 1.0f) {
                continue;
            }
            const float3 normal = make3(pf[0], pf[1], pf[2]);
            const float margin = s.pencil_distance_round * (scale + fabsf(pf[3]));
            const float a = dot(normal, x) - pf[3];
            const float b = dot(normal, target) - pf[3];
            if ((a > margin && b < -margin) || (a < -margin && b > margin)) {
                return true;
            }
        }
        return false;
    }

    // The edge field of the view of pencil k of cell c: its row in ledge.key (cell pencil view width height; the rows are in this order), -1
    // where the pencil has none.
    BCU_FN int edge_row(const SceneView& s, int cell, int pencil, int view) {
        int lo = 0, hi = s.ledge_fields;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int* k = s.ledge_key + 5 * mid;
            if (k[0] == cell && k[1] == pencil && k[2] == view) {
                return mid;
            }
            if (k[0] < cell || (k[0] == cell && (k[1] < pencil || (k[1] == pencil && k[2] < view)))) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return -1;
    }

    // An edge field's value at lattice cell (x, y): the offsets to the nearest changing cell and the partner across the change.
    struct EdgeAt {
        int dx, dy, partner;
    };
    BCU_FN EdgeAt edge_at(const SceneView& s, int row, int width, int at) {
        (void)width;
        const int base = s.ledge_dx_first[row];
        return {static_cast<int>(s.ledge_dx[base + at]), static_cast<int>(s.ledge_dy[base + at]), s.ledge_partner[base + at]};
    }

}  // namespace bcu
