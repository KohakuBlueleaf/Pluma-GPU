// The edge ramp of the pencils' maps (backend/read/lights.cpp LightMaps::ramp, ramp_by_edge, local_shadows, open_strip): where a map's
// answer for a point is 0 or 1 and a change of the first meeting lies within the ramp's reach, the share of the pencil's directions that see the
// point. The part that subtracts the shadows of the receiver's own triangles (the heavy one) is a function of its own, for the kernel that has
// room for its lists. Compiles for the host and the device; no trace call inside.
#pragma once
#include "src/read/physics/edge_walk.cuh"

namespace bcu {

    // The event's side of the ramp: its cell and triangle (the lent triangle's key is the piece), the point and the geometric normal in
    // the cell's frame, and the point in the world.
    struct RampEvent {
        int cell;
        std::uint32_t piece;
        float3 xw, point, geometric;
    };

    // What the first part of the ramp leaves for the second (the receiver's own shadows): set where the share is fractional and the point is
    // shadowed by a lattice cell the map holds.
    struct RampTail {
        bool needed;
        int row, view, i, j, x0, x1, y0, y1, w, h;
        float fi, fj, half, share;
        float width, depth, tol, across_normal;
        float3 xw, normal;
        bool planar, map_cell_is_receiver;
    };

    // Whether lattice cell (x, y) is lit for the point: its first meeting is not nearer than the plane of the receiver through the point (the plane's
    // distance along the line, the point's depth where the plane is not usable).
    BCU_FN bool lit_cell(const SceneView& s, const MapView& pv, float depth, float tol, bool planar, float across_normal, float3 xw, float3 normal, int x,
                         int y) {
        const float plane = planar ? dot(xw - view_start_at(pv, x, y), normal) / across_normal : depth;
        return s.lhit_f[7 * (s.lhit_cell_first[pv.gv] + y * pv.width + x) + 3] >= plane - tol;
    }

    // The cheap part of the linearised parallel pencil's ramp (ramp_by_edge): whether the search for the nearest edge is to be made. False: no ramp (the
    // map's answer stands) because no edge is within the footprint's reach, the point is outside the map or its own cell is not as the map's answer says.
    BCU_FN bool ramp_start(const SceneView& s, const MapView& pv, float fi, float fj, float depth, float cell_size, float width, float nearest, bool point_lit,
                           int w, int h, float3 xw, float3 normal) {
        if (!(cell_size > 0.0f && depth > 0.0f && width > 0.0f)) {
            return false;
        }
        const float reach = 0.5f * depth * width;
        if ((nearest - 1.5f) * cell_size >= sqrtf(2.0f) * reach) {
            return false;
        }
        const int i = static_cast<int>(floorf(fi + 0.5f)), j = static_cast<int>(floorf(fj + 0.5f));
        if (i < 0 || i >= w || j < 0 || j >= h) {
            return false;
        }
        WalkJob job;
        walk_prepare(s, pv, depth, xw, normal, &job);
        return walk_lit(job, i, j) == point_lit;
    }

    // Whether a share of the footprint is to be cut by the receiver's own shadows (ramp_by_edge's end): the point is shadowed (not lit), the map's cell
    // holds a hit, the share is fractional, the cell lends its triangles and they are not more than the footprint's cells.
    BCU_FN bool ramp_tail_needed(const SceneView& s, int gv, int cell, int i, int j, int w, int h, bool point_lit, float share) {
        const bool lends = (s.cell_flags[cell] & 1u) != 0 && (s.cell_flags[cell] & (1u << 7)) != 0;  // LENDS_TRIANGLES, PASSES_UNCHANGED
        const int triangles = s.piece_first[cell + 1] - s.piece_first[cell];
        return !point_lit && s.lhit_cell[s.lhit_cell_first[gv] + j * w + i] >= 0 && share > 0.0f && share < 1.0f && lends && triangles <= w * h;
    }

    // The state the receiver's own shadows start from (the share is fractional and the point is shadowed by a lattice cell the map holds): the walk's answer
    // (its share and the footprint's half) and the request it was made for.
    BCU_FN void ramp_tail_make(const SceneView& s, const MapView& pv, int row, int view, float fi, float fj, float depth, float width, float half, float share,
                               float3 xw, float3 normal, const RampEvent& ev, RampTail* tail) {
        WalkJob job;
        walk_prepare(s, pv, depth, xw, normal, &job);
        const int i = static_cast<int>(floorf(fi + 0.5f)), j = static_cast<int>(floorf(fj + 0.5f)), w = pv.width, h = pv.height;
        tail->needed = true;
        tail->row = row;
        tail->view = view;
        tail->i = i;
        tail->j = j;
        tail->x0 = max(0, static_cast<int>(floorf(fi - half + 0.5f)));
        tail->x1 = min(w, static_cast<int>(ceilf(fi + half + 0.5f)));
        tail->y0 = max(0, static_cast<int>(floorf(fj - half + 0.5f)));
        tail->y1 = min(h, static_cast<int>(ceilf(fj + half + 0.5f)));
        tail->w = w;
        tail->h = h;
        tail->fi = fi;
        tail->fj = fj;
        tail->half = half;
        tail->share = share;
        tail->width = width;
        tail->depth = depth;
        tail->tol = job.tol;
        tail->across_normal = job.across_normal;
        tail->xw = xw;
        tail->normal = normal;
        tail->planar = job.planar != 0;
        tail->map_cell_is_receiver = s.lhit_cell[s.lhit_cell_first[pv.gv] + j * w + i] == ev.cell;
    }

    // The share of the point's pencil directions the receiver's own triangles leave open: the cones of the triangles (local_shadows) taken from the
    // strips the map holds visible (open_strip), in the (u, v, 1) plane. A job's cones are made once (the walk of the cell's tree) and read by all its
    // strips (strip_area.cuh, strip_warp.cuh).
    struct SkyCone {
        float3 p[4];
    };

    // What a cone is made from, besides the triangle: the point, the frame of the pencil's directions in the cell, the horizon, the cell's first triangle and the
    // job's own (68 bytes; a thread that makes one cone of a job needs no more).
    struct ConeFrame {
        float3 x, L, U, V, horizon;
        int base;
        std::uint32_t own;
    };

    // What the cones are made from: the frame, and the receiver's triangles of the cell, found by the tree.
    struct ConeSource {
        const SceneView* s;
        ConeFrame frame;
        int count;
        // The pyramid of the pencil's directions about x (four planes through x, their normals pointing in): a box of the cell's tree it does not
        // meet holds no triangle whose cone reaches the footprint. The cell's tree.
        float3 side[4];
        const int* node;
        const float* box;
        const int* order;
        int nodes;
    };

    // The source of the receiver's cones (local_shadows): false when the point's horizon is not open (no cone).
    BCU_FN bool cone_source(const SceneView& s, const MapView& pv, const RampEvent& ev, float width, ConeSource* out) {
        const Placement C = load_placement(s, ev.cell);
        out->s = &s;
        ConeFrame& f = out->frame;
        f.x = ev.point;
        f.L = to_local_direction(C, -1.0f * pv.forward);
        f.U = width * to_local_direction(C, normalize(pv.ax));
        f.V = width * to_local_direction(C, normalize(pv.ay));
        f.horizon = make3(dot(f.U, ev.geometric), dot(f.V, ev.geometric), dot(f.L, ev.geometric));
        f.base = s.piece_first[ev.cell];
        out->count = s.piece_first[ev.cell + 1] - f.base;
        f.own = ev.piece;
        // w = a U + b V + g L for a point P at w from x: the dual vectors give a, b, g, and the pyramid is |a| <= g / 2, |b| <= g / 2.
        const float det = dot(f.U, cross(f.V, f.L));
        const float3 A = (1.0f / det) * cross(f.V, f.L), B = (1.0f / det) * cross(f.L, f.U), G = (1.0f / det) * cross(f.U, f.V);
        out->side[0] = 0.5f * G - A;
        out->side[1] = 0.5f * G + A;
        out->side[2] = 0.5f * G - B;
        out->side[3] = 0.5f * G + B;
        out->node = s.ctree_node + 4 * s.ctree_first[ev.cell];
        out->box = s.ctree_box + 6 * s.ctree_first[ev.cell];
        out->order = s.ctree_order + s.ctree_order_first[ev.cell];
        out->nodes = s.ctree_first[ev.cell + 1] - s.ctree_first[ev.cell];
        return f.horizon.z > 0.0f;
    }

    // Where the walk of the cell's tree is: the boxes still to look at (a depth of 32 holds a tree of any size the build makes: it splits at the median)
    // and the leaf's entries not yet looked at.
    constexpr int CONE_STACK = 32;
    struct ConeCursor {
        int stack[CONE_STACK];
        int top, at, end;
#ifdef BCU_WALK_COUNTERS
        int nodes, tested;  // the boxes taken off the stack and the triangles looked at (counted)
#endif
    };

    BCU_FN void cursor_start(const ConeSource& c, ConeCursor* cursor) {
        cursor->top = 0;
        cursor->at = cursor->end = 0;
#ifdef BCU_WALK_COUNTERS
        cursor->nodes = cursor->tested = 0;
#endif
        if (c.nodes > 0) {
            cursor->stack[cursor->top++] = 0;
        }
    }

    // Whether the box (lower, upper corner) lies wholly outside a side of the pencil's pyramid: no ray of the pencil meets it.
    BCU_FN bool box_misses_pyramid(const ConeSource& c, const float* b) {
        const float3 centre = make3(0.5f * (b[0] + b[3]), 0.5f * (b[1] + b[4]), 0.5f * (b[2] + b[5])), half = make3(0.5f * (b[3] - b[0]), 0.5f * (b[4] - b[1]), 0.5f * (b[5] - b[2]));
        const float3 r = centre - c.frame.x;
        for (int k = 0; k < 4; ++k) {
            const float3 n = c.side[k];
            const float spread = fabsf(n.x) * half.x + fabsf(n.y) * half.y + fabsf(n.z) * half.z;
            const float middle = dot(n, r);
            // (a margin of rounding: a box only touching a side is kept)
            if (middle + spread < -1.0e-5f * (fabsf(middle) + spread)) {
                return true;
            }
        }
        return false;
    }

    // The cone of the receiver's triangle q (local_shadows' cone): false where the triangle gives none (the point's own, a partial one, one wholly behind the
    // point's horizon or in its plane, or one whose cone does not reach the footprint).
    BCU_FN bool triangle_cone(const SceneView& s, const ConeFrame& c, int q, SkyCone* out) {
        const int row = c.base + q;
        if (static_cast<std::uint32_t>(q) == c.own || s.piece_partial[row] != 0) {
            return false;
        }
        const float* tp = s.piece_p + 9 * row;
        const float3 a = make3(tp[0], tp[1], tp[2]) - c.x, b = make3(tp[3], tp[4], tp[5]) - c.x, d = make3(tp[6], tp[7], tp[8]) - c.x;
        if (fmaxf(fmaxf(dot(a, c.L), dot(b, c.L)), dot(d, c.L)) <= 0.0f) {
            return false;
        }
        const float3 nn = cross(b - a, d - a);
        const float h = dot(a, nn);
        const float slack = s.gather_in_face * length(nn) * (length(a) + length(b - a) + length(d - a));
        if (fabsf(h) <= slack) {
            return false;
        }
        const auto plane = [&](float3 edge) {
            const float3 p = make3(dot(c.U, edge), dot(c.V, edge), dot(c.L, edge));
            return h > 0.0f ? p : -1.0f * p;
        };
        SkyCone cone;
        cone.p[0] = plane(cross(a, b));
        cone.p[1] = plane(cross(b, d));
        cone.p[2] = plane(cross(d, a));
        cone.p[3] = c.horizon;
        for (int k = 0; k < 4; ++k) {
            if (cone.p[k].z + 0.5f * (fabsf(cone.p[k].x) + fabsf(cone.p[k].y)) <= 0.0f) {
                return false;
            }
        }
        *out = cone;
        return true;
    }

    // The next cone, from the triangles of the boxes the pyramid meets (local_shadows' cones, in the tree's order); false when there is none. *id: its triangle.
    BCU_FN bool next_cone(const ConeSource& c, ConeCursor* cursor, SkyCone* out, int* id) {
        for (;;) {
            while (cursor->at < cursor->end) {
                const int q = c.order[cursor->at++];
#ifdef BCU_WALK_COUNTERS
                ++cursor->tested;
#endif
                if (triangle_cone(*c.s, c.frame, q, out)) {
                    *id = q;
                    return true;
                }
            }
            if (cursor->top == 0) {
                return false;
            }
            const int id_node = cursor->stack[--cursor->top];
#ifdef BCU_WALK_COUNTERS
            ++cursor->nodes;
#endif
            if (box_misses_pyramid(c, c.box + 6 * id_node)) {
                continue;
            }
            const int* n = c.node + 4 * id_node;
            if (n[0] < 0) {
                cursor->at = n[2];
                cursor->end = n[2] + n[3];
            } else {
                cursor->stack[cursor->top++] = n[1];
                cursor->stack[cursor->top++] = n[0];
            }
        }
    }

    // The strips of the row y of the footprint that the map holds visible (the lit runs), from the lattice cell x_from on: for each, `strip(left, right,
    // bottom, top, resume)` where `resume` is the cell the scan goes on from; false from it stops the row.
    template <class Strip>
    BCU_FN void tail_row(const SceneView& s, const RampTail& t, const MapView& pv, int y, int x_from, Strip&& strip) {
        const float half = t.half;
        const auto edge = [half](float offset) { return fminf(fmaxf(offset, -half), half) / (2.0f * half); };
        int start = x_from;
        constexpr int CHUNK = 8;
        for (int cx = x_from; cx <= t.x1; cx += CHUNK) {
            // The lattice cells of a chunk are looked up together (their loads do not depend on each other), then taken in order.
            bool lit[CHUNK];
#pragma unroll
            for (int k = 0; k < CHUNK; ++k) {
                lit[k] = cx + k < t.x1 && lit_cell(s, pv, t.depth, t.tol, t.planar, t.across_normal, t.xw, t.normal, cx + k, y);
            }
            for (int k = 0; k < CHUNK && cx + k <= t.x1; ++k) {
                const int x = cx + k;
                if (x == t.x1 || !lit[k]) {
                    if (start < x &&
                        !strip(edge(static_cast<float>(start) - t.fi - 0.5f), edge(static_cast<float>(x) - t.fi - 0.5f),
                               edge(static_cast<float>(y) - t.fj - 0.5f), edge(static_cast<float>(y) - t.fj + 0.5f), x + 1)) {
                        return;
                    }
                    start = x + 1;
                }
            }
        }
    }

}  // namespace bcu
