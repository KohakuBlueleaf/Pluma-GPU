// The parallel beams of the direct term as a table made once per scene, and what the table and the event's patch (a function of the event alone) let a pair's
// first parts do with less to carry. A parallel beam (a pencil of shape 2: the sky) has one direction toward the light for every point, one radiance, and
// views whose lattice coordinates are linear in the world point; the table holds them, so a pair reads one row instead of the pencil, the placement and the
// views, and does not search for the edge field's row. Compiles for the host and the device; no trace call inside.
#pragma once
#include "src/read/physics/pencil_pairs.cuh"

namespace bcu {

    enum BeamKind : int { BEAM_DARK = 0, BEAM_PARALLEL = 1, BEAM_GENERAL = 2 };

    // One view of a parallel beam's map: the lattice (MapView) and its linear forms: the coordinates (a, b) of a point's foot are the dots of its offset from the
    // origin with `ca` and `cb` (the foot's projection onto the lattice's axes over their squares), the depth the dot with the forward. `erow`: the view's edge
    // field (-1 where it has none), `cell_size` the lattice's step in the world.
    struct BeamView {
        MapView mv;
        float3 ca, cb;
        float cell_size;
        int erow;
    };

    // One pair of the scene (a beam: pencil k of mapped cell `cell`).
    struct BeamRow {
        int kind, cell, k, row;  // BeamKind; the map's row (lmap.i), -1 where the beam has none
        int view_first, views;   // its views in the view table (by their number in the scene)
        int edge0;               // the beam's edge field exists (the first view has a row of it)
        int pencil;              // the beam can give pencil pairs (a parallel beam with a radiance, or a general one that is not a finite bin)
        PencilRow sp;
        float3 direction;        // the unit direction (world) from any point toward the light: the beam's term needs no target
    };

    // The beam's row (pair p of the scene) and its views (written at their number in the scene's views). One thread a pair.
    BCU_FN void make_beam(const SceneView& s, int p, BeamRow* row, BeamView* views) {
        int k;
        const int cell = pair_cell(s, p, &k);
        BeamRow r{};
        r.cell = cell;
        r.k = k;
        r.row = map_row(s, cell, k);
        r.kind = BEAM_GENERAL;
        r.sp = load_pencil(s, s.pencil_i_first[cell] + k);
        r.direction = make3(0.0f, 0.0f, 0.0f);
        if (r.sp.shape == 2) {
            r.kind = all_dark(r.sp.strength) ? BEAM_DARK : BEAM_PARALLEL;
            r.edge0 = edge_row(s, cell, k, 0) >= 0 ? 1 : 0;
            r.direction = normalize(to_world_direction(load_placement(s, cell), -1.0f * r.sp.axis));
            if (r.row >= 0) {
                r.view_first = s.lview_f_first[r.row];
                r.views = s.lview_f_first[r.row + 1] - r.view_first;
                for (int w = 0; w < r.views; ++w) {
                    BeamView v{};
                    v.mv = load_map_view(s, r.view_first + w);
                    const float3 f = v.mv.forward;
                    v.ca = (1.0f / dot(v.mv.ax, v.mv.ax)) * (v.mv.ax - dot(v.mv.ax, f) * f);
                    v.cb = (1.0f / dot(v.mv.ay, v.mv.ay)) * (v.mv.ay - dot(v.mv.ay, f) * f);
                    v.cell_size = step_a(v.mv) * length(v.mv.ax);
                    v.erow = edge_row(s, cell, k, w);
                    views[r.view_first + w] = v;
                }
            }
        }
        r.pencil = r.kind == BEAM_PARALLEL || (r.kind == BEAM_GENERAL && !pencil_is_finite(s, cell, k, r.sp)) ? 1 : 0;
        *row = r;
    }

    // The patch of the event's triangle (patch_state's first part, a function of the event alone): the corners of the patch the point stands in, the triangle's
    // first corner and normal, and the patch's centre. `valid` is false where the event has no patch (patch_state's MIXED before any look-up).
    struct PatchGeom {
        bool valid;
        float3 corner[3], w0, normal, centre;
    };

    BCU_FN PatchGeom patch_geometry(const SceneView& s, int cell, std::uint32_t piece, float3 xw) {
        PatchGeom g{};
        g.valid = false;
        if ((s.cell_flags[cell] & 1u) == 0) {
            return g;
        }
        const int base = s.piece_first[cell];
        if (static_cast<int>(piece) >= s.piece_first[cell + 1] - base) {
            return g;
        }
        const Placement E = load_placement(s, cell);
        const float* tp = s.piece_p + 9 * (base + static_cast<int>(piece));
        g.w0 = to_world(E, make3(tp[0], tp[1], tp[2]));
        const float3 w1 = to_world(E, make3(tp[3], tp[4], tp[5])), w2 = to_world(E, make3(tp[6], tp[7], tp[8]));
        const float3 e1 = w1 - g.w0, e2 = w2 - g.w0, d = xw - g.w0;
        float2 coords;
        if (!triangle_coordinates(e1, e2, d, &coords) || coords.x < 0.0f || coords.y < 0.0f || coords.x + coords.y > 1.0f) {
            return g;
        }
        const int n = s.light_i[1];
        const float u = coords.x * static_cast<float>(n), v = coords.y * static_cast<float>(n);
        const int i = min(max(static_cast<int>(floorf(u)), 0), n - 1);
        const int j = min(max(static_cast<int>(floorf(v)), 0), n - 1);
        const bool down = (u - static_cast<float>(i)) + (v - static_cast<float>(j)) > 1.0f;
        float pu[3], pv[3];
        if (!down) {
            pu[0] = static_cast<float>(i);
            pv[0] = static_cast<float>(j);
            pu[1] = static_cast<float>(i) + 1.0f;
            pv[1] = static_cast<float>(j);
            pu[2] = static_cast<float>(i);
            pv[2] = static_cast<float>(j) + 1.0f;
        } else {
            pu[0] = static_cast<float>(i) + 1.0f;
            pv[0] = static_cast<float>(j) + 1.0f;
            pu[1] = static_cast<float>(i);
            pv[1] = static_cast<float>(j) + 1.0f;
            pu[2] = static_cast<float>(i) + 1.0f;
            pv[2] = static_cast<float>(j);
        }
        for (int q = 0; q < 3; ++q) {
            g.corner[q] = g.w0 + (pu[q] / static_cast<float>(n)) * e1 + (pv[q] / static_cast<float>(n)) * e2;
        }
        g.normal = normalize(cross(e1, e2));
        g.centre = (1.0f / 3.0f) * (g.corner[0] + g.corner[1] + g.corner[2]);
        g.valid = true;
        return g;
    }

    // The patch's seven probes: the corners, the middles of the sides, the centre.
    BCU_FN float3 patch_probe(const PatchGeom& g, int q) {
        switch (q) {
            case 3:
                return 0.5f * (g.corner[0] + g.corner[1]);
            case 4:
                return 0.5f * (g.corner[1] + g.corner[2]);
            case 5:
                return 0.5f * (g.corner[2] + g.corner[0]);
            case 6:
                return g.centre;
            default:
                return g.corner[q];
        }
    }

    // patch_state for a parallel beam (its parallel branch): the same tests in the same order, the beam's data from its table row and the patch from `geo`. The
    // lattice coordinates of a probe are the dots of the table, not the foot's projection.
    BCU_FN int patch_state_parallel(const SceneView& s, const BeamRow& beam, const BeamView* views, const PatchGeom& geo, int event_cell, std::uint32_t piece,
                                    int* work) {
        if (beam.edge0 == 0 || !geo.valid) {
            return PATCH_MIXED;
        }
        // Where the probes stand in the map: the view of the centre's, the others in it; MIXED where one is in no view.
        float fi[7], fj[7], depth_max = 0.0f;
        int vw = beam.views;
        for (int w = 0; w < beam.views; ++w) {
            const BeamView& v = views[beam.view_first + w];
            const float3 rel = geo.centre - v.mv.origin;
            const float a = dot(v.ca, rel), b = dot(v.cb, rel);
            if (!in_face(v.mv, a, b)) {
                continue;
            }
            vw = w;
            fi[6] = index_i(v.mv, a);
            fj[6] = index_j(v.mv, b);
            depth_max = fmaxf(depth_max, dot(rel, v.mv.forward));
            break;
        }
        if (vw == beam.views) {
            return PATCH_MIXED;
        }
        const BeamView& pv = views[beam.view_first + vw];
        for (int q = 5; q >= 0; --q) {
            const float3 rel = patch_probe(geo, q) - pv.mv.origin;
            const float a = dot(pv.ca, rel), b = dot(pv.cb, rel);
            if (!in_face(pv.mv, a, b)) {
                return PATCH_MIXED;
            }
            fi[q] = index_i(pv.mv, a);
            fj[q] = index_j(pv.mv, b);
            depth_max = fmaxf(depth_max, dot(rel, pv.mv.forward));
        }
        // The patch's last test (far_enough): the nearest change of the first meeting from the mean of the probes lies beyond their spread, the footprint and the reach.
        {
            float ci = 0.0f, cj = 0.0f;
            for (int q = 0; q < 7; ++q) {
                ci += fi[q] / 7.0f;
                cj += fj[q] / 7.0f;
            }
            float spread = 0.0f;
            for (int q = 0; q < 7; ++q) {
                spread = fmaxf(spread, hypotf(fi[q] - ci, fj[q] - cj));
            }
            const int ii = min(max(static_cast<int>(floorf(ci + 0.5f)), 0), pv.mv.width - 1);
            const int jj = min(max(static_cast<int>(floorf(cj + 0.5f)), 0), pv.mv.height - 1);
            const EdgeAt e0 = edge_at(s, pv.erow, pv.mv.width, jj * pv.mv.width + ii);
            if (e0.partner >= 0) {
                const float nearest = sqrtf(static_cast<float>(e0.dx) * static_cast<float>(e0.dx) + static_cast<float>(e0.dy) * static_cast<float>(e0.dy));
                const float reach = sqrtf(2.0f) * 0.5f * depth_max * beam.sp.width / pv.cell_size;
                if (!(nearest > spread + 1.5f + reach)) {
                    return PATCH_MIXED;
                }
            }
        }
        // The one look-up, at the patch's centre; its state is the answer (0, 1 or neither).
        int state;
        {
            RampEvent probe{};
            probe.cell = event_cell;
            probe.piece = piece;
            probe.xw = geo.centre;
            int counts[WORK_SIZE] = {};
            RampTail tail;
            const Visibility vis = pencil_visibility(s, beam.row, beam.cell, beam.k, beam.sp, probe, geo.centre, true, counts, &tail);
            work[WORK_ASKED] += counts[WORK_ASKED];
            work[WORK_SEEN] += counts[WORK_SEEN];
            work[WORK_HIDDEN] += counts[WORK_HIDDEN];
            work[WORK_PATCH_UNSURE] += counts[WORK_UNSURE];
            work[WORK_PATCH_PROBES] += 1;
            state = counts[WORK_UNSURE] > 0 ? PATCH_MIXED : (vis.t == 1.0f ? PATCH_LIT : (vis.t == 0.0f ? PATCH_SHADOW : PATCH_MIXED));
        }
        if (state == PATCH_MIXED) {
            return state;
        }
        // Whether the six other probes see the cell of the map as the centre does (and the receiver's plane is usable there).
        const float across_normal = dot(pv.mv.forward, geo.normal);
        if (fabsf(across_normal) < s.edge_normal_usable) {
            return PATCH_MIXED;
        }
        for (int q = 5; q >= 0; --q) {
            const int ci = min(max(static_cast<int>(floorf(fi[q] + 0.5f)), 0), pv.mv.width - 1);
            const int cj = min(max(static_cast<int>(floorf(fj[q] + 0.5f)), 0), pv.mv.height - 1);
            const float3 start = view_start_at(pv.mv, ci, cj);
            const float plane_depth = dot(geo.w0 - start, geo.normal) / across_normal;
            const float tol = s.edge_depth_tolerance * fmaxf(1.0f, fabsf(plane_depth));
            if ((hit_distance(s, pv.mv, ci, cj) >= plane_depth - tol) != (state == PATCH_LIT)) {
                return PATCH_MIXED;
            }
        }
        return state;
    }

    // An event whose only wide line is the Lambert base (one opaque Lambert surface with no coat): its kernel is a LambertEvent's.
    BCU_FN bool lambert_only(const DirectEvent& e) {
        return e.kind == DK_LAMBERT && e.m.lambert && !e.m.layout.coat && e.wide.count == 1 && e.wide.line[0] == e.m.layout.n;
    }

    // The kernel of a Lambert event toward the unit world direction d times the beam's radiance.
    BCU_FN float3 lambert_term(const LambertEvent& l, float3 d, float3 radiance) {
        const float3 value = lambert_kernel(l, d);
        return make3(value.x * radiance.x, value.y * radiance.y, value.z * radiance.z);
    }

    // The kernel of any event toward the beam's direction, times the radiance (pencil_term for a parallel beam, whose target is along -axis).
    BCU_FN float3 beam_term(const SceneView& s, const DirectEvent& e, const BeamRow& beam) {
        const float3 kernel = kernel_toward_direction(s, e, beam.direction);
        return make3(kernel.x * beam.sp.strength.x, kernel.y * beam.sp.strength.y, kernel.z * beam.sp.strength.z);
    }

    // pencil_ramp_request for a parallel beam, from the table: the first view that holds the point's cell, its edge field's row ready, the lattice coordinates the
    // dots of the table. The answers are the same: false with *answer, or true with the request of the walk.
    BCU_FN bool beam_ramp_request(const SceneView& s, const BeamRow& beam, const BeamView* views, float3 xw, float t, const RampEvent& ev, RampRequest* req,
                                  float* answer) {
        *answer = t;
        int vw = beam.views, i = 0, j = 0;
        float fi = 0.0f, fj = 0.0f, depth = 0.0f;
        for (int k = 0; k < beam.views && vw == beam.views; ++k) {
            const BeamView& v = views[beam.view_first + k];
            const float3 rel = xw - v.mv.origin;
            fi = index_i(v.mv, dot(v.ca, rel));
            fj = index_j(v.mv, dot(v.cb, rel));
            i = static_cast<int>(floorf(fi + 0.5f));
            j = static_cast<int>(floorf(fj + 0.5f));
            depth = dot(rel, v.mv.forward);
            if (i >= 0 && i < v.mv.width && j >= 0 && j < v.mv.height) {
                vw = k;
            }
        }
        if (vw == beam.views) {
            return false;
        }
        const BeamView& pv = views[beam.view_first + vw];
        if (pv.erow < 0) {
            return false;
        }
        const EdgeAt e0 = edge_at(s, pv.erow, pv.mv.width, j * pv.mv.width + i);
        if (e0.partner < 0) {
            return false;
        }
        const float nearest = sqrtf(static_cast<float>(e0.dx) * static_cast<float>(e0.dx) + static_cast<float>(e0.dy) * static_cast<float>(e0.dy));
        const float3 normal = to_world_direction(load_placement(s, ev.cell), ev.geometric);
        if (!ramp_start(s, pv.mv, fi, fj, depth, pv.cell_size, beam.sp.width, nearest, t > 0.5f, pv.mv.width, pv.mv.height, xw, normal)) {
            return false;
        }
        req->row = beam.row;
        req->view = vw;
        req->fi = fi;
        req->fj = fj;
        req->depth = depth;
        req->width = beam.sp.width;
        req->t = t;
        req->normal = normal;
        return true;
    }

    // pair_pencil_look for a parallel beam (the same look-up, the ramp from the table).
    BCU_FN PairStatus pair_beam_look(const SceneView& s, const DirectEvent& e, const BeamRow& beam, const BeamView* views, float3 weighted, int* work, Unresolved* out,
                                     RampRequest* request) {
        float t;
        if (pair_look_up(s, e, beam.cell, beam.k, beam.sp, beam.row, weighted, work, out, &t)) {
            return PAIR_DONE;
        }
        const float answered = t;
        if (s.light_i[0] != 0 && beam.edge0 != 0 && (answered == 0.0f || answered == 1.0f)) {
            float answer;
            if (beam_ramp_request(s, beam, views, e.xw, answered, ramp_event(e), request, &answer)) {
                out->value = make3(answered, 0.0f, 0.0f);
                return PAIR_WALK;
            }
            t = answer;
        }
        if (t > 0.0f) {
            out->value = t * weighted;
        }
        return PAIR_DONE;
    }

}  // namespace bcu
