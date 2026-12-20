// The pencil pairs of the direct term (backend/read/lights.cpp LightMaps::direct, the pencils that are no finite bin): the patch's state (patch_state),
// the visibility of a point by the map (visibility), the edge ramp (ramp). The first part of a pair needs no trace; where the look-up is unsure the
// segment's line is the caller's (one OptiX launch), and the ramp that follows it a later kernel's. Compiles for the host and the device.
#pragma once
#include "src/read/physics/direct.cuh"
#include "src/read/physics/ramp.cuh"

namespace bcu {

    enum PatchState : int { PATCH_UNKNOWN = 0, PATCH_LIT = 1, PATCH_SHADOW = 2, PATCH_MIXED = 3 };

    // The counters of a pair's map work, added to the line's work row after the CPU's twelve (the rows of ReadStats the look-ups add to).
    enum WorkCount : int {
        WORK_ASKED = 12,
        WORK_SEEN = 13,
        WORK_HIDDEN = 14,
        WORK_UNSURE = 15,
        WORK_PATCH_UNSURE = 16,
        WORK_PATCH_PROBES = 17,
        WORK_REASON = 18,  // 11 of them
        WORK_CONNECTIONS = 29,  // the lines asked by the connections (no CPU count to compare with)
        WORK_SIZE = 30  // (<= WORK_ROW)
    };

    // What the walk of a parallel pencil's ramp needs besides the event: the view, the point's place in it, its depth, the footprint's width and the
    // map's answer (0 or 1).
    struct RampRequest {
        int row, view;
        float fi, fj, depth, width, t;
        float3 normal;  // the receiver's geometric normal in the world
    };

    // The edge ramp of a pencil's map at the point xw for the answer t (0 or 1) of the map (LightMaps::ramp), up to the walk of a parallel pencil: false with
    // *answer where the ramp is decided (the share of the directions that see the point, or t where no change of the first meeting is within the ramp's
    // reach), true with the request of the walk where it is to be made.
    BCU_FN bool pencil_ramp_request(const SceneView& s, int row, int mcell, int pencil, const PencilRow& sp, float3 xw, float t, const RampEvent& ev,
                                    RampRequest* req, float* answer) {
        *answer = t;
        const bool parallel = sp.shape == 2;
        const int first_view = s.lview_f_first[row], views = s.lview_f_first[row + 1] - first_view;
        int vw = views;
        int i = 0, j = 0;
        float depth = 0.0f, cell_size = 0.0f;
        MapView v{};
        for (int k = 0; k < views && vw == views; ++k) {
            v = load_map_view(s, first_view + k);
            if (parallel) {
                const float3 foot = xw - dot(xw - v.origin, v.forward) * v.forward - v.origin;
                const float a = dot(foot, v.ax) / dot(v.ax, v.ax), b = dot(foot, v.ay) / dot(v.ay, v.ay);
                i = static_cast<int>(floorf(index_i(v, a) + 0.5f));
                j = static_cast<int>(floorf(index_j(v, b) + 0.5f));
                depth = dot(xw - v.origin, v.forward);
                cell_size = step_a(v) * length(v.ax);
            } else {
                const float3 d = xw - v.origin;
                const float f = dot(d, v.forward);
                if (!(f > 0.0f)) {
                    continue;
                }
                const float a = dot(d, v.ax) / (f * dot(v.ax, v.ax)), b = dot(d, v.ay) / (f * dot(v.ay, v.ay));
                if (!in_face(v, a, b)) {
                    continue;
                }
                i = static_cast<int>(floorf(index_i(v, a) + 0.5f));
                j = static_cast<int>(floorf(index_j(v, b) + 0.5f));
                depth = length(d);
                const float ua = a * length(v.ax), ub = b * length(v.ay);
                cell_size = step_a(v) * length(v.ax) / (1.0f + ua * ua + ub * ub);
            }
            if (i >= 0 && i < v.width && j >= 0 && j < v.height) {
                vw = k;
            }
        }
        if (vw == views) {
            return false;
        }
        const int erow = edge_row(s, mcell, pencil, vw);
        if (erow < 0) {
            return false;
        }
        const MapView pv = load_map_view(s, first_view + vw);
        const int fw = pv.width, fh = pv.height;
        if (parallel) {
            const float3 foot = xw - dot(xw - pv.origin, pv.forward) * pv.forward - pv.origin;
            const float fi = index_i(pv, dot(foot, pv.ax) / dot(pv.ax, pv.ax));
            const float fj = index_j(pv, dot(foot, pv.ay) / dot(pv.ay, pv.ay));
            const int at0 = j * fw + i;
            const EdgeAt e0 = edge_at(s, erow, fw, at0);
            if (e0.partner < 0) {
                return false;
            }
            const float nearest = sqrtf(static_cast<float>(e0.dx) * static_cast<float>(e0.dx) + static_cast<float>(e0.dy) * static_cast<float>(e0.dy));
            const Placement C = load_placement(s, ev.cell);
            const float3 normal = to_world_direction(C, ev.geometric);
            if (!ramp_start(s, pv, fi, fj, depth, cell_size, sp.width, nearest, t > 0.5f, fw, fh, xw, normal)) {
                return false;
            }
            req->row = row;
            req->view = vw;
            req->fi = fi;
            req->fj = fj;
            req->depth = depth;
            req->width = sp.width;
            req->t = t;
            req->normal = normal;
            return true;
        }
        const int at = j * fw + i;
        const EdgeAt e0 = edge_at(s, erow, fw, at);
        if (e0.partner < 0) {
            return false;
        }
        const float tol = s.edge_depth_tolerance * fmaxf(1.0f, fabsf(depth));
        const MapHit own = load_hit(s, pv, i, j);
        const int sx = i + e0.dx, sy = j + e0.dy;
        const MapHit at_src = load_hit(s, pv, sx, sy);
        const bool src_differs = surface_changes(pv, own, i, j, at_src, sx, sy);
        const MapHit across = src_differs ? at_src : load_hit(s, pv, e0.partner % fw, e0.partner / fw);
        const float cells = sqrtf(static_cast<float>(e0.dx) * static_cast<float>(e0.dx) + static_cast<float>(e0.dy) * static_cast<float>(e0.dy)) +
                            (src_differs ? -0.5f : 0.5f);
        const float away = fmaxf(0.0f, cells) * cell_size;
        const bool across_lit = across.distance >= depth - tol;
        float blocker;
        if (t > 0.5f) {
            if (across_lit) {
                return false;
            }
            blocker = across.distance;
        } else {
            if (!across_lit || own.distance >= depth - tol) {
                return false;
            }
            blocker = own.distance;
        }
        if (blocker < s.edge_first_order * sp.spacing) {
            return false;
        }
        const float span = sp.spacing * (1.0f / blocker - 1.0f / depth);
        if (!(span > 0.0f) || away >= 0.5f * span) {
            return false;
        }
        const float signed_t = t > 0.5f ? away : -away;
        *answer = fminf(fmaxf(0.5f + signed_t / span, 0.0f), 1.0f);
        return false;
    }

    // The visibility of a point as the pencil's map gives it (LightMaps::visibility), up to the trace: a share (SEEN: the product of the partial
    // planes' 1 - cover, HIDDEN: 0), or the segment of an unsure look-up (*needs_line), with the target.
    struct Visibility {
        float t;
        bool needs_line;
        float3 target;
    };

    BCU_FN Visibility pencil_visibility(const SceneView& s, int row, int mcell, int pencil, const PencilRow& sp, const RampEvent& ev, float3 xw,
                                        bool classify_only, int* work, RampTail* tail) {
        Visibility out;
        out.t = 0.0f;
        out.needs_line = false;
        out.target = make3(0.0f, 0.0f, 0.0f);
        tail->needed = false;
        const LookupResult hit = map_visible(s, row, xw, ev.cell, ev.piece);
        work[WORK_ASKED] += 1;
        if (hit.sight == SIGHT_SEEN) {
            work[WORK_SEEN] += 1;
            out.t = hit.factor;
        } else if (hit.sight == SIGHT_HIDDEN) {
            work[WORK_HIDDEN] += 1;
        } else if (classify_only) {
            work[WORK_UNSURE] += 1;
            return out;
        } else {
            const int view = hit.covered ? hit.view : 0;
            const MapView v = load_map_view(s, s.lview_f_first[row] + view);
            const float3 target = pencil_target(v, xw);
            const Placement S = load_placement(s, mcell);
            if (opaque_crossing(s, row, hit, xw, target, to_world(S, sp.centre), sp.radius)) {
                work[WORK_HIDDEN] += 1;
            } else {
                work[WORK_UNSURE] += 1;
                work[WORK_REASON + hit.why] += 1;
                out.needs_line = true;
                out.target = target;
                return out;
            }
        }
        return out;
    }

    // Whether the ramp is asked of an answer t of the map of this pencil: the field exists, and the answer is 0 or 1 (LightMaps::visibility).
    BCU_FN bool ramp_asked(const SceneView& s, int mcell, int pencil, float t) {
        return edge_row(s, mcell, pencil, 0) >= 0 && (t == 0.0f || t == 1.0f);
    }

    BCU_FN bool triangle_coordinates(float3 u, float3 v, float3 r, float2* out) {
        const float3 n = cross(u, v);
        const float nn = dot(n, n);
        if (!(nn > 36.0f * FLT_EPSILON * FLT_EPSILON * dot(u, u) * dot(v, v))) {
            return false;
        }
        const float bx = dot(cross(r, v), n) / nn, by = dot(cross(u, r), n) / nn;
        if (!isfinite(bx) || !isfinite(by)) {
            return false;
        }
        *out = make2(bx, by);
        return true;
    }

    // The state of the patch of the receiver's triangle the point stands in, for pencil k of cell mcell (LightMaps::patch_state): LIT where the
    // centre probe is lit and no change of the first meeting lies within the footprint and the ramp's reach, SHADOW likewise, else MIXED. The
    // tile cache of the CPU is a function of the tile alone: recomputed here.
    BCU_FN int patch_state(const SceneView& s, int row, int mcell, int pencil, const PencilRow& sp, const RampEvent& ev, int* work) {
        if (edge_row(s, mcell, pencil, 0) < 0) {
            return PATCH_MIXED;
        }
        if ((s.cell_flags[ev.cell] & 1u) == 0) {
            return PATCH_MIXED;
        }
        const int base = s.piece_first[ev.cell];
        if (static_cast<int>(ev.piece) >= s.piece_first[ev.cell + 1] - base) {
            return PATCH_MIXED;
        }
        const Placement E = load_placement(s, ev.cell);
        const float* tp = s.piece_p + 9 * (base + static_cast<int>(ev.piece));
        const float3 w0 = to_world(E, make3(tp[0], tp[1], tp[2])), w1 = to_world(E, make3(tp[3], tp[4], tp[5])), w2 = to_world(E, make3(tp[6], tp[7], tp[8]));
        const float3 e1 = w1 - w0, e2 = w2 - w0, d = ev.xw - w0;
        float2 coords;
        if (!triangle_coordinates(e1, e2, d, &coords) || coords.x < 0.0f || coords.y < 0.0f || coords.x + coords.y > 1.0f) {
            return PATCH_MIXED;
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
        float3 probes[7], corner[3];
        for (int q = 0; q < 3; ++q) {
            corner[q] = w0 + (pu[q] / static_cast<float>(n)) * e1 + (pv[q] / static_cast<float>(n)) * e2;
        }
        probes[0] = corner[0];
        probes[1] = corner[1];
        probes[2] = corner[2];
        probes[3] = 0.5f * (corner[0] + corner[1]);
        probes[4] = 0.5f * (corner[1] + corner[2]);
        probes[5] = 0.5f * (corner[2] + corner[0]);
        probes[6] = (1.0f / 3.0f) * (corner[0] + corner[1] + corner[2]);
        const bool parallel = sp.shape == 2;
        const float3 normal = normalize(cross(e1, e2));
        const int first_view = s.lview_f_first[row], views = s.lview_f_first[row + 1] - first_view;
        int vw = views;
        float fi[7], fj[7], depth_max = 0.0f;
        for (int q = 0; q < 7; ++q) {
            fi[q] = fj[q] = 0.0f;
        }
        // ONE look-up, at the patch's centre; the others are read from the map's own cells. Its state is the look-up's answer (0, 1 or neither), where
        // the ramp has no say on a parallel pencil: the last test of the patch (the reach below) holds only where the centre's ramp has no edge within its
        // reach, so the ramp is not made (and a patch that fails the test is mixed whatever the look-up says).
        const auto centre = [&]() -> int {
            RampEvent probe = ev;
            probe.xw = probes[6];
            int counts[WORK_SIZE] = {};
            RampTail tail;
            const Visibility vis = pencil_visibility(s, row, mcell, pencil, sp, probe, probes[6], true, counts, &tail);
            float t = vis.t;
            RampRequest request;
            float answer;
            if (!parallel && ramp_asked(s, mcell, pencil, t) && !pencil_ramp_request(s, row, mcell, pencil, sp, probes[6], t, probe, &request, &answer)) {
                t = answer;
            }
            work[WORK_ASKED] += counts[WORK_ASKED];
            work[WORK_SEEN] += counts[WORK_SEEN];
            work[WORK_HIDDEN] += counts[WORK_HIDDEN];
            work[WORK_PATCH_UNSURE] += counts[WORK_UNSURE];
            work[WORK_PATCH_PROBES] += 1;
            return counts[WORK_UNSURE] > 0 ? PATCH_MIXED : (t == 1.0f ? PATCH_LIT : (t == 0.0f ? PATCH_SHADOW : PATCH_MIXED));
        };
        // Where the probes stand in the map: the view of the centre's, the others in it; false where one is in no view.
        const auto place = [&]() -> bool {
            for (int q = 6; q >= 0; --q) {
                bool placed = false;
                for (int w = 0; w < views && !placed; ++w) {
                    if (q < 6 && w != vw) {
                        continue;
                    }
                    const MapView pv = load_map_view(s, first_view + w);
                    float a_, b_, depth;
                    if (parallel) {
                        const float3 foot = probes[q] - dot(probes[q] - pv.origin, pv.forward) * pv.forward - pv.origin;
                        a_ = dot(foot, pv.ax) / dot(pv.ax, pv.ax);
                        b_ = dot(foot, pv.ay) / dot(pv.ay, pv.ay);
                        depth = dot(probes[q] - pv.origin, pv.forward);
                    } else {
                        const float3 dd = probes[q] - pv.origin;
                        const float f = dot(dd, pv.forward);
                        if (!(f > 0.0f)) {
                            continue;
                        }
                        a_ = dot(dd, pv.ax) / (f * dot(pv.ax, pv.ax));
                        b_ = dot(dd, pv.ay) / (f * dot(pv.ay, pv.ay));
                        depth = length(dd);
                    }
                    if (!in_face(pv, a_, b_)) {
                        continue;
                    }
                    vw = w;
                    fi[q] = index_i(pv, a_);
                    fj[q] = index_j(pv, b_);
                    depth_max = fmaxf(depth_max, depth);
                    placed = true;
                }
                if (!placed) {
                    return false;
                }
            }
            return true;
        };
        // Whether the six other probes see the cell of the map as the centre does (and the receiver's plane is usable there).
        const auto agree = [&](int centre_state) -> bool {
            const MapView pv = load_map_view(s, first_view + vw);
            for (int q = 5; q >= 0; --q) {
                const int ci = min(max(static_cast<int>(floorf(fi[q] + 0.5f)), 0), pv.width - 1);
                const int cj = min(max(static_cast<int>(floorf(fj[q] + 0.5f)), 0), pv.height - 1);
                const float3 start = parallel ? view_start_at(pv, ci, cj) : pv.origin;
                const float3 along = parallel ? pv.forward : view_direction_at(pv, ci, cj);
                const float across_normal = dot(along, normal);
                if (fabsf(across_normal) < s.edge_normal_usable) {
                    return false;
                }
                const float plane_depth = dot(w0 - start, normal) / across_normal;
                const float tol = s.edge_depth_tolerance * fmaxf(1.0f, fabsf(plane_depth));
                const bool lit = hit_distance(s, pv, ci, cj) >= plane_depth - tol;
                if (lit != (centre_state == PATCH_LIT)) {
                    return false;
                }
            }
            return true;
        };
        // The patch's last test: the nearest change of the first meeting from the mean of the probes lies beyond their spread, the footprint and the reach.
        const auto far_enough = [&]() -> bool {
            const int erow = edge_row(s, mcell, pencil, vw);
            const MapView pv = load_map_view(s, first_view + vw);
            float ci = 0.0f, cj = 0.0f;
            for (int q = 0; q < 7; ++q) {
                ci += fi[q] / 7.0f;
                cj += fj[q] / 7.0f;
            }
            float spread = 0.0f;
            for (int q = 0; q < 7; ++q) {
                spread = fmaxf(spread, hypotf(fi[q] - ci, fj[q] - cj));
            }
            const int ii = min(max(static_cast<int>(floorf(ci + 0.5f)), 0), pv.width - 1);
            const int jj = min(max(static_cast<int>(floorf(cj + 0.5f)), 0), pv.height - 1);
            const EdgeAt e0 = edge_at(s, erow, pv.width, jj * pv.width + ii);
            if (e0.partner < 0) {
                return true;
            }
            const float nearest = sqrtf(static_cast<float>(e0.dx) * static_cast<float>(e0.dx) + static_cast<float>(e0.dy) * static_cast<float>(e0.dy));
            float reach;
            const float cell_size = step_a(pv) * length(pv.ax);
            if (parallel) {
                reach = sqrtf(2.0f) * 0.5f * depth_max * sp.width / cell_size;
            } else {
                const int sx = min(max(ii + e0.dx, 0), pv.width - 1), sy = min(max(jj + e0.dy, 0), pv.height - 1);
                const float blocker = fminf(hit_distance(s, pv, sx, sy), hit_distance(s, pv, e0.partner % pv.width, e0.partner / pv.width));
                reach = isfinite(blocker) && blocker > 0.0f ? 0.5f * sp.spacing / blocker * 3.0f / cell_size : 0.0f;
            }
            return nearest > spread + 1.5f + reach;
        };
        int state = PATCH_UNKNOWN;
        if (parallel) {
            if (!place() || !far_enough()) {
                return PATCH_MIXED;
            }
            state = centre();
            if (state != PATCH_MIXED && !agree(state)) {
                state = PATCH_MIXED;
            }
        } else {
            state = centre();
            if (state != PATCH_MIXED && (!place() || !agree(state) || !far_enough())) {
                state = PATCH_MIXED;
            }
        }
        if (state == PATCH_UNKNOWN) {
            state = PATCH_MIXED;
        }
        return state;
    }


    BCU_FN RampEvent ramp_event(const DirectEvent& e) {
        RampEvent r;
        r.cell = e.cell;
        r.piece = static_cast<std::uint32_t>(e.m.word & 0xffffffffULL);
        r.xw = e.xw;
        r.point = e.m.point;
        r.geometric = e.m.side.m;
        return r;
    }

    // The term of a pencil pair that is no finite bin (lights.cpp: the kernel toward the pencil's target, times its radiance), and the
    // map and the pencil's row.
    struct PencilTerm {
        float3 term;
        int row;
    };

    BCU_FN PencilTerm pencil_term(const SceneView& s, const DirectEvent& e, int cell, int k, const PairGeometry& g) {
        const Placement S = load_placement(s, cell);
        const float3 xl = to_local(S, e.xw);
        float3 target = g.sp.origin;
        if (g.sp.shape == 2) {
            target = xl + (2.0f * g.sp.radius + length(xl - g.sp.centre)) * (-1.0f * g.sp.axis);
        }
        const float3 kernel = kernel_toward_point(s, e, to_world(S, target));
        PencilTerm t;
        t.term = make3(kernel.x * g.radiance.x, kernel.y * g.radiance.y, kernel.z * g.radiance.z);
        t.row = map_row(s, cell, k);
        return t;
    }

    // The first part of a pencil pair: the patch's state (patch_state; UNKNOWN where the scene has no patches), and what the pair counts for it (8: lit, 9: shadow,
    // 10: left to the map's look-up).
    BCU_FN int pair_pencil_patch(const SceneView& s, const DirectEvent& e, int cell, int k, const PencilRow& sp, int row, int* work) {
        const int split = s.light_i[1];
        const int state = split > 0 ? patch_state(s, row, cell, k, sp, ramp_event(e), work) : PATCH_UNKNOWN;
        if (state == PATCH_LIT) {
            work[8] += 1;
        } else if (state == PATCH_SHADOW) {
            work[9] += 1;
        } else if (split > 0) {
            work[10] += 1;
        }
        return state;
    }

    // The map's look-up of a pair the patch leaves open (pencil_visibility): true where it ends in the line the map could not decide (*out has it, with the
    // contribution), else *t is the map's answer.
    BCU_FN bool pair_look_up(const SceneView& s, const DirectEvent& e, int cell, int k, const PencilRow& sp, int row, float3 weighted, int* work, Unresolved* out,
                             float* t) {
        out->value = make3(0.0f, 0.0f, 0.0f);
        out->has_line = false;
        RampTail unused_tail;
        const Visibility vis = pencil_visibility(s, row, cell, k, sp, ramp_event(e), e.xw, false, work, &unused_tail);
        if (vis.needs_line) {
            out->has_line = true;
            out->line.start = e.xw;
            out->line.target = vis.target;
            out->line.contribution = weighted;
            return true;
        }
        *t = vis.t;
        return false;
    }

    // What a pencil pair adds where the patch leaves it open: its value (weight applied) where the map decided, else the line the map could not decide and what
    // it adds where it passes (the ramp, if asked, is applied to the line's result by pair_pencil_finish).
    // PAIR_WALK: the pair's ramp is a walk of the map's levels (a parallel pencil); *request holds what the walk reads and *out.value.x the map's answer.
    BCU_FN PairStatus pair_pencil_look(const SceneView& s, const DirectEvent& e, int cell, int k, const PencilRow& sp, int row, float3 weighted, int* work,
                                       Unresolved* out, RampRequest* request) {
        float t;
        if (pair_look_up(s, e, cell, k, sp, row, weighted, work, out, &t)) {
            return PAIR_DONE;
        }
        const float answered = t;
        if (s.light_i[0] != 0 && ramp_asked(s, cell, k, answered)) {
            float answer;
            if (pencil_ramp_request(s, row, cell, k, sp, e.xw, answered, ramp_event(e), request, &answer)) {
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

    // The end of a pencil pair whose ramp is a walk: the share the walk gave (negative: no ramp, the map's answer stands) times the pair's value, or the
    // pair's tail where the receiver's own shadows are still to be taken (value.x: the map's answer).
    // (`weighted` is the pair's term times the event's weight, made once where the pair was read and carried with the walk.)
    BCU_FN PairStatus pair_pencil_walked(const SceneView& s, int event_cell, const RampRequest& request, float share, float3 weighted, float3* value) {
        *value = make3(0.0f, 0.0f, 0.0f);
        const MapView pv = load_map_view(s, s.lview_f_first[request.row] + request.view);
        const int i = static_cast<int>(floorf(request.fi + 0.5f)), j = static_cast<int>(floorf(request.fj + 0.5f));
        if (ramp_tail_needed(s, pv.gv, event_cell, i, j, pv.width, pv.height, request.t > 0.5f, share)) {
            *value = make3(request.t, 0.0f, 0.0f);
            return PAIR_TAIL;
        }
        const float t = share < 0.0f ? request.t : share;
        if (t > 0.0f) {
            *value = t * weighted;
        }
        return PAIR_DONE;
    }

    // The end of a pencil pair whose line was traced: the share that got through goes through the ramp where it is 0 or 1. PAIR_WALK where the ramp is a walk
    // (*request holds what it reads, *value.x the share that got through); else the pair's value, the contribution times the share.
    BCU_FN PairStatus pair_pencil_finish(const SceneView& s, const DirectEvent& e, int cell, int k, float3 weighted, float through, RampRequest* request,
                                         float3* value) {
        *value = make3(0.0f, 0.0f, 0.0f);
        float t = through;
        if (s.light_i[0] != 0 && ramp_asked(s, cell, k, through)) {
            float answer;
            const PencilRow sp = load_pencil(s, s.pencil_i_first[cell] + k);
            if (pencil_ramp_request(s, map_row(s, cell, k), cell, k, sp, e.xw, through, ramp_event(e), request, &answer)) {
                *value = make3(through, 0.0f, 0.0f);
                return PAIR_WALK;
            }
            t = answer;
        }
        if (t > 0.0f) {
            *value = t * weighted;
        }
        return PAIR_DONE;
    }

}  // namespace bcu
