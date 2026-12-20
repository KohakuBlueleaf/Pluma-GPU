// The walk of tau on the device (formula_tau.cpp `walk` and the loops that call
// it): one thread a line of the batch, a line of an in-entry's lattice or of a
// state's own measure; every crossing of the straight line with the cell's
// content in the host's order, the patch at each, the gaps booked as records.
// Run twice: counting the records of each line, then writing them.
#pragma once

#include "tau_math.cuh"
#include "tau_patch_impl.cuh"
#include "tau_texture.cuh"
#include "tau_walk_data.hpp"

namespace bolt::tau {

    constexpr int MAXC = 28;            // room for the crossings of a line (the host's longest has 15)
    constexpr float SELF_HIT_F = 1e-9f; // formula_constants::SELF_HIT

    struct WalkOut {
        // counts per line (count mode) or the offsets (write mode)
        int* n_tri;
        int* n_sink;
        int* n_arr;
        const int* off_tri;
        const int* off_sink;
        const int* off_arr;
        int* n_task;
        const int* off_task;
        TauArrival* task;
        TauTriple* tri;
        TauSink* sink;
        TauArrivalRec* arr;
        TauLedger* ledger;
        bool write;
    };

    __device__ inline void add_ll(long long* p, long long v) {
        atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
    }

    // How the host's event_at starts the line it asks the base cell about: 0 the line that enters through `face` at
    // `st`, 1 the line that leaves the piece `piece`, 2 a line from the middle of the gap; `from` is the gap's true
    // start.
    struct StartInfo {
        int kind;
        int face;
        float2 st;
        float3 from;
        int piece;
    };

    // One line's emission state.
    struct Emit {
        const WalkOut* O;
        int line, cell, phase;
        int ntri, nsink, narr;
        __device__ TauLedger* L() const {
            return O->ledger + cell;
        }
        __device__ void tri(int source, int destination, float w, const float* mom) {
            if (O->write) {
                TauTriple& t = O->tri[O->off_tri[line] + ntri];
                t.source = source;
                t.destination = destination;
                t.weight = w;
                for (int k = 0; k < MOMENTS; ++k) {
                    t.mom[k] = mom[k];
                }
            }
            ++ntri;
        }
        __device__ void sink(int source, float w, const float* mom) {
            if (O->write) {
                TauSink& t = O->sink[O->off_sink[line] + nsink];
                t.source = source;
                t.weight = w;
                for (int k = 0; k < MOMENTS; ++k) {
                    t.mom[k] = mom[k];
                }
            }
            ++nsink;
        }
        int ntask = 0;
        // An arrival at a surface with a law: a task for the law stage.
        __device__ void law_task(int cell_, int a_global, int patch, int piece, int side, float3 point, float3 travel,
                                 float w, bool from_entry, const StartInfo& si, bool reversed) {
            if (O->write) {
                TauArrival& t = O->task[O->off_task[line] + ntask];
                t.cell = cell_;
                t.a = a_global;
                t.patch = patch;
                t.piece = piece;
                t.side = side;
                t.point = point;
                t.travel = travel;
                t.other = si.from;
                t.w = w;
                t.start_kind = si.kind;
                t.face = si.face;
                t.st = si.st;
                t.entry_key = reversed ? 1 : 0;
                t.start_piece = si.piece;
                t.flags = from_entry ? ARRIVAL_FROM_ENTRY : 0;
                t.phase = phase;
                t.order = static_cast<long long>(O->off_task[line]) + ntask;
            }
            ++ntask;
        }
        __device__ void arrival(int a_global, bool from_entry, float w, float3 albedo) {
            if (O->write) {
                TauArrivalRec& t = O->arr[O->off_arr[line] + narr];
                t.a = a_global;
                t.phase = phase;
                t.flags = from_entry ? ARRIVAL_FROM_ENTRY : 0;
                t.w = w;
                const float3 v = w * albedo;
                t.albedo[0] = v.x;
                t.albedo[1] = v.y;
                t.albedo[2] = v.z;
                t.rays[0] = t.rays[1] = t.rays[2] = 0.0f;
                t.x_num_terms = t.z_num_terms = 0;
                t.allowance = 0.0f;
                add_ll(&L()->arrivals, 1LL);
            }
            ++narr;
        }
    };

    struct Crossing {
        float t;
        int piece; // GLOBAL
        int front_first;
    };

    struct ExitInfo {
        float distance;
        int face; // LOCAL
        float2 st;
        float3 point;
    };

    // ---------------------------------------------------------------------------------------------------------------
    // geometry

    __device__ inline float2 face_coords(const TauFace& f, float3 x) {
        const float3 r = x - f.origin;
        return make2(dot(r, f.eu) / dot(f.eu, f.eu), dot(r, f.ev) / dot(f.ev, f.ev));
    }
    __device__ inline float3 face_point(const TauFace& f, float2 st) {
        return f.origin + st.x * f.eu + st.y * f.ev;
    }

    // unified/geometry.cpp ray_exit
    __device__ inline bool ray_exit(const WalkIn& X, int cell, float3 o, float3 d, ExitInfo* out) {
        const TauCellDesc& cd = X.S.cell[cell];
        bool found = false;
        float best = INFINITY;
        for (int f = 0; f < cd.face_count; ++f) {
            const TauFace& face = X.S.face[cd.face_base + f];
            const float dn = dot(d, face.normal);
            if (!(dn > 0.0f)) {
                continue;
            }
            const float t = dot(face.origin - o, face.normal) / dn;
            if (t < best) {
                best = t;
                out->distance = t;
                out->face = f;
                found = true;
            }
        }
        if (found) {
            const TauFace& face = X.S.face[cd.face_base + out->face];
            out->point = o + out->distance * d;
            out->st = face_coords(face, out->point);
        }
        return found;
    }

    // formula_geometry.cpp: the closed triangle test, and the padded slab test
    __device__ inline bool ray_triangle(float3 o, float3 d, const TauPiece& pc, float* t) {
        const float3 base = pc.p[0];
        const float3 e1 = pc.p[1] - base, e2 = pc.p[2] - base;
        const float3 h = cross(d, e2);
        const float det = dot(e1, h);
        if (det == 0.0f) {
            return false;
        }
        const float inv = 1.0f / det;
        const float3 s = o - base;
        const float u = dot(s, h) * inv;
        if (u < 0.0f || u > 1.0f) {
            return false;
        }
        const float3 q = cross(s, e1);
        const float v = dot(d, q) * inv;
        if (v < 0.0f || u + v > 1.0f) {
            return false;
        }
        *t = dot(e2, q) * inv;
        return *t > 0.0f;
    }

    __device__ inline bool hits_box(float3 o, float3 inv, float3 lo, float3 hi, float tmax) {
        float t0 = 0.0f, t1 = tmax;
        for (int a = 0; a < 3; ++a) {
            const float i = comp(inv, a);
            const float oa = comp(o, a), la = comp(lo, a), ha = comp(hi, a);
            float nr = (la - oa) * i, fr = (ha - oa) * i;
            if (nr != nr || fr != fr) {
                if (oa < la || oa > ha) {
                    return false;
                }
                continue;
            }
            if (nr > fr) {
                const float tmp = nr;
                nr = fr;
                fr = tmp;
            }
            t0 = t0 > nr ? t0 : nr;
            t1 = t1 < fr ? t1 : fr;
            if (t0 > t1) {
                return false;
            }
        }
        return true;
    }

    // TriangleTree::all_hits: every member met by o + t d for 0 < t < tmax, as (t,
    // piece) in increasing (t, piece). Returns the number (more than `room` sets
    // *over).
    __device__ inline int all_hits(const WalkIn& X, int cell, float3 o, float3 d, float tmax, float* ht, int* hp,
                                   int room, bool* over) {
        int n = 0;
        const int root = X.W.root[cell];
        if (root < 0) {
            return 0;
        }
        const float inf = INFINITY;
        const float3 inv =
            make3(d.x == 0.0f ? inf : 1.0f / d.x, d.y == 0.0f ? inf : 1.0f / d.y, d.z == 0.0f ? inf : 1.0f / d.z);
        int stack[128];
        int top = 0;
        stack[top++] = root;
        while (top > 0) {
            const TauTreeNode& node = X.W.node[stack[--top]];
            if (!hits_box(o, inv, node.lo, node.hi, tmax)) {
                continue;
            }
            if (node.count > 0) {
                for (int k = node.first; k < node.first + node.count; ++k) {
                    const int m = X.W.member[k];
                    float h = 0.0f;
                    if (ray_triangle(o, d, X.S.piece[m], &h) && h < tmax) {
                        if (n < room) {
                            ht[n] = h;
                            hp[n] = m;
                        } else {
                            *over = true;
                        }
                        ++n;
                    }
                }
            } else if (top + 2 <= 128) {
                stack[top++] = node.first;
                stack[top++] = node.second;
            }
        }
        if (n > room) {
            n = room;
        }
        for (int i = 1; i < n; ++i) {
            const float t = ht[i];
            const int p = hp[i];
            int j = i - 1;
            while (j >= 0 && (ht[j] > t || (ht[j] == t && hp[j] > p))) {
                ht[j + 1] = ht[j];
                hp[j + 1] = hp[j];
                --j;
            }
            ht[j + 1] = t;
            hp[j + 1] = p;
        }
        return n;
    }

    // The comparison asked for by the owner (formula-tau-3, standing note): how many lines have a crossing that the
    // hardware's own (watertight) triangle test would decide otherwise than the host's `ray_triangle`. The watertight
    // test of Woop, Benthin and Wald (2013), single precision, over the same tree and boxes; an edge function that is
    // exactly 0 is taken as a hit (the hardware settles it by a rule and an exact fallback) and counted apart.
    __device__ inline bool watertight_hit(float3 o, float3 d, const TauPiece& pc, float* t, bool* zero) {
        const float ad[3] = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};
        int kz = ad[0] > ad[1] ? (ad[0] > ad[2] ? 0 : 2) : (ad[1] > ad[2] ? 1 : 2);
        int kx = kz == 2 ? 0 : kz + 1, ky = kx == 2 ? 0 : kx + 1;
        if (comp(d, kz) < 0.0f) {
            const int tmp = kx;
            kx = ky;
            ky = tmp;
        }
        const float Sx = comp(d, kx) / comp(d, kz), Sy = comp(d, ky) / comp(d, kz), Sz = 1.0f / comp(d, kz);
        const float3 A = pc.p[0] - o, B = pc.p[1] - o, C = pc.p[2] - o;
        const float Ax = comp(A, kx) - Sx * comp(A, kz), Ay = comp(A, ky) - Sy * comp(A, kz);
        const float Bx = comp(B, kx) - Sx * comp(B, kz), By = comp(B, ky) - Sy * comp(B, kz);
        const float Cx = comp(C, kx) - Sx * comp(C, kz), Cy = comp(C, ky) - Sy * comp(C, kz);
        const float U = Cx * By - Cy * Bx, V = Ax * Cy - Ay * Cx, W = Bx * Ay - By * Ax;
        if (U == 0.0f || V == 0.0f || W == 0.0f) {
            *zero = true;
        }
        if ((U < 0.0f || V < 0.0f || W < 0.0f) && (U > 0.0f || V > 0.0f || W > 0.0f)) {
            return false;
        }
        const float det = U + V + W;
        if (det == 0.0f) {
            return false;
        }
        const float T = U * (Sz * comp(A, kz)) + V * (Sz * comp(B, kz)) + W * (Sz * comp(C, kz));
        *t = T / det;
        return *t > 0.0f;
    }

    // Counts one line: the sets of members it meets before tmax by the two tests (the tree's boxes cull alike),
    // compared as sets.
    __device__ inline void edge_compare(const WalkIn& X, int cell, float3 o, float3 d, float tmax, const float* ht,
                                        const int* hp, int nh) {
        int* diag = X.W.diag;
        const int root = X.W.root[cell];
        atomicAdd(&diag[0], 1);
        if (root < 0) {
            return;
        }
        const float inf = INFINITY;
        const float3 inv =
            make3(d.x == 0.0f ? inf : 1.0f / d.x, d.y == 0.0f ? inf : 1.0f / d.y, d.z == 0.0f ? inf : 1.0f / d.z);
        int mine[MAXC], theirs[MAXC];
        int nm = 0, nt = 0;
        bool zero = false, overflow = false;
        for (int i = 0; i < nh && i < MAXC; ++i) {
            mine[nm++] = hp[i];
        }
        int stack[128];
        int top = 0;
        stack[top++] = root;
        while (top > 0) {
            const TauTreeNode& node = X.W.node[stack[--top]];
            if (!hits_box(o, inv, node.lo, node.hi, tmax)) {
                continue;
            }
            if (node.count > 0) {
                for (int k = node.first; k < node.first + node.count; ++k) {
                    const int m = X.W.member[k];
                    float t = 0.0f;
                    if (watertight_hit(o, d, X.S.piece[m], &t, &zero) && t < tmax) {
                        if (nt < MAXC) {
                            theirs[nt++] = m;
                        } else {
                            overflow = true;
                        }
                    }
                }
            } else if (top + 2 <= 128) {
                stack[top++] = node.first;
                stack[top++] = node.second;
            }
        }
        // sort both by piece and compare
        for (int i = 1; i < nm; ++i) {
            const int v = mine[i];
            int j = i - 1;
            while (j >= 0 && mine[j] > v) {
                mine[j + 1] = mine[j];
                --j;
            }
            mine[j + 1] = v;
        }
        for (int i = 1; i < nt; ++i) {
            const int v = theirs[i];
            int j = i - 1;
            while (j >= 0 && theirs[j] > v) {
                theirs[j + 1] = theirs[j];
                --j;
            }
            theirs[j + 1] = v;
        }
        bool differ = overflow || nm != nt;
        for (int i = 0; !differ && i < nm; ++i) {
            differ = mine[i] != theirs[i];
        }
        if (differ) {
            atomicAdd(&diag[1], 1);
        }
        if (zero) {
            atomicAdd(&diag[2], 1);
        }
    }

    // EntryLocator::find: the entry (LOCAL number) holding the face point st and
    // the direction w, or -1; *out says the side.
    __device__ inline int locator_find(const WalkIn& X, int cell, int face, float2 st, float3 w, bool* out) {
        const TauCellDesc& cd = X.S.cell[cell];
        const TauFace& fc = X.S.face[cd.face_base + face];
        const float wn = dot(w, fc.normal);
        if (wn == 0.0f || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y)) {
            return -1;
        }
        const bool leaving = wn > 0.0f;
        if (out) {
            *out = leaving;
        }
        const int nu = fc.nu, nv = fc.nv;
        const int iu = interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
        const int iv = interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
        const int cellk = fc.grid_first + iu + nu * iv;
        const int first = X.W.grid_start[cellk], count = X.W.grid_count[cellk];
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        float best = -INFINITY;
        for (int k = 0; k < count; ++k) {
            const int pid = X.W.grid_piece[first + k];
            const TauEPiece& ep = X.W.epiece[cd.epiece_base + pid];
            float margin = -INFINITY;
            bool half = false;
            for (int q = 0; q < ep.poly_count; ++q) {
                const TauPoly& poly = X.S.poly[ep.poly_first + q];
                const float mg = inside_margin(X.S.pts + poly.pt_first, poly.pt_count, st);
                margin = mg > margin ? mg : margin;
                half = half || holds_half_open(X.S.pts + poly.pt_first, poly.pt_count, st);
            }
            if (margin >= 0.0f) {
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
        } else if (best_piece >= 0 && best >= -X.W.entry_settle / static_cast<float>(nu > nv ? nu : nv)) {
            piece = best_piece;
        }
        if (piece < 0) {
            return -1;
        }
        const F3Frame frame{fc.t1, fc.t2, fc.normal};
        const int square = face_square_of(frame, w, cd.K);
        const TauEPiece& ep = X.W.epiece[cd.epiece_base + piece];
        return (leaving ? ep.out_first : ep.in_first) + square;
    }

    __device__ inline bool in_footprint(const WalkIn& X, const TauFace& f, float2 st) {
        for (int k = 0; k < f.fp_count; ++k) {
            const TauPoly& poly = X.S.poly[f.fp_first + k];
            if (holds_half_open(X.S.pts + poly.pt_first, poly.pt_count, st)) {
                return true;
            }
        }
        return false;
    }

    // PatchSet::in_face_piece for an entry piece (LOCAL): the piece (GLOBAL) of the
    // fragment that holds the face point, or -1.
    __device__ inline int in_face_piece(const WalkIn& X, int cell, int epiece, float2 st) {
        const TauEPiece& ep = X.W.epiece[X.S.cell[cell].epiece_base + epiece];
        for (int k = 0; k < ep.frag_count; ++k) {
            const TauFrag& f = X.S.frag[X.W.epiece_frag[ep.frag_first + k]];
            if (frag_holds(X.S, f, st)) {
                return f.piece;
            }
        }
        return -1;
    }

    // formula_tau.cpp through_piece
    __device__ inline int through_piece(const WalkIn& X, int cell, const ExitInfo& ex, float3 d) {
        bool leaves_by = false;
        const int o = locator_find(X, cell, ex.face, ex.st, d, &leaves_by);
        if (o < 0 || !leaves_by) {
            return -1;
        }
        const TauCellDesc& cd = X.S.cell[cell];
        const int j = in_face_piece(X, cell, X.W.out_piece[cd.out_base + o], ex.st);
        return j >= 0 && (X.S.piece[j].flags & PIECE_TWO_SIDED) && X.S.piece[j].face == ex.face ? j : -1;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // the walk

    // ---------------------------------------------------------------------------------------------------------------------------------------------
    // The base cell's first meeting (RegionContent::march, enter, leave, start; TriangleRegion::answer; formula_tau.cpp
    // event_at), on the base cell's own tree.

    __device__ inline bool point_in_triangle_2d(float2 q, float2 c0, float2 c1, float2 c2) {
        const float area = cross(c1 - c0, c2 - c0);
        const float sign = area > 0.0f ? 1.0f : -1.0f;
        const float2 c[3] = {c0, c1, c2};
        for (int k = 0; k < 3; ++k) {
            const float2 a = c[k], b = c[(k + 1) % 3];
            if (sign * cross(b - a, q - a) < 0.0f) {
                return false;
            }
        }
        return area != 0.0f;
    }

    // surface_event.cpp coverage_at: the coverage of a partly covered surface at a point (1 where the surface is
    // opaque).
    __device__ inline float coverage_at(const TauStatic& S, const TauPiece& pc, float3 world_origin, float3 point) {
        if (pc.opacity_mode == 0) {
            return 1.0f;
        }
        float alpha = pc.opacity_factor;
        if (pc.opacity_texture >= 0) {
            const float2 b = triangle_barycentric(pc.tp, point + world_origin, S.law.eps);
            const float2 uv = (1.0f - b.x - b.y) * pc.tuv[0] + b.x * pc.tuv[1] + b.y * pc.tuv[2];
            alpha = pc.opacity_factor * texture_channel(S, pc.opacity_texture, uv, 3);
        }
        if (pc.opacity_mode == 1) {
            return alpha >= pc.opacity_cutoff ? 1.0f : 0.0f;
        }
        return fminf(fmaxf(alpha, 0.0f), 1.0f);
    }

    __device__ inline bool piece_there(const WalkIn& X, int piece, float3 point) {
        const TauPiece& pc = X.S.piece[piece];
        return !(pc.flags & PIECE_PARTIAL) || coverage_at(X.S, pc, X.S.cell[pc.cell].world_origin, point) > 0.0f;
    }

    // frontend/triangles/piece_tree.cpp box_entry
    __device__ inline float box_entry(float3 o, float3 inv, float3 lo, float3 hi) {
        float t0 = -INFINITY, t1 = INFINITY;
        for (int ax = 0; ax < 3; ++ax) {
            float ta = (comp(lo, ax) - comp(o, ax)) * comp(inv, ax), tb = (comp(hi, ax) - comp(o, ax)) * comp(inv, ax);
            if (ta != ta || tb != tb) {
                continue;
            }
            if (ta > tb) {
                const float tmp = ta;
                ta = tb;
                tb = tmp;
            }
            t0 = t0 < ta ? ta : t0;
            t1 = t1 < tb ? t1 : tb;
        }
        return (t0 <= t1 && t1 >= 0.0f) ? t0 : INFINITY;
    }

    // A thread's stack of the tree's nodes: its place in memory and the distance of two entries (a thread of the walk
    // keeps it in local memory, stride 1; a thread of the law's events in shared memory, the block's size apart, so
    // that the lanes of a warp use different banks).
    constexpr int NODE_STACK = 48;
    struct StackRef {
        int* p;
        int stride;
        __device__ inline int& at(int i) const {
            return p[i * stride];
        }
    };

    // PieceTree::nearest (no candidate): the nearest member met for t in (t_lo, limit), planes skip_plane and -1
    // skipped; ties to the lower index.
    __device__ inline int base_nearest(const WalkIn& X, int cell, float3 o, float3 d, int skip_plane, float limit,
                                       float t_lo, float* t_out, StackRef sr) {
        const int root = X.W.broot[cell];
        if (root < 0) {
            return -1;
        }
        const float3 inv = make3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
        float t = limit;
        int hit = -1;
        int top = 0;
        sr.at(top++) = root;
        while (top > 0) {
            const TauTreeNode& n = X.W.bnode[sr.at(--top)];
            if (box_entry(o, inv, n.lo, n.hi) > t) {
                continue;
            }
            if (n.count == 0) {
                if (top + 2 <= NODE_STACK) {
                    sr.at(top++) = n.first;
                    sr.at(top++) = n.second;
                }
                continue;
            }
            for (int k = n.first; k < n.first + n.count; ++k) {
                const int i = X.W.bmember[k];
                const TauPiece& pc = X.S.piece[i];
                if (pc.plane == skip_plane || pc.plane == -1) {
                    continue;
                }
                float ti = 0.0f;
                if (!ray_triangle(o, d, pc, &ti)) {
                    continue;
                }
                if (ti > t_lo && (ti < t || (ti == t && i < hit))) {
                    t = ti;
                    hit = i;
                }
            }
        }
        *t_out = t;
        return hit;
    }

    constexpr int MEET_SURFACE = 0, MEET_EXIT = 1, MEET_ABSORBED = 2;
    struct Meeting {
        int kind, piece, face, back;
        float distance;
        float3 point;
        float2 st;
    };

    __device__ inline Meeting meeting_absorbed(float distance) {
        Meeting m;
        m.kind = MEET_ABSORBED;
        m.piece = -1;
        m.face = -1;
        m.back = 0;
        m.distance = distance;
        m.point = make3(0.0f, 0.0f, 0.0f);
        m.st = make2(0.0f, 0.0f);
        return m;
    }

    __device__ inline Meeting march(const WalkIn& X, int cell, float3 o, float3 d, int skip_plane, StackRef sr) {
        const TauStatic& S = X.S;
        ExitInfo ex;
        if (!ray_exit(X, cell, o, d, &ex)) {
            return meeting_absorbed(0.0f);
        }
        const float to_exit = ex.distance > 0.0f ? ex.distance : 0.0f;
        float best = to_exit, past = 0.0f;
        int hit = base_nearest(X, cell, o, d, skip_plane, to_exit, past, &best, sr);
        // a partly covered surface of coverage 0 at the point is not there: look past it
        while (hit >= 0 && !piece_there(X, hit, o + best * d)) {
            past = best;
            best = to_exit;
            hit = base_nearest(X, cell, o, d, skip_plane, to_exit, past, &best, sr);
        }
        Meeting m = meeting_absorbed(to_exit);
        if (hit >= 0) {
            const TauPiece& pc = S.piece[hit];
            const bool back = dot(d, pc.m) > 0.0f;
            if (back && !(pc.flags & PIECE_TWO_SIDED)) {
                return meeting_absorbed(best);
            }
            m.kind = MEET_SURFACE;
            m.piece = hit;
            m.back = back ? 1 : 0;
            m.distance = best;
            m.point = o + best * d;
            return m;
        }
        // at the exit, a surface lying in that face is met from behind: the pieces of the face in the cell's order
        const TauCellDesc& cd = S.cell[cell];
        const TauFace& fc = S.face[cd.face_base + ex.face];
        for (int k = 0; k < fc.fp_count_piece; ++k) {
            const int i = S.face_piece[fc.fp_first_piece + k];
            const TauPiece& pc = S.piece[i];
            if (pc.back_across) {
                continue; // the side that faces this cell is the neighbour's: the line leaves and meets it there
            }
            if (point_in_triangle_2d(ex.st, pc.st[0], pc.st[1], pc.st[2])) {
                if (!piece_there(X, i, ex.point)) {
                    continue;
                }
                if (!(pc.flags & PIECE_TWO_SIDED)) {
                    return meeting_absorbed(to_exit);
                }
                m.kind = MEET_SURFACE;
                m.piece = i;
                m.back = 1;
                m.face = ex.face;
                m.distance = to_exit;
                m.point = ex.point;
                m.st = ex.st;
                return m;
            }
        }
        m.kind = MEET_EXIT;
        m.piece = -1;
        m.face = ex.face;
        m.distance = to_exit;
        m.point = ex.point;
        m.st = ex.st;
        return m;
    }

    __device__ inline Meeting meeting_enter(const WalkIn& X, int cell, int face, float2 st, float3 d, StackRef sr) {
        const TauStatic& S = X.S;
        const TauCellDesc& cd = S.cell[cell];
        const TauFace& fc = S.face[cd.face_base + face];
        const float3 q = face_point(fc, st);
        for (int k = 0; k < fc.fp_count_piece; ++k) {
            const int i = S.face_piece[fc.fp_first_piece + k];
            const TauPiece& pc = S.piece[i];
            if (point_in_triangle_2d(st, pc.st[0], pc.st[1], pc.st[2])) {
                if (!piece_there(X, i, q)) {
                    continue;
                }
                Meeting m = meeting_absorbed(0.0f);
                m.kind = MEET_SURFACE;
                m.piece = i;
                m.face = face;
                m.distance = 0.0f;
                m.point = q;
                m.st = st;
                return m;
            }
        }
        return march(X, cell, q, d, -1, sr);
    }

    __device__ inline Meeting meeting_leave(const WalkIn& X, int cell, int piece, float3 from, float3 d, StackRef sr) {
        const TauStatic& S = X.S;
        const TauPiece& pc = S.piece[piece];
        if (pc.face >= 0) {
            const TauFace& fg = S.face[S.cell[cell].face_base + pc.face];
            if (dot(d, fg.normal) > 0.0f) {
                Meeting m = meeting_absorbed(0.0f);
                m.kind = MEET_EXIT;
                m.face = pc.face;
                m.point = from;
                m.st = face_coords(fg, from);
                return m;
            }
            return (pc.flags & PIECE_TWO_SIDED) ? march(X, cell, from, d, pc.plane, sr) : meeting_absorbed(0.0f);
        }
        return march(X, cell, from, d, pc.plane, sr);
    }

    // event_at of the host for the arrival `a`: whether the first meeting of the line is the arrival's piece at its
    // distance. `m` is the meeting; kind: why not (0 it is, 1 the line passes out of the cell, 2 absorbed, 3 another
    // piece, 4 the distance disagrees).
    __device__ inline bool event_present(const WalkIn& X, const TauArrival& a, Meeting* mout, float* expected_out,
                                         int* why, StackRef sr) {
        const TauStatic& S = X.S;
        Meeting m;
        float3 begin = a.other;
        if (a.start_kind == 0) {
            m = meeting_enter(X, a.cell, a.face, a.st, a.travel, sr);
        } else if (a.start_kind == 1) {
            m = meeting_leave(X, a.cell, a.start_piece, a.other, a.travel, sr);
        } else {
            begin = 0.5f * (a.other + a.point);
            m = march(X, a.cell, begin, a.travel, -1, sr);
        }
        const float expected = length(a.point - begin);
        *mout = m;
        *expected_out = expected;
        if (m.kind != MEET_SURFACE) {
            *why = m.kind == MEET_EXIT ? 1 : 2;
            return false;
        }
        if (m.piece != a.piece) {
            *why = 3;
            return false;
        }
        if (!(fabsf(m.distance - expected) <= S.law.pencil_round * expected)) {
            *why = 4;
            return false;
        }
        *why = 0;
        return true;
    }

    enum Kind { K_IN = 0, K_LEAVE = 1, K_ARRIVE = 2, K_OUT = 3, K_SINK = 4 };
    struct End {
        int kind, index; // index LOCAL to the cell
    };

    struct Walk {
        const WalkIn* X;
        Emit* E;
        int cell;
        const TauCellDesc* cd;
        float3 d;
        int entry_face = -1;
        float2 entry_st = {0.0f, 0.0f};

        __device__ int reverse_in(int o) const { // the in-entry that is the reverse of out-entry o
            const int gp = cd->out_base + o;
            const TauEPiece& ep = X->W.epiece[cd->epiece_base + X->W.out_piece[gp]];
            return ep.in_first + reversed_square(X->W.out_square[gp], cd->K);
        }
        __device__ int reverse_out(int i) const {
            const int gp = cd->in_base + i;
            const TauEPiece& ep = X->W.epiece[cd->epiece_base + X->W.in_piece[gp]];
            return ep.out_first + reversed_square(X->W.in_square[gp], cd->K);
        }
        __device__ int leaving_of(int a) const {
            return X->W.leaving_of_arrive[cd->arrive_base + a];
        }
        __device__ int arriving_of(int l) const {
            return X->W.arriving_of_leave[cd->leave_base + l];
        }
        __device__ int source_of(End e) const {
            return e.kind == K_IN ? e.index : cd->nin + e.index;
        }
        __device__ int destination_of(End e) const {
            return e.kind == K_ARRIVE ? e.index : cd->nA + e.index;
        }
        __device__ int reverse_source(End e) const {
            return e.kind == K_OUT ? reverse_in(e.index) : cd->nin + leaving_of(e.index);
        }
        __device__ float family_of(End e) const {
            const float* fam = X->W.family + cd->node_base;
            switch (e.kind) {
            case K_IN:
                return fam[e.index];
            case K_LEAVE:
                return fam[cd->nin + e.index];
            case K_ARRIVE:
                return fam[cd->nin + leaving_of(e.index)];
            case K_OUT:
                return fam[reverse_in(e.index)];
            default:
                return 0.0f;
            }
        }

        __device__ void in_moment(int in, float3 point, float3 inward, float w, float* m) const {
            const int gp = cd->in_base + in;
            const TauEPiece& ep = X->W.epiece[cd->epiece_base + X->W.in_piece[gp]];
            const int square = X->W.in_square[gp];
            const TauFace& face = X->S.face[cd->face_base + ep.face];
            const float2 co = face_coords(face, point);
            const float2 rel = co - ep.ref;
            const float2 sq = disc_to_square(make2(dot(inward, face.t1), dot(inward, face.t2)));
            const int iu = square % cd->K, iv = square / cd->K;
            const float inv = 1.0f / static_cast<float>(cd->K);
            m[0] = w * rel.x * face.eu_len;
            m[1] = w * rel.y * face.ev_len;
            m[2] = w * (sq.x - (static_cast<float>(iu) + 0.5f) * inv);
            m[3] = w * (sq.y - (static_cast<float>(iv) + 0.5f) * inv);
            m[4] = 0.0f;
        }
        // formula_tau.cpp leave_moment for a surface patch: the place on the patch about its centroid along its two
        // axes and, for a state of a side of squares, the direction's place in its square about the square's centre
        // (slots 3 and 4).
        __device__ void leave_moment(int leaving, float3 point, float3 away, float w, float* m) const {
            const TauPatch& P = X->S.patch[X->W.patch_of_leave[cd->leave_base + leaving]];
            const float3 rel = point - P.centroid;
            m[0] = w * dot(rel, P.t1);
            m[1] = w * dot(rel, P.t2);
            m[2] = m[3] = m[4] = 0.0f;
            if (!(P.flags & PATCH_UNIFORM)) {
                const int s = leaving - P.leaving_first;
                const int local = s % (cd->K * cd->K);
                const float2 sq = disc_to_square(make2(dot(away, P.t1), dot(away, P.t2)));
                const float inv = 1.0f / static_cast<float>(cd->K);
                m[3] = w * (sq.x - (static_cast<float>(local % cd->K) + 0.5f) * inv);
                m[4] = w * (sq.y - (static_cast<float>(local / cd->K) + 0.5f) * inv);
            }
        }
        __device__ void source_moment(End e, float3 point, float3 inward, float w, float* m) const {
            if (e.kind == K_IN) {
                in_moment(e.index, point, inward, w, m);
            } else if (e.kind == K_LEAVE) {
                leave_moment(e.index, point, inward, w, m);
            } else {
                for (int k = 0; k < MOMENTS; ++k)
                    m[k] = 0.0f;
            }
        }
        __device__ void reverse_moment(End b, float3 point, float3 travel, float w, float* m) const {
            if (b.kind == K_OUT) {
                in_moment(reverse_in(b.index), point, -1.0f * travel, w, m);
            } else if (b.kind == K_ARRIVE) {
                leave_moment(leaving_of(b.index), point, -1.0f * travel, w, m);
            } else {
                for (int k = 0; k < MOMENTS; ++k)
                    m[k] = 0.0f;
            }
        }
        __device__ void add_gap(End a, End b, float w, float3 pa, float3 pb, bool a_real, bool b_real) const {
            if (a.kind == K_SINK && b.kind == K_SINK) {
                return;
            }
            if (E->O->write) {
                add_ll(&E->L()->segments, 1LL);
            }
            float ma[MOMENTS], mb[MOMENTS];
            if (a_real)
                source_moment(a, pa, d, w, ma);
            else
                for (int k = 0; k < MOMENTS; ++k)
                    ma[k] = 0.0f;
            if (b_real)
                reverse_moment(b, pb, d, w, mb);
            else
                for (int k = 0; k < MOMENTS; ++k)
                    mb[k] = 0.0f;
            const int nb = cd->node_base;
            if (b.kind == K_SINK) {
                E->sink(nb + source_of(a), w, ma);
                return;
            }
            if (a.kind == K_SINK) {
                E->sink(nb + reverse_source(b), w, mb);
                return;
            }
            E->tri(nb + source_of(a), destination_of(b), w, ma);
            const int destination_back = a.kind == K_IN ? cd->nA + reverse_out(a.index) : arriving_of(a.index);
            E->tri(nb + reverse_source(b), destination_back, w, mb);
        }
        // An arrival: the weight booked and the albedo of the piece for a uniform patch; a task of the law stage for
        // the others.
        __device__ void arrival(int a_local, int patch, int piece, int side, float3 point, float3 travel, float w,
                                bool from_entry, const StartInfo& si, bool reversed = false) const {
            if (X->S.patch[patch].flags & PATCH_UNIFORM) {
                E->arrival(cd->arrive_base + a_local, from_entry, w,
                           base_colour_at(X->S, X->S.piece[piece], cd->world_origin, point));
            } else {
                if (reversed && E->O->write) {
                    add_ll(&E->L()->probes, 1LL); // event_at of the reversed line
                }
                E->law_task(cell, cd->arrive_base + a_local, patch, piece, side, point, travel, w, from_entry, si,
                            reversed);
            }
        }

        __device__ float gap_weight(End x, End y, float q_origin, bool previous_is_origin) const {
            return 1.0f / (q_origin + (previous_is_origin ? 0.0f : family_of(x)) + family_of(y));
        }

        // formula_tau.cpp `walk` with no medium (sigma = 0): every gap is one
        // segment.
        __device__ void run(End previous, float3 q, float nominal, const Crossing* cr, int ncr, int start_patch,
                            bool leaves, const ExitInfo& ex, int previous_piece, int previous_side,
                            int previous_patch) const {
            int node_stack[NODE_STACK];
            float3 previous_point = q;
            const float q_origin = 1.0f / nominal;
            bool previous_is_origin = true;
            float w = nominal;
            int depth = 0;
            int im_mesh[MAXC], im_n[MAXC];
            int nim = 0;
            const TauStatic& S = X->S;
            for (int k = 0; k < ncr; ++k) {
                const TauPiece& met = S.piece[cr[k].piece];
                const float3 point = cr[k].t > 0.0f ? q + cr[k].t * d : q;
                const bool at_entry = cr[k].t == 0.0f && start_patch >= 0 && k == 0;
                const int near_side = cr[k].front_first ? 1 : -1, far_side = -near_side;
                const int patch_near = at_entry ? start_patch : tau_find(S, cr[k].piece, near_side, point);
                const int patch_far = at_entry ? -1 : tau_find(S, cr[k].piece, far_side, point);
                {
                    // a partly covered surface, or a surface with a law: the kind's own answer at the point (the host's
                    // event_at); where a partly covered surface is not there it is no crossing
                    const bool partial_piece = (S.piece[cr[k].piece].flags & PIECE_PARTIAL) != 0;
                    const bool non_uniform = patch_near >= 0 && !(S.patch[patch_near].flags & PATCH_UNIFORM);
                    if (partial_piece || non_uniform) {
                        if (E->O->write) {
                            add_ll(&E->L()->probes, 1LL);
                        }
                        TauArrival t;
                        t.cell = cell;
                        t.piece = cr[k].piece;
                        t.point = point;
                        t.travel = d;
                        t.other = previous_point;
                        t.start_kind = previous.kind == K_IN ? 0 : (previous.kind == K_LEAVE ? 1 : 2);
                        t.face = entry_face;
                        t.st = entry_st;
                        t.start_piece = previous.kind == K_LEAVE ? previous_piece : -1;
                        Meeting mm;
                        float expected_distance;
                        int why;
                        const bool known = event_present(*X, t, &mm, &expected_distance, &why, StackRef{node_stack, 1});
                        if (!known && partial_piece) {
                            continue; // a hole: no crossing
                        }
                    }
                }
                if (E->O->write) {
                    add_ll(&E->L()->crossings, 1LL);
                }
                End near_end{K_SINK, 0};
                if (patch_near >= 0) {
                    const int s = tau_arriving_state(S, patch_near, -1.0f * d);
                    if (s >= 0) {
                        near_end = {K_ARRIVE, s - cd->arrive_base};
                    } else if (E->O->write) {
                        add_ll(&E->L()->unplaced, 1LL);
                    }
                }
                End far_end{K_SINK, 0};
                if (patch_far >= 0) {
                    const int s = tau_leaving_state(S, patch_far, d);
                    if (s >= 0) {
                        far_end = {K_LEAVE, s - cd->leave_base};
                    } else if (E->O->write) {
                        add_ll(&E->L()->unplaced, 1LL);
                    }
                }
                const bool matter = met.mesh >= 0 && (met.flags & PIECE_OPAQUE_MESH) != 0;
                if (depth == 0) {
                    w = gap_weight(previous, near_end, q_origin, previous_is_origin);
                    const float gap_length = length(point - previous_point);
                    add_gap(previous, near_end, w, previous_point, previous_point + gap_length * d, true, true);
                    const bool from_real = previous.kind == K_IN || previous.kind == K_LEAVE;
                    if (near_end.kind == K_ARRIVE && from_real) {
                        arrival(near_end.index, patch_near, cr[k].piece, near_side, point, d, w, previous.kind == K_IN,
                                previous.kind == K_IN
                                    ? StartInfo{0, entry_face, entry_st, previous_point, -1}
                                    : StartInfo{1, 0, make2(0.0f, 0.0f), previous_point, previous_piece});
                    }
                    if (previous.kind == K_LEAVE && near_end.kind == K_ARRIVE) {
                        arrival(arriving_of(previous.index), previous_patch, previous_piece, previous_side,
                                previous_point, -1.0f * d, w, false,
                                StartInfo{1, 0, make2(0.0f, 0.0f), point, cr[k].piece}, true);
                    }
                }
                if (matter) {
                    int slot = -1;
                    for (int i = 0; i < nim; ++i) {
                        if (im_mesh[i] == met.mesh) {
                            slot = i;
                        }
                    }
                    if (slot < 0 && nim < MAXC) {
                        im_mesh[nim] = met.mesh;
                        im_n[nim] = 0;
                        slot = nim++;
                    }
                    const int before = im_n[slot];
                    im_n[slot] = cr[k].front_first ? before + 1 : (before - 1 > 0 ? before - 1 : 0);
                    depth += im_n[slot] - before;
                }
                if (at_entry) {
                    return;
                }
                previous = far_end;
                previous_is_origin = false;
                previous_point = point;
                previous_piece = cr[k].piece;
                previous_side = far_side;
                previous_patch = patch_far;
            }
            if (leaves && depth == 0) {
                const TauFace& out_face = S.face[cd->face_base + ex.face];
                End end{K_SINK, 0};
                const bool crossed_surface = ncr > 0 && cr[ncr - 1].t == ex.distance &&
                                             S.piece[cr[ncr - 1].piece].face == ex.face &&
                                             (S.piece[cr[ncr - 1].piece].flags & PIECE_TWO_SIDED) != 0;
                bool held = crossed_surface ? false : in_footprint(*X, out_face, ex.st);
                if (held && out_face.has_partial) {
                    // a hole lets the line out: the kind's own answer from the middle of the gap says whether it leaves
                    // there
                    if (E->O->write) {
                        add_ll(&E->L()->probes, 1LL);
                    }
                    const Meeting pm =
                        march(*X, cell, 0.5f * (previous_point + ex.point), d, -1, StackRef{node_stack, 1});
                    held = !(pm.kind == MEET_EXIT && pm.face == ex.face);
                }
                if (!held) {
                    const int out = locator_find(*X, cell, ex.face, ex.st, d, nullptr);
                    if (out >= 0) {
                        end = {K_OUT, out};
                    } else if (E->O->write) {
                        add_ll(&E->L()->unplaced, 1LL);
                    }
                }
                w = gap_weight(previous, end, q_origin, previous_is_origin);
                const float gap_length = length(ex.point - previous_point);
                add_gap(previous, end, w, previous_point, previous_point + gap_length * d, true, true);
                if (previous.kind == K_LEAVE && end.kind == K_OUT && !crossed_surface) {
                    arrival(arriving_of(previous.index), previous_patch, previous_piece, previous_side, previous_point,
                            -1.0f * d, w, true, StartInfo{0, ex.face, ex.st, ex.point, -1}, true);
                }
            } else if (depth == 0) {
                w = gap_weight(previous, End{K_SINK, 0}, q_origin, previous_is_origin);
                if (E->O->write) {
                    add_ll(&E->L()->open_ends, 1LL);
                    atomicAdd(&E->L()->open_weight, w);
                }
                add_gap(previous, End{K_SINK, 0}, w, previous_point, previous_point, true, false);
            } else if (E->O->write) {
                add_ll(&E->L()->matter_ends, 1LL);
                atomicAdd(&E->L()->matter_weight, nominal);
            }
        }
    };

    __device__ inline int upper_index(const int* first, int n, int line) {
        int lo = 0, hi = n; // the first index with first[index] > line
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (first[mid] > line) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo - 1;
    }

    // One line of the batch (formula_tau.cpp 1279 to 1344 for an in-entry's, 1372
    // to 1477 for a state's own).
    __device__ inline void process_line(const WalkIn& X, Emit& E, int line) {
        const float DSX = 0.4142135623730951f,
                    DSY = 0.6180339887498949f; // DIRECTION_SHIFT
        float ht[MAXC];
        int hp[MAXC];
        Crossing cr[MAXC + 2];
        bool over = false;
        if (line < X.W.entry_lines) {
            const int gi = upper_index(X.W.in_line_first, X.W.n_in, line);
            const int cell = X.W.in_cell[gi];
            const TauCellDesc& cd = X.S.cell[cell];
            const int i = gi - cd.in_base;
            const TauEPiece& ep = X.W.epiece[cd.epiece_base + X.W.in_piece[gi]];
            const TauFace& face = X.S.face[cd.face_base + ep.face];
            const int per = cd.l_d * cd.l_d;
            const int k = line - X.W.in_line_first[gi];
            const int jpos = k / per, rem = k % per;
            const int b = rem / cd.l_d, a = rem % cd.l_d;
            const int pi_ = ep.pos_first + jpos;
            const float2 st = X.W.pos_st[pi_];
            const float3 q = face_point(face, st);
            const int start_patch = X.W.pos_start_patch[pi_];
            const int start_piece = start_patch >= 0 ? X.W.pos_start_piece[pi_] : -1;
            const int square = X.W.in_square[gi];
            const float2 sq =
                make2((static_cast<float>(square % cd.K) + (static_cast<float>(a) + DSX) / static_cast<float>(cd.l_d)) /
                          static_cast<float>(cd.K),
                      (static_cast<float>(square / cd.K) + (static_cast<float>(b) + DSY) / static_cast<float>(cd.l_d)) /
                          static_cast<float>(cd.K));
            const F3Frame frame{face.t1, face.t2, face.normal};
            const float3 d = face_square_direction(frame, sq, false);
            const float pi_over = TAU_PI / static_cast<float>(cd.K * cd.K);
            const float w = X.W.pos_w[pi_] * pi_over / (static_cast<float>(cd.l_d) * static_cast<float>(cd.l_d));
            E.cell = cell;
            E.phase = 0;
            if (E.O->write) {
                add_ll(&E.L()->lines, 1LL);
            }
            ExitInfo ex;
            const bool leaves = ray_exit(X, cell, q, d, &ex);
            const float tmax = leaves ? (ex.distance > 0.0f ? ex.distance : 0.0f) : INFINITY;
            int n = 0;
            if (start_patch >= 0) {
                cr[n++] = {0.0f, start_piece, 1};
            }
            const int nh = all_hits(X, cell, q, d, tmax, ht, hp, MAXC, &over);
            if (X.W.diag != nullptr && E.O->write) {
                edge_compare(X, cell, q, d, tmax, ht, hp, nh);
            }
            for (int h = 0; h < nh && n < MAXC + 1; ++h) {
                cr[n++] = {ht[h], hp[h], dot(d, X.S.piece[hp[h]].m) < 0.0f ? 1 : 0};
            }
            if (leaves) {
                const int through = through_piece(X, cell, ex, d);
                if (through >= 0) {
                    cr[n++] = {ex.distance, through, 0};
                }
            }
            if (over && E.O->write) {
                atomicExch(X.W.overflow, 1);
            }
            Walk wk{&X, &E, cell, &cd, d};
            wk.entry_face = ep.face;
            wk.entry_st = st;
            wk.run(End{K_IN, i}, q, w, cr, n, start_patch, leaves, ex, -1, 0, -1);
            return;
        }
        // a state's own line
        const int ga = upper_index(X.W.own_line_first, X.W.n_arrive, line);
        const int cell = X.W.arrive_cell[ga];
        const TauCellDesc& cd = X.S.cell[cell];
        const int a_local = ga - cd.arrive_base;
        const TauPatch& P = X.S.patch[X.W.patch_of_arrive[ga]];
        const int patch_index = X.W.patch_of_arrive[ga];
        const int l = X.W.leaving_of_arrive[ga];
        const int squares = (P.flags & PATCH_UNIFORM) ? cd.K * cd.K : 1;
        const int per = cd.l_d * cd.l_d;
        const int k = line - X.W.own_line_first[ga];
        const int j = k / (squares * per);
        int r = k % (squares * per);
        const int kk = r / per;
        r = r % per;
        const int b = r / cd.l_d, aa = r % cd.l_d;
        const int points = X.W.own_points[ga];
        const int fp = X.W.own_piece[X.W.own_point_first[ga] + j];
        E.cell = cell;
        E.phase = 1;
        if (fp < 0) {
            return;
        }
        const float3 q = X.W.own_q[X.W.own_point_first[ga] + j];
        const TauPiece& src = X.S.piece[fp];
        const F3Frame side_frame =
            P.side > 0 ? F3Frame{src.t1, src.t2, src.m} : F3Frame{src.t1, -1.0f * src.t2, -1.0f * src.m};
        const int own_square = a_local - P.arriving_first;
        const int square = (P.flags & PATCH_UNIFORM) ? kk : own_square;
        const int iu = square % cd.K, iv = square / cd.K;
        const float2 sq = make2((static_cast<float>(iu) + (static_cast<float>(aa) + DSX) / static_cast<float>(cd.l_d)) /
                                    static_cast<float>(cd.K),
                                (static_cast<float>(iv) + (static_cast<float>(b) + DSY) / static_cast<float>(cd.l_d)) /
                                    static_cast<float>(cd.K));
        const F3Frame pf{P.t1, P.t2, P.m};
        const float3 d = face_square_direction((P.flags & PATCH_UNIFORM) ? side_frame : pf, sq, true);
        const float measure = X.W.state_measure[cd.leave_base + l];
        const float w = measure / static_cast<float>(squares) / static_cast<float>(points) /
                        (static_cast<float>(cd.l_d) * static_cast<float>(cd.l_d));
        Walk wk{&X, &E, cell, &cd, d};
        if (!(dot(d, side_frame.m) > 0.0f)) {
            float m[MOMENTS];
            wk.leave_moment(l, q, d, w, m);
            E.sink(cd.node_base + cd.nin + l, w, m);
            if (E.O->write) {
                atomicAdd(&E.L()->below_weight, w);
            }
            return;
        }
        if (E.O->write) {
            add_ll(&E.L()->lines, 1LL);
        }
        ExitInfo ex;
        const bool leaves = ray_exit(X, cell, q, d, &ex);
        const float tmax = leaves ? (ex.distance > 0.0f ? ex.distance : 0.0f) : INFINITY;
        const int nh = all_hits(X, cell, q, d, tmax, ht, hp, MAXC, &over);
        if (X.W.diag != nullptr && E.O->write) {
            edge_compare(X, cell, q, d, tmax, ht, hp, nh);
        }
        int n = 0;
        long long own_plane = 0;
        for (int h = 0; h < nh && n < MAXC + 1; ++h) {
            if (X.S.piece[hp[h]].plane == src.plane) {
                own_plane += ht[h] > SELF_HIT_F ? 1 : 0;
                continue;
            }
            if (ht[h] <= SELF_HIT_F) {
                continue;
            }
            cr[n++] = {ht[h], hp[h], dot(d, X.S.piece[hp[h]].m) < 0.0f ? 1 : 0};
        }
        if (own_plane > 0 && E.O->write) {
            add_ll(&E.L()->own_plane_hits, own_plane);
        }
        if (leaves) {
            const int through = through_piece(X, cell, ex, d);
            if (through >= 0) {
                cr[n++] = {ex.distance, through, 0};
            }
        }
        if (over && E.O->write) {
            atomicExch(X.W.overflow, 1);
        }
        wk.run(End{K_LEAVE, l}, q, w, cr, n, -1, leaves, ex, fp, P.side, patch_index);
    }

} // namespace bolt::tau
