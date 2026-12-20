// The arithmetic of the formula cell's operator stage that decides something (private to
// frontend/formula/device/operator): the direction squares, the half-open and margin tests of the entry locator, the
// rule that picks a piece's neighbours, and the entry locator's own rule. Written once, compiled for the host and for
// the device (single precision, no fused multiply-add: the tree's flags), so that the kernels and the host's code
// (formula_correction.cpp: the stencil rule) call the same functions. Every literal is suffixed; the math calls are the
// f forms.
#pragma once

#include <math.h>

#ifdef __CUDACC__
#define OP_HD __host__ __device__
#else
#define OP_HD
#endif

namespace bolt::op_math {

    constexpr float PI_F = 3.14159265358979323846f;
    constexpr float SLOPE_FLOOR = 1.0e-3f;

    struct V2 {
        float x, y;
    };
    struct V3 {
        float x, y, z;
    };
    struct Fr {
        V3 t1, t2, m;
    };

    OP_HD inline float dot3(V3 a, V3 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    // ---- the squares (core/squares.hpp, the same expressions) ----

    OP_HD inline V2 square_to_disc(V2 s) {
        const float a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
        if (a == 0.0f && b == 0.0f) {
            return {0.0f, 0.0f};
        }
        float r, phi;
        if (::fabsf(a) > ::fabsf(b)) {
            r = a;
            phi = (PI_F / 4.0f) * (b / a);
        } else {
            r = b;
            phi = PI_F / 2.0f - (PI_F / 4.0f) * (a / b);
        }
        return {r * ::cosf(phi), r * ::sinf(phi)};
    }

    OP_HD inline V2 disc_to_square(V2 d) {
        const float r = ::sqrtf(d.x * d.x + d.y * d.y);
        if (r == 0.0f) {
            return {0.5f, 0.5f};
        }
        float phi = ::atan2f(d.y, d.x);
        if (phi < -PI_F / 4.0f) {
            phi += 2.0f * PI_F;
        }
        float a, b;
        if (phi < PI_F / 4.0f) {
            a = r;
            b = phi * a / (PI_F / 4.0f);
        } else if (phi < 3.0f * PI_F / 4.0f) {
            b = r;
            a = -(phi - PI_F / 2.0f) * b / (PI_F / 4.0f);
        } else if (phi < 5.0f * PI_F / 4.0f) {
            a = -r;
            b = (phi - PI_F) * a / (PI_F / 4.0f);
        } else {
            b = -r;
            a = -(phi - 3.0f * PI_F / 2.0f) * b / (PI_F / 4.0f);
        }
        return {0.5f * (a + 1.0f), 0.5f * (b + 1.0f)};
    }

    OP_HD inline V3 square_direction(const Fr& f, V2 s) {
        const V2 d = square_to_disc(s);
        const float q = 1.0f - d.x * d.x - d.y * d.y;
        const float z = ::sqrtf(0.0f < q ? q : 0.0f);
        return {d.x * f.t1.x + d.y * f.t2.x + z * f.m.x, d.x * f.t1.y + d.y * f.t2.y + z * f.m.y,
                d.x * f.t1.z + d.y * f.t2.z + z * f.m.z};
    }

    OP_HD inline int interval_of(float t, int n) {
        const int v = static_cast<int>(::floorf(t * static_cast<float>(n)));
        return v < 0 ? 0 : (v > n - 1 ? n - 1 : v);
    }

    OP_HD inline int face_square_of(const Fr& f, V3 w, int K) {
        const V2 s = disc_to_square({dot3(w, f.t1), dot3(w, f.t2)});
        return interval_of(s.x, K) + K * interval_of(s.y, K);
    }

    // ---- the neighbours of an in-entry's piece along the two axes (the correction's stencil of position) ----

    struct Slots {
        int lo[2], hi[2];
        float d_lo[2], d_hi[2];
    };

    // By the direction of the line of centres the longest shared edge on each side, among the piece's neighbours j = 0
    // .. n - 1
    // (`piece_of(j)`, `length_of(j)`: the piece and the length of the edge they share) that hold K * K squares
    // (`count_of(piece)`); the first of equal lengths stays. `centre_of(piece)` gives {x, y}, the centre of a piece.
    template <class PieceOf, class LengthOf, class CountOf, class CentreOf>
    OP_HD inline Slots stencil_slots(int n, PieceOf piece_of, LengthOf length_of, CountOf count_of, int kk,
                                     CentreOf centre_of, int p) {
        Slots s;
        s.lo[0] = s.lo[1] = s.hi[0] = s.hi[1] = -1;
        s.d_lo[0] = s.d_lo[1] = s.d_hi[0] = s.d_hi[1] = 0.0f;
        float lo_edge[2] = {0.0f, 0.0f}, hi_edge[2] = {0.0f, 0.0f};
        for (int j = 0; j < n; ++j) {
            const int q = piece_of(j);
            if (count_of(q) != kk) {
                continue;
            }
            const auto a = centre_of(q);
            const auto b = centre_of(p);
            const float dx = a.x - b.x, dy = a.y - b.y;
            const int axis = ::fabsf(dx) >= ::fabsf(dy) ? 0 : 1;
            const float along = axis == 0 ? dx : dy;
            const float length = length_of(j);
            if (along < 0.0f) {
                if (length > lo_edge[axis]) {
                    s.lo[axis] = q;
                    lo_edge[axis] = length;
                    s.d_lo[axis] = ::fabsf(along);
                }
            } else {
                if (length > hi_edge[axis]) {
                    s.hi[axis] = q;
                    hi_edge[axis] = length;
                    s.d_hi[axis] = ::fabsf(along);
                }
            }
        }
        return s;
    }

    // ---- the polygon tests of the entry locator (geometry/polygon.cpp, the same expressions); `v` holds x, y of the
    // vertices ----

    OP_HD inline float orient(float ax, float ay, float bx, float by, float px, float py) {
        const bool forward = ax < bx || (ax == bx && ay < by);
        if (forward) {
            const float ex = bx - ax, ey = by - ay, rx = px - ax, ry = py - ay;
            return ex * ry - ey * rx;
        }
        const float ex = ax - bx, ey = ay - by, rx = px - bx, ry = py - by;
        return -(ex * ry - ey * rx);
    }

    OP_HD inline bool holds_half_open(const float* v, int n, float px, float py) {
        if (n < 3) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            const int j = (i + 1) % n;
            const float ax = v[2 * i], ay = v[2 * i + 1], bx = v[2 * j], by = v[2 * j + 1];
            const float ex = bx - ax, ey = by - ay;
            if (ex == 0.0f && ey == 0.0f) {
                continue;
            }
            const float o = orient(ax, ay, bx, by, px, py);
            if (o > 0.0f) {
                continue;
            }
            if (o < 0.0f) {
                return false;
            }
            if (!(ey < 0.0f || (ey == 0.0f && ex > 0.0f))) {
                return false;
            }
        }
        return true;
    }

    OP_HD inline float inside_margin(const float* v, int n, float px, float py) {
        float m = INFINITY;
        for (int i = 0; i < n; ++i) {
            const int j = (i + 1) % n;
            const float ax = v[2 * i], ay = v[2 * i + 1], bx = v[2 * j], by = v[2 * j + 1];
            const float ex = bx - ax, ey = by - ay;
            const float len = ::sqrtf(ex * ex + ey * ey);
            if (len == 0.0f) {
                continue;
            }
            const float q = orient(ax, ay, bx, by, px, py) / len;
            m = q < m ? q : m;
        }
        return m;
    }

    // ---- the entry locator (unified/locate.cpp::find) over flat arrays ----

    struct LocView {
        // By face (global): the bounding box and frame of the face's polygon, its grid, the first grid cell.
        const float* face_lo;     // 2
        const float* face_hi;     // 2
        const float* face_frame;  // 9: t1, t2, m
        const int* face_nu;
        const int* face_nv;
        const int* face_grid0;
        // By grid cell: the pieces (global numbers) it holds, in the order of the pieces: loc_first[g] .. loc_first[g +
        // 1].
        const int* loc_first;
        const int* loc_piece;
        // By piece (global): its polygons, by polygon its vertices (x, y), and its groups.
        const int* pc_poly_start;
        const int* pc_poly_len;
        const int* poly_vtx_start;
        const int* poly_vtx_len;
        const float* vtx;
        const int* in_gfirst;
        const int* out_gfirst;
        int K;
        float settle;
    };

    // The local entry number holding the face point (sx, sy) of face `face` (global) and the direction w; -1 for none.
    // *out: the side.
    OP_HD inline int locate_find(const LocView& L, int face, float sx, float sy, V3 w, bool* out, int piece0) {
        Fr fr;
        const float* fm = L.face_frame + 9 * face;
        fr.t1 = {fm[0], fm[1], fm[2]};
        fr.t2 = {fm[3], fm[4], fm[5]};
        fr.m = {fm[6], fm[7], fm[8]};
        const float lox = L.face_lo[2 * face], loy = L.face_lo[2 * face + 1];
        const float hix = L.face_hi[2 * face], hiy = L.face_hi[2 * face + 1];
        const float wn = dot3(w, fr.m);
        if (wn == 0.0f || !(sx >= lox && sx <= hix && sy >= loy && sy <= hiy)) {
            return -1;
        }
        const bool leaving = wn > 0.0f;
        if (out) {
            *out = leaving;
        }
        const int nu = L.face_nu[face], nv = L.face_nv[face];
        const int iu = interval_of((sx - lox) / (hix - lox), nu);
        const int iv = interval_of((sy - loy) / (hiy - loy), nv);
        const int cell = L.face_grid0[face] + iu + nu * iv;
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        float best = -INFINITY;
        for (int t = L.loc_first[cell]; t < L.loc_first[cell + 1]; ++t) {
            const int pid = L.loc_piece[t];
            float margin = -INFINITY;
            bool half = false;
            for (int k = 0; k < L.pc_poly_len[pid]; ++k) {
                const int poly = L.pc_poly_start[pid] + k;
                const float* v = L.vtx + 2 * L.poly_vtx_start[poly];
                const int n = L.poly_vtx_len[poly];
                const float mg = inside_margin(v, n, sx, sy);
                margin = margin < mg ? mg : margin;
                half = half || holds_half_open(v, n, sx, sy);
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
        const int big = nu > nv ? nu : nv;
        if (closed == 1) {
            piece = found;
        } else if (closed > 1 && open == 1) {
            piece = open_piece;
        } else if (best_piece >= 0 && best >= -L.settle / static_cast<float>(big)) {
            piece = best_piece;
        }
        if (piece < 0) {
            return -1;
        }
        const int square = face_square_of(fr, w, L.K);
        (void)piece0;
        return (leaving ? L.out_gfirst[piece] : L.in_gfirst[piece]) + square;
    }

}  // namespace bolt::op_math
