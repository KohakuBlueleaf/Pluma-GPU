#pragma once
// answer_kernel::locate (EntryLocator::find) by one warp, for the sweep's thin
// rounds: the same entry, bit for bit.

#include "bolt/unified/answer_kernel.hpp"

namespace bolt::resident::sweep {

    // A float's order as an unsigned (max of the keys is the key of the max).
    __device__ inline unsigned order_key(Real x) {
        const unsigned b = __float_as_uint(x);
        return (b & 0x80000000u) ? ~b : b | 0x80000000u;
    }
    __device__ inline Real order_value(unsigned u) {
        return __uint_as_float((u & 0x80000000u) ? u & 0x7fffffffu : ~u);
    }

    // Per warp: the margin key and the half-open flag of 32 candidate pieces.
    struct LocateScratch {
        unsigned margin[32];
        int half[32];
    };

    // Every lane calls it with the same arguments and gets the same result.
    // The cell's candidate pieces go 32 at a time; their polygons, flattened,
    // go 32 at a time, a lane a polygon. A piece's margin is the max over its
    // polygons and its half-open flag the or; the piece chosen is the serial
    // loop's: the only closed one, else the only half-open one of several
    // closed, else the first of the largest margin within the settle margin.
    __device__ inline int warp_locate(const answer_kernel::View& v, int face, Vec2 st, Vec3 w, bool* out,
                                      LocateScratch& sh, int lane) {
        namespace ak = answer_kernel;
        constexpr unsigned full = ~0u;
        const AnswerTables::Face& fc = v.faces[face];
        const Real wn = ak::k_dot(w, fc.frame.m);
        if (wn == 0.0 || !(st.x >= fc.lo.x && st.x <= fc.hi.x && st.y >= fc.lo.y && st.y <= fc.hi.y))
            return -1;
        const bool leaving = wn > 0.0;
        *out = leaving;
        const int nu = fc.nu, nv = fc.nv;
        const int iu = ak::interval_of((st.x - fc.lo.x) / (fc.hi.x - fc.lo.x), nu);
        const int iv = ak::interval_of((st.y - fc.lo.y) / (fc.hi.y - fc.lo.y), nv);
        const int cell = fc.cells_first + iu + nu * iv;
        int found = -1, closed = 0, open = 0, open_piece = -1, best_piece = -1;
        Real best = -ak::infinity();
        const ak::Candidates c = ak::candidates_of(v, fc, cell, iu, iv, st);
        const int kb = c.begin, ke = c.end;
        for (int k0 = kb; k0 < ke; k0 += 32) {
            const int k = k0 + lane;
            const bool has = k < ke;
            int pid = -1, q0 = 0, nq = 0;
            if (has)
                c.at(v, k, &pid, &q0, &nq);
            int incl = nq;
            for (int off = 1; off < 32; off <<= 1) {
                const int t = __shfl_up_sync(full, incl, off);
                if (lane >= off)
                    incl += t;
            }
            const int total = __shfl_sync(full, incl, 31);
            sh.margin[lane] = order_key(-ak::infinity());
            sh.half[lane] = 0;
            __syncwarp();
            for (int f0 = 0; f0 < total; f0 += 32) {
                const int f = f0 + lane;
                // The piece slot of flattened polygon f: how many inclusive
                // counts are <= f.
                int g = 0;
                for (int step = 16; step; step >>= 1) {
                    const int at = __shfl_sync(full, incl, g + step - 1);
                    if (at <= f)
                        g += step;
                }
                g = min(g, 31);
                const int base = __shfl_sync(full, q0, g);
                const int before = __shfl_sync(full, incl - nq, g);
                if (f < total) {
                    const int q = c.polygon(v, base + (f - before));
                    const int first = v.poly_vertex_first[q];
                    const Vec2* poly = v.vertices + first;
                    const int count = v.poly_vertex_first[q + 1] - first;
                    const Real m = v.edge_lengths ? ak::inside_margin(poly, v.edge_lengths + first, count, st)
                                                  : ak::inside_margin(poly, count, st);
                    atomicMax(&sh.margin[g], order_key(m));
                    if (ak::holds_half_open(poly, count, st))
                        atomicOr(&sh.half[g], 1);
                }
            }
            __syncwarp();
            const Real margin = order_value(sh.margin[lane]);
            const bool half = sh.half[lane] != 0;
            const unsigned c = __ballot_sync(full, has && margin >= 0.0);
            closed += __popc(c);
            if (c)
                found = __shfl_sync(full, pid, 31 - __clz(c));
            const unsigned h = __ballot_sync(full, has && half);
            open += __popc(h);
            if (h)
                open_piece = __shfl_sync(full, pid, 31 - __clz(h));
            unsigned key = has ? order_key(margin) : 0u;
            for (int off = 16; off; off >>= 1)
                key = max(key, __shfl_xor_sync(full, key, off));
            const unsigned first_max = __ballot_sync(full, has && order_key(margin) == key);
            const Real group_best = order_value(key);
            if (first_max && group_best > best) {
                best = group_best;
                best_piece = __shfl_sync(full, pid, __ffs(first_max) - 1);
            }
            __syncwarp();
        }
        int piece = -1;
        const int larger = nu < nv ? nv : nu;
        if (closed == 1)
            piece = found;
        else if (closed > 1 && open == 1)
            piece = open_piece;
        else if (best_piece >= 0 && best >= -v.entry_settle / larger)
            piece = best_piece;
        if (piece < 0)
            return -1;
        const int square = ak::face_square_of(fc.frame, w, v.K);
        return (leaving ? v.out_group_first[piece] : v.in_group_first[piece]) + square;
    }

}  // namespace bolt::resident::sweep
