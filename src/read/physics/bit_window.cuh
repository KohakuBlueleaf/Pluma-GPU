// The nearest shadow edge and the lit share of a footprint (ramp_by_edge, as edge_walk.cuh has it) read from a window of lit bits instead of a walk of
// levels. The window is the search's own (the cells of its radius and the next column and row), a column of it a lane's word with a bit a row (lit for the
// receiver's plane or not), so every lane does the same thing on every row: the pairs that differ are the bits of a word xor the next column's, or xor
// itself shifted by one row; the pair of least key is a minimum over the lanes, and the share a sum over them. A job of radius r takes 2r + 2 columns and
// rows: 16, 32 or 64 (W). Compiles for the device (it shuffles within a warp); no trace call inside.
#pragma once
#include <type_traits>

#include "src/read/physics/edge_walk.cuh"

namespace bcu {

    // The room of a window of W columns and rows: GROUP lanes hold a job (a lane, COLS columns), the word has a bit a row.
    template <int W>
    struct BitWindow {
        static constexpr int GROUP = W < 32 ? W : 32;
        static constexpr int COLS = W / GROUP;
        using Word = typename std::conditional<(W > 32), unsigned long long, unsigned>::type;
        static constexpr int RADIUS = W / 2 - 1;  // the largest radius a window holds (2 r + 2 <= W)
    };

    // How a job ended in a window: the answer, the footprint's half (for the receiver's own shadows) and whether the share's cells were inside the window.
    struct WindowAnswer {
        float result, half;
        bool contained;
        int ending;  // WIN_*: how the walk ended (counted; a first pass that is not WIN_NO_RAMP or WIN_SHARE goes on in the window of its own size)
    };

    // How a walk ended in a window: the nearest edge not sure (a first pass), the edge sure and not usable (no ramp), its share made, or the edge sure and its footprint outside.
    enum WindowEnding : int { WIN_UNSURE = 0, WIN_NO_RAMP, WIN_SHARE, WIN_OUTSIDE };
    constexpr float WINDOW_NOT_FIRST = 3.0e38f;  // `sure_dist` of a window that is the walk's own size: every edge it finds is final

#ifdef __CUDACC__
    // The distance under which an edge found in the window of radius `radius` is the nearest of all (docs/design.md, "The first pass in a smaller window"): every pair whose first cell
    // lies outside the window is at distance `radius` or more (less the rounding of the walk's position and of the distances: 2^-23 (position + radius + 2)).
    __device__ inline float window_sure_distance(float fi, float fj, int radius) {
        const float unit = 1.1920928955078125e-7f;  // 2^-23
        return static_cast<float>(radius) - unit * (fmaxf(fabsf(fi), fabsf(fj)) + static_cast<float>(radius) + 2.0f);
    }

    // The key of a pair (the CPU's (distance, ring, oy, ox, side), the pair's lit side in the last bit) as one number that orders as the key does.
    __device__ unsigned long long window_key(float dist, int ring, int oy, int ox, int side, bool here) {
        const unsigned low = (static_cast<unsigned>(ring) << 24) | (static_cast<unsigned>(oy + 32) << 16) | (static_cast<unsigned>(ox + 32) << 8) |
                             (static_cast<unsigned>(side) << 1) | (here ? 1u : 0u);
        return (static_cast<unsigned long long>(__float_as_uint(dist)) << 32) | low;
    }

#ifdef BCU_WALK_COUNTERS
    // The cells of the window of the given radius (counted).
    __device__ inline int window_cells(const WalkJob& j, int radius) {
        const int rx0 = max(0, j.i - radius), rx1 = min(j.w - 1, j.i + radius), ry0 = max(0, j.j - radius), ry1 = min(j.h - 1, j.j + radius);
        return (min(j.w - 1, rx1 + 1) - rx0 + 1) * (min(j.h - 1, ry1 + 1) - ry0 + 1);
    }
#endif

    // The threshold of a cell (walk_plane less the tolerance) from its column's start point and its row's part of it (b * ay), `inverse` the reciprocal of the normal's cut
    // of the view (1 for a job with no plane); the quotient is the division's, from the reciprocal and its residual.
    __device__ __forceinline__ float row_threshold(const WalkJob& j, float3 column_start, float4 row_part, float inverse) {
        if (j.planar == 0) {
            return j.depth - j.tol;
        }
        const float n = dot(j.xw - (column_start + make_float3(row_part.x, row_part.y, row_part.z)), j.normal);
        const float q = n * inverse;
        return fmaf(fmaf(-q, j.across_normal, n), inverse, q) - j.tol;
    }

    // The band of form B's distance from the threshold (docs/design.md, "the window's exact filter"): the bound of |threshold of form A - threshold of form B| plus the
    // rounding of the distance, from the count of the roundings of both forms: u the unit roundoff, S the sums of the absolute values of the terms of the plane's numerator over
    // the window, dot(|xw| + |origin| + amax |ax| + bmax |ay|, |normal|) / |across_normal|: 50 u S + 4 u tol (the count is in docs/design.md).
    __device__ inline float window_band(const WalkJob& j, int cx1, int cy1) {
        if (j.planar == 0) {
            return 0.0f;
        }
        constexpr float UNIT_ROUNDOFF = 5.9604644775390625e-8f;  // 2^-24
        const float amax = 1.0f + j.a_step * (static_cast<float>(cx1) + j.off) + fabsf(j.a_shift);
        const float bmax = fabsf(j.b_lo) + j.b_step * (static_cast<float>(cy1) + j.off) + fabsf(j.b_shift);
        const float3 m = make_float3(fabsf(j.xw.x) + fabsf(j.origin.x) + amax * fabsf(j.ax.x) + bmax * fabsf(j.ay.x), fabsf(j.xw.y) + fabsf(j.origin.y) + amax * fabsf(j.ax.y) + bmax * fabsf(j.ay.y),
                                     fabsf(j.xw.z) + fabsf(j.origin.z) + amax * fabsf(j.ax.z) + bmax * fabsf(j.ay.z));
        const float S = (m.x * fabsf(j.normal.x) + m.y * fabsf(j.normal.y) + m.z * fabsf(j.normal.z)) / fabsf(j.across_normal);
        return UNIT_ROUNDOFF * (50.0f * S + 4.0f * j.tol);
    }

    // The job (prepared, its point set, `limit_dist` and `radius` from its window) on a window of W columns: the nearest edge, then the share under its
    // footprint. Every lane of the group calls it together; `active` false is a group with no job (it reads nothing, its answer is not used).
    template <int W>
    __device__ WindowAnswer window_walk(WalkJob& j, bool active, float limit_dist, int radius, unsigned lig, float sure_dist) {
        using T = BitWindow<W>;
        using Word = typename T::Word;
        constexpr int G = T::GROUP, C = T::COLS;
        const unsigned full = 0xffffffffu;
        WindowAnswer out;
        out.result = -1.0f;
        out.half = 0.0f;
        out.contained = true;
        out.ending = WIN_NO_RAMP;
        const int rx0 = max(0, j.i - radius), rx1 = min(j.w - 1, j.i + radius), ry0 = max(0, j.j - radius), ry1 = min(j.h - 1, j.j + radius);
        const int cx1 = min(j.w - 1, rx1 + 1), cy1 = min(j.h - 1, ry1 + 1);
        const int rows = active ? cy1 - ry0 + 1 : 0;
        // the lit bits: the word of a column, a bit a row
        // (a cell is its distance against the plane at the cell, less the tolerance, as walk_plane has it. A column's cells are first taken against form B of the plane,
        // its value at the column's first row and a slope a row: x = distance less that threshold, one load and one multiply-add, the bit is x >= 0, and the column's
        // smallest |x| is kept. A column whose smallest |x| is under the band has cells that may be wrong: its rows are taken again and the cells with |x| < band
        // are taken against walk_plane's own value: docs/design.md, "the window's exact filter".)
        const float inverse_normal = j.planar == 0 ? 1.0f : 1.0f / j.across_normal;
        const float slope = walk_row_slope(j);
        const float band = window_band(j, cx1, cy1);
        Word word[C];
#ifdef BCU_WALK_COUNTERS
        int in_band = 0;  // this lane's cells taken against walk_plane
#endif
#pragma unroll
        for (int c = 0; c < C; ++c) {
            word[c] = 0;
            const int x = rx0 + static_cast<int>(lig) + G * c;
            const bool column = active && x <= cx1;
            const float first_row = column ? walk_plane(j, x, ry0) - j.tol : 0.0f;
            const float* hit = j.dist + (column ? ry0 * j.w + x : 0);
            const int stride = j.w;
            float nearest = 3.0e38f;
            // (the rows in parts of 32: a part is one 32-bit word, then put in its place of the column's word)
            for (int r0 = 0; r0 < rows; r0 += 32) {
                const int n = min(32, rows - r0);
                float row = static_cast<float>(r0);
                unsigned lit = 0;
                for (int k = 0; k < n; ++k, hit += stride, row += 1.0f) {
                    walk_lanes();
                    const float distance = *hit - fmaf(row, slope, first_row);
                    lit |= static_cast<unsigned>(column && distance >= 0.0f) << k;
                    nearest = fminf(nearest, fabsf(distance));
                }
                word[c] |= static_cast<Word>(lit) << r0;
            }
            if (column) {
                j.cells += rows;
            }
#ifdef BCU_WALK_COUNTERS
            if (column) {
                walk_add(WC_BAND_COLUMNS, 1);
                walk_add(WC_BAND_COLUMNS_OPEN, nearest < band ? 1 : 0);
            }
#endif
            if (column && nearest < band) {
                const float3 column_start = walk_column_start(j, x);
                for (int r = 0; r < rows; ++r) {
                    const float distance = j.dist[(ry0 + r) * j.w + x] - fmaf(static_cast<float>(r), slope, first_row);
                    if (fabsf(distance) < band) {
                        const float b = j.b_lo + j.b_step * (static_cast<float>(ry0 + r) + j.off) + j.b_shift;
                        const float3 part = b * j.ay;
                        const float threshold = row_threshold(j, column_start, make_float4(part.x, part.y, part.z, 0.0f), inverse_normal);
                        word[c] = (word[c] & ~(static_cast<Word>(1) << r)) | (static_cast<Word>(j.dist[(ry0 + r) * j.w + x] >= threshold) << r);
#ifdef BCU_WALK_COUNTERS
                        ++in_band;
#endif
                    }
                }
            }
        }
#ifdef BCU_WALK_COUNTERS
        // The check and the measure of the filter: every cell's bit against walk_plane's, the cells inside the band (own piece, other pieces in the receiver's plane, the
        // rest), the largest count of a lane against the mean, and the cells of the receiver's own piece that read shadow.
        for (int c = 0; c < C; ++c) {
            const int x = rx0 + static_cast<int>(lig) + G * c;
            if (!(active && x <= cx1)) {
                continue;
            }
            const int bin = j.planar == 0 ? 3 : (fabsf(j.across_normal) < 1.0e-2f ? 0 : (fabsf(j.across_normal) < 1.0e-1f ? 1 : 2));
            const float first_row = walk_plane(j, x, ry0) - j.tol;
            for (int r = 0; r < rows; ++r) {
                const int at = (ry0 + r) * j.w + x;
                const float d = j.dist[at];
                const bool bit_a = d >= walk_plane(j, x, ry0 + r) - j.tol;
                const bool chosen = ((word[c] >> r) & 1) != 0;
                walk_add(WC_LIT_CELLS, 1);
                walk_add(WC_LIT_CHANGED, chosen != bit_a ? 1 : 0);
                const bool own = j.hit_cell[at] == j.own_cell && j.hit_key[at] == static_cast<std::uint64_t>(j.own_piece);
                if (own) {
                    walk_add(WC_OWN_CELLS_0 + bin, 1);
                    walk_add(WC_OWN_DARK_A_0 + bin, bit_a ? 0 : 1);
                    walk_add(WC_OWN_DARK_F_0 + bin, chosen ? 0 : 1);
                }
                const float distance = d - fmaf(static_cast<float>(r), slope, first_row);
                if (fabsf(distance) >= band) {
                    walk_add(WC_BAND_WRONG, (distance >= 0.0f) != bit_a ? 1 : 0);
                } else {
                    walk_add(WC_BAND_IN, 1);
                    walk_add(own ? WC_BAND_OWN : (j.hit_cell[at] == j.own_cell && j.hit_same_plane(at) ? WC_BAND_PLANE : WC_BAND_REST), 1);
                }
            }
        }
        {
            int most = in_band, total = in_band;
            for (int o = G / 2; o > 0; o >>= 1) {
                most = max(most, __shfl_xor_sync(full, most, o, G));
                total += __shfl_xor_sync(full, total, o, G);
            }
            if (active && lig == 0) {
                walk_add(WC_BAND_JOBS, 1);
                walk_add(WC_BAND_MAXLANE, most);
                walk_add(WC_BAND_LANESUM, total);
                walk_add(WC_BAND_LANES, G);
            }
        }
#endif
        // the next column's word
        Word next[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            next[c] = __shfl_down_sync(full, word[c], 1, G);
        }
        if (C == 2) {
            const Word second = __shfl_sync(full, word[C - 1], 0, G);
            if (lig == G - 1) {
                next[0] = second;
            }
        }
        // the pairs that differ and the least of them
        const int rows_h = ry1 - ry0 + 1, rows_v = min(ry1, j.h - 2) - ry0 + 1;
        const Word mask_h = rows_h <= 0 ? 0 : (static_cast<Word>(1) << rows_h) - 1, mask_v = rows_v <= 0 ? 0 : (static_cast<Word>(1) << rows_v) - 1;
        unsigned long long best = ~0ULL;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int x = rx0 + static_cast<int>(lig) + G * c;
            const bool first = active && x <= rx1;
            const int ox = x - j.i;
            Word h = first && x + 1 < j.w ? ((word[c] ^ next[c]) & mask_h) : 0;
            while (h != 0) {
                const int r = sizeof(Word) == 8 ? __ffsll(static_cast<long long>(h)) - 1 : __ffs(static_cast<int>(h)) - 1;
                h &= h - 1;
                const int y = ry0 + r;
                const float d1 = fabsf(j.fi - (static_cast<float>(x) + 0.5f)), d2 = fmaxf(0.0f, fabsf(j.fj - static_cast<float>(y)) - 0.5f);
                const float dist = fmaxf(d1, d2);
                if (dist < limit_dist) {
                    const int oy = y - j.j;
                    best = min(best, window_key(dist, max(abs(ox), abs(oy)), oy, ox, 0, ((word[c] >> r) & 1) != 0));
                }
            }
            Word v = first ? ((word[c] ^ (word[c] >> 1)) & mask_v) : 0;
            while (v != 0) {
                const int r = sizeof(Word) == 8 ? __ffsll(static_cast<long long>(v)) - 1 : __ffs(static_cast<int>(v)) - 1;
                v &= v - 1;
                const int y = ry0 + r;
                const float d1 = fabsf(j.fj - (static_cast<float>(y) + 0.5f)), d2 = fmaxf(0.0f, fabsf(j.fi - static_cast<float>(x)) - 0.5f);
                const float dist = fmaxf(d1, d2);
                if (dist < limit_dist) {
                    const int oy = y - j.j;
                    best = min(best, window_key(dist, max(abs(ox), abs(oy)), oy, ox, 1, ((word[c] >> r) & 1) != 0));
                }
            }
        }
        for (int o = G / 2; o > 0; o >>= 1) {
            best = min(best, __shfl_xor_sync(full, best, o, G));
        }
        // the nearest pair: its shadow side's cell gives the blocker and the footprint
        bool go = active && best != ~0ULL;
        // (a first pass, in a window smaller than the walk's: the answer is final only for an edge nearer than the window's sure distance)
        const bool first_pass = sure_dist < WINDOW_NOT_FIRST;
        if (first_pass && !(best != ~0ULL && __uint_as_float(static_cast<unsigned>(best >> 32)) < sure_dist)) {
            go = false;
            out.ending = WIN_UNSURE;
            out.contained = false;
        }
#ifdef BCU_WALK_COUNTERS
        if (!first_pass && active && lig == 0 && best == ~0ULL) {
            walk_exact(WE_RING_16 + (W == 16 ? 0 : (W == 32 ? 1 : 2)), WE_BUCKETS - 1);
        }
#endif
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
        float half = 0.0f;
        if (go) {
            const unsigned low = static_cast<unsigned>(best & 0xffffffffULL);
            const float dist = __uint_as_float(static_cast<unsigned>(best >> 32));
            const bool here = (low & 1u) != 0;
            const int side = static_cast<int>((low >> 1) & 1u), ox = static_cast<int>((low >> 8) & 255u) - 32, oy = static_cast<int>((low >> 16) & 255u) - 32;
            const int px = j.i + ox, py = j.j + oy, nx = px + (side == 0 ? 1 : 0), ny = py + (side == 1 ? 1 : 0);
            const int sx = here ? nx : px, sy = here ? ny : py;
            const float blocker = walk_plane(j, sx, sy) - walk_hit(j, sx, sy);
            half = (0.5f * blocker * j.width) / j.cell_size;
            out.half = half;
#ifdef BCU_WALK_COUNTERS
            if (!first_pass && lig == 0) {
                const int which = W == 16 ? 0 : (W == 32 ? 1 : 2);
                walk_exact(WE_RING_16 + which, static_cast<int>(low >> 24));
                const int need = max(max(j.i - static_cast<int>(floorf(j.fi - half + 0.5f)), static_cast<int>(ceilf(j.fi + half + 0.5f)) - 1 - j.i),
                                     max(j.j - static_cast<int>(floorf(j.fj - half + 0.5f)), static_cast<int>(ceilf(j.fj + half + 0.5f)) - 1 - j.j));
                walk_exact(WE_NEED_16 + which, need);
            }
#endif
            go = dist < half && j.fi - half >= -0.5f && j.fj - half >= -0.5f && j.fi + half <= static_cast<float>(j.w) - 0.5f &&
                 j.fj + half <= static_cast<float>(j.h) - 0.5f;
        }
        if (go) {
            x0 = max(0, static_cast<int>(floorf(j.fi - half + 0.5f)));
            x1 = min(j.w, static_cast<int>(ceilf(j.fi + half + 0.5f)));
            y0 = max(0, static_cast<int>(floorf(j.fj - half + 0.5f)));
            y1 = min(j.h, static_cast<int>(ceilf(j.fj + half + 0.5f)));
            go = x0 < x1 && y0 < y1;
            if (go && (x0 < rx0 || x1 - 1 > cx1 || y0 < ry0 || y1 - 1 > cy1)) {
                out.contained = false;
                out.ending = WIN_OUTSIDE;
                go = false;
            }
        }
        // the share: the overlap of each cell of the footprint with it, lit or not, summed over the lanes
        // (a cell's overlap is a part in x times a part in y, and the rows between the first and the last are whole: a column's lit rows are a count of
        // bits and the first and last row's parts; the lit sum is over the columns, the area the sum of the x parts times the sum of the y parts)
        float lit = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f;
        if (go) {
            const int n = y1 - y0;
            const float dy_first = cell_overlap(half, static_cast<float>(y0) - j.fj);
            const float dy_last = n > 1 ? cell_overlap(half, static_cast<float>(y1 - 1) - j.fj) : 0.0f;
            sum_dy = n > 1 ? dy_first + dy_last + static_cast<float>(n - 2) : dy_first;
            const Word whole = n > 2 ? ((static_cast<Word>(1) << (n - 2)) - 1) << 1 : 0;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int x = rx0 + static_cast<int>(lig) + G * c;
                if (x >= x0 && x < x1) {
                    const float dx = cell_overlap(half, static_cast<float>(x) - j.fi);
                    const Word bits = word[c] >> (y0 - ry0);
                    const int whole_lit = sizeof(Word) == 8 ? __popcll(static_cast<unsigned long long>(bits & whole)) : __popc(static_cast<unsigned>(bits & whole));
                    const float lit_dy = static_cast<float>(whole_lit) + ((bits & 1) != 0 ? dy_first : 0.0f) + (n > 1 && ((bits >> (n - 1)) & 1) != 0 ? dy_last : 0.0f);
                    sum_dx += dx;
                    lit += dx * lit_dy;
                }
            }
        }
        for (int o = G / 2; o > 0; o >>= 1) {
            lit += __shfl_xor_sync(full, lit, o, G);
            sum_dx += __shfl_xor_sync(full, sum_dx, o, G);
        }
        if (go) {
            const float area = sum_dx * sum_dy;
            out.result = area > 0.0f ? lit / area : -1.0f;
            out.ending = WIN_SHARE;
        }
        return out;
    }
#endif

}  // namespace bcu
