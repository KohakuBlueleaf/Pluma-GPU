// The open area of a strip (strip_area.cuh) found by one warp, in a room of shared memory that fits the strip's size (WarpRoom<L, B>: L lines, B break
// heights): the lanes gather the lines of the cones, find the break heights by pairs (the list is sorted and its repeats dropped whenever it could overflow, so
// only distinct heights need room), and take the open length of each stretch between two heights together. Device only (shuffles); no trace call inside.
#pragma once
#include <type_traits>

#include "src/read/physics/strip_area.cuh"

namespace bcu {

    // WARP_BIGGER: the strip's lines or cones do not fit this room, WARP_BIGGER_HEIGHTS: its distinct break heights do not; it goes to the next, larger one.
    enum WarpStrip : int { WARP_AREA = 0, WARP_BIGGER = 1, WARP_BIGGER_HEIGHTS = 2 };

    // A warp's room: L lines (a cone has a line at least, so L cones at most), B break heights of which B - 32 are kept between two steps of the pair loop (a
    // step adds 32 at most), and for more than 32 cones the interval each leaves at the height in hand.
    template <int L, int B>
    struct WarpRoom {
        using Index = std::conditional_t<(L <= 128), unsigned char, unsigned short>;
        static constexpr int LINES = L, BREAKS = B, DISTINCT = B - 32, KEEP = 3 * (B - 32) / 4;
        float a[L], b[L];
        signed char kind[L];
        Index cone[L];
        Index first[L + 1];
        float brk[B];
        float lo[L > 32 ? L : 1], hi[L > 32 ? L : 1];
        Index order[L > 32 ? L : 1];  // the cones by the low end of their interval at the last height taken (a stretch's order is nearly the one before's)
    };

    constexpr unsigned WARP_FULL = 0xffffffffu;

    // Bitonic sort of key[0, size) (size a power of two), the values (where given) going with their keys. The whole warp calls.
    __device__ inline void warp_sort(float* key, float* value, int size, int lane) {
        for (int k = 2; k <= size; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int idx = lane; idx < size; idx += 32) {
                    const int other = idx ^ j;
                    if (other > idx) {
                        const bool up = (idx & k) == 0;
                        const float x = key[idx], y = key[other];
                        if ((x > y) == up) {
                            key[idx] = y;
                            key[other] = x;
                            if (value != nullptr) {
                                const float t = value[idx];
                                value[idx] = value[other];
                                value[other] = t;
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    // The break heights sorted, and of those that lie less than `gap` after the one before (a run of them) only the first kept; the count left.
    template <class R>
    __device__ inline int warp_compact(R& w, int count, float gap, float pad, int lane) {
        int size = 1;
        while (size < count) {
            size <<= 1;
        }
        for (int k = count + lane; k < size; k += 32) {
            w.brk[k] = pad;
        }
        __syncwarp();
        warp_sort(w.brk, nullptr, size, lane);
        int out = 0;
        float carry = -pad;
        for (int base = 0; base < count; base += 32) {
            const int k = base + lane;
            const float v = k < count ? w.brk[k] : pad;
            float before = __shfl_up_sync(WARP_FULL, v, 1);
            before = lane == 0 ? carry : before;
            const bool keep = k < count && (k == 0 || v - before >= gap);
            carry = __shfl_sync(WARP_FULL, v, 31);
            __syncwarp();
            const unsigned m = __ballot_sync(WARP_FULL, keep);
            if (keep) {
                w.brk[out + __popc(m & ((1u << lane) - 1u))] = v;
            }
            out += __popc(m);
            __syncwarp();
        }
        return out;
    }

    // One step of the search for break heights: each lane offers a height (or not); a height offered by two lanes is kept once; the list is made distinct when it
    // could not take another step. False: even so it holds more than three quarters of the room's DISTINCT heights (the next step would sort again).
    template <class R>
    __device__ inline bool warp_offer(R& w, int* count, bool valid, float y, float gap, float pad, int lane) {
        unsigned m = __ballot_sync(WARP_FULL, valid);
        if (valid) {
            const unsigned peers = __match_any_sync(m, __float_as_uint(y));
            valid = lane == __ffs(static_cast<int>(peers)) - 1;
        }
        m = __ballot_sync(WARP_FULL, valid);
        if (valid) {
            w.brk[*count + __popc(m & ((1u << lane) - 1u))] = y;
        }
        *count += __popc(m);
        __syncwarp();
        if (*count > R::DISTINCT) {
            *count = warp_compact(w, *count, gap, pad, lane);
            return *count <= R::KEEP;
        }
        return true;
    }

    // Whether the point (x, y) is on the edge of the cone of line l: it satisfies the cone's other lines (not l, not `other`) to within `slack`.
    template <class R>
    __device__ inline bool warp_on_edge(const R& w, int l, int other, float x, float y, float slack) {
        const int c = w.cone[l];
        for (int m = w.first[c]; m < w.first[c + 1]; ++m) {
            if (m == l || m == other) {
                continue;
            }
            const float v = w.a[m] * y + w.b[m];
            const bool holds = w.kind[m] == 0 ? x >= v - slack : (w.kind[m] == 1 ? x <= v + slack : v >= -slack);
            if (!holds) {
                return false;
            }
        }
        return true;
    }

    // The interval cone c leaves at the height y within [-hx, hx] (lo = hi = hx where it covers nothing).
    template <class R>
    __device__ inline void warp_interval(const R& w, int c, float hx, float y, float* lo, float* hi) {
        float low = -hx, high = hx;
        bool empty = false;
        for (int l = w.first[c]; l < w.first[c + 1]; ++l) {
            const float v = w.a[l] * y + w.b[l];
            if (w.kind[l] == 0) {
                low = fmaxf(low, v);
            } else if (w.kind[l] == 1) {
                high = fminf(high, v);
            } else if (v < 0.0f) {
                empty = true;
            }
        }
        const bool none = empty || !(low < high);
        *lo = none ? hx : low;
        *hi = none ? hx : high;
    }

    // The open length at the height y (the whole warp calls, every lane gets it): the strip's width less what the cones' intervals cover. An interval adds the
    // part beyond the furthest end of the intervals that begin before it. Up to 32 cones a lane takes one and compares with the others by shuffles; more are
    // sorted by their low end and a running maximum is taken.
    template <class R>
    __device__ inline float warp_open_length(R& w, int cones, float hx, float y, int lane) {
        float covered = 0.0f;
        if (cones <= 32) {
            float lo = hx, hi = hx;
            if (lane < cones) {
                warp_interval(w, lane, hx, y, &lo, &hi);
            }
            float reach = lo;
            for (int j = 0; j < cones; ++j) {
                const float lj = __shfl_sync(WARP_FULL, lo, j), hj = __shfl_sync(WARP_FULL, hi, j);
                if (lj < lo || (lj == lo && j < lane)) {
                    reach = fmaxf(reach, hj);
                }
            }
            covered = fmaxf(0.0f, hi - reach);
        } else if constexpr (R::LINES > 32) {
            for (int k = lane; k < cones; k += 32) {
                warp_interval(w, w.order[k], hx, y, &w.lo[k], &w.hi[k]);
            }
            __syncwarp();
            // Odd-even passes put the intervals in order of their low end; from the last stretch's order few are needed.
            for (bool moved = true; moved;) {
                bool swapped = false;
                for (int phase = 0; phase < 2; ++phase) {
                    for (int p = lane; 2 * p + phase + 1 < cones; p += 32) {
                        const int k = 2 * p + phase;
                        if (w.lo[k] > w.lo[k + 1]) {
                            const float tl = w.lo[k], th = w.hi[k];
                            const typename R::Index ti = w.order[k];
                            w.lo[k] = w.lo[k + 1];
                            w.hi[k] = w.hi[k + 1];
                            w.order[k] = w.order[k + 1];
                            w.lo[k + 1] = tl;
                            w.hi[k + 1] = th;
                            w.order[k + 1] = ti;
                            swapped = true;
                        }
                    }
                    __syncwarp();
                }
                moved = __any_sync(WARP_FULL, swapped);
            }
            float carry = -hx - 1.0f;
            for (int base = 0; base < cones; base += 32) {
                const bool in = base + lane < cones;
                const float l = in ? w.lo[base + lane] : hx, h = in ? w.hi[base + lane] : hx;
                float p = h;
                for (int s = 1; s < 32; s <<= 1) {
                    const float o = __shfl_up_sync(WARP_FULL, p, s);
                    if (lane >= s) {
                        p = fmaxf(p, o);
                    }
                }
                float before = __shfl_up_sync(WARP_FULL, p, 1);
                before = lane == 0 ? carry : fmaxf(before, carry);
                covered += fmaxf(0.0f, h - fmaxf(l, before));
                carry = fmaxf(carry, __shfl_sync(WARP_FULL, p, 31));
            }
            __syncwarp();
        }
        for (int s = 16; s > 0; s >>= 1) {
            covered += __shfl_xor_sync(WARP_FULL, covered, s);
        }
        return 2.0f * hx - covered;
    }

    // What a strip is against a list of cones: a cone that covers all of it (dark), else the number of lines its cones leave on it and of the cones that are on it.
    struct WarpPart {
        bool dark;
        int lines, touching;
    };

    __device__ inline WarpPart warp_part_state(const SkyCone* cones, const unsigned short* list, int count, float cx, float cy, float hx, float hy, int lane) {
        WarpPart r{false, 0, 0};
        for (int base = 0; base < count; base += 32) {
            const int c = base + lane;
            int kept = 0;
            bool dark = false, on = false;
            if (c < count) {
                const ConeAgainst a = strip_cone_against(cones[list != nullptr ? list[c] : c], cx, cy, hx, hy);
                on = !a.off;
                dark = on && a.kept == 0;
                kept = on ? a.kept : 0;
            }
            if (__any_sync(WARP_FULL, dark)) {
                r.dark = true;
                return r;
            }
            r.lines += kept;
            r.touching += on ? 1 : 0;
        }
        for (int s = 16; s > 0; s >>= 1) {
            r.lines += __shfl_xor_sync(WARP_FULL, r.lines, s);
            r.touching += __shfl_xor_sync(WARP_FULL, r.touching, s);
        }
        return r;
    }

    // The cones that are on the strip, as indices into the job's cones (the order kept), written to out; the count is warp_part_state's `touching`.
    __device__ inline void warp_part_list(const SkyCone* cones, const unsigned short* list, int count, float cx, float cy, float hx, float hy, int lane, unsigned short* out) {
        int at = 0;
        for (int base = 0; base < count; base += 32) {
            const int c = base + lane;
            const int id = c < count ? (list != nullptr ? list[c] : c) : 0;
            const bool on = c < count && !strip_cone_against(cones[id], cx, cy, hx, hy).off;
            const unsigned m = __ballot_sync(WARP_FULL, on);
            if (on) {
                out[at + __popc(m & ((1u << lane) - 1u))] = static_cast<unsigned short>(id);
            }
            at += __popc(m);
        }
    }

    // The strip (centre cx, cy, half sizes hx, hy) against the cones (cones[list[c]] for c below count, or cones[c] where list is null): its open area in *area (kind STRIP_OPEN: the whole rectangle, STRIP_DARK: 0,
    // STRIP_CUT: found from the lines), or WARP_BIGGER when it does not fit the room. All lanes call; all get the same answer.
    template <class R>
    __device__ inline int warp_strip_area(R& w, const SkyCone* cones, const unsigned short* list, int count, float cx, float cy, float hx, float hy, int lane, int* kind,
                                          float* area, int* lines_out, int* breaks_out) {
        constexpr float SLACK = 1.0e-5f;
        int lines = 0, kept_cones = 0;
        bool over = false;
        for (int base = 0; base < count; base += 32) {
            const int c = base + lane;
            ConeAgainst against{true, {true, true, true, true}, 0};
            bool dark = false;
            if (c < count) {
                against = strip_cone_against(cones[list != nullptr ? list[c] : c], cx, cy, hx, hy);
                dark = !against.off && against.kept == 0;
            }
            if (__any_sync(WARP_FULL, dark)) {
                *kind = STRIP_DARK;
                *area = 0.0f;
                return WARP_AREA;
            }
            const int mine = against.off ? 0 : against.kept;
            int scan = mine, cscan = mine > 0 ? 1 : 0;
            for (int s = 1; s < 32; s <<= 1) {
                const int up = __shfl_up_sync(WARP_FULL, scan, s), cup = __shfl_up_sync(WARP_FULL, cscan, s);
                if (lane >= s) {
                    scan += up;
                    cscan += cup;
                }
            }
            const int at = lines + scan - mine, cat = kept_cones + cscan - (mine > 0 ? 1 : 0);
            if (mine > 0) {
                if (at + mine <= R::LINES && cat < R::LINES) {
                    w.first[cat] = static_cast<typename R::Index>(at);
                    int n = at;
                    for (int side = 0; side < 4; ++side) {
                        if (against.hold[side]) {
                            continue;
                        }
                        strip_line(cones[list != nullptr ? list[c] : c].p[side], cx, cy, &w.kind[n], &w.a[n], &w.b[n]);
                        w.cone[n] = static_cast<typename R::Index>(cat);
                        ++n;
                    }
                } else {
                    over = true;
                }
            }
            lines += __shfl_sync(WARP_FULL, scan, 31);
            kept_cones += __shfl_sync(WARP_FULL, cscan, 31);
        }
        over = __any_sync(WARP_FULL, over) || lines > R::LINES || kept_cones > R::LINES;
        *lines_out = lines;
        *breaks_out = 0;
        if (lines == 0) {
            *kind = STRIP_OPEN;
            *area = 4.0f * hx * hy;
            return WARP_AREA;
        }
        *kind = STRIP_CUT;
        if (over) {
            return WARP_BIGGER;
        }
        if (lane == 0) {
            w.first[kept_cones] = static_cast<typename R::Index>(lines);
        }
        __syncwarp();

        // The break heights: a line of kind 2 starts or ends where it is zero; a line meets the strip's left or right; two lines cross; only the points on the
        // edge of the cone each line belongs to count. A round takes 32 lines, a step of it one thing for each.
#ifdef BCU_WALK_COUNTERS
        const long long t_pairs = clock64();
#endif
        const float gap = STRIP_BREAK_GAP * hy, pad = 2.0f * hy + 1.0f;
        int heights = 0;
        bool fits = true;
        for (int r = 0; r < lines && fits; r += 32) {
            const int i = r + lane;
            const bool in = i < lines;
            const bool plain = in && w.kind[i] != 2 && w.a[i] != 0.0f;
            {
                float y = 0.0f;
                bool v = in && w.kind[i] == 2 && w.a[i] != 0.0f;
                if (v) {
                    y = -w.b[i] / w.a[i];
                    v = y > -hy && y < hy;
                }
                fits = warp_offer(w, &heights, v, y, gap, pad, lane);
            }
            for (int side = 0; side < 2 && fits; ++side) {
                const float x = side == 0 ? -hx : hx;
                float y = 0.0f;
                bool v = plain;
                if (v) {
                    y = (x - w.b[i]) / w.a[i];
                    v = y > -hy && y < hy && warp_on_edge(w, i, -1, x, y, SLACK);
                }
                fits = warp_offer(w, &heights, v, y, gap, pad, lane);
            }
            const int steps = lines - 1 - r;
            for (int t = 0; t < steps && fits; ++t) {
                const int j = i + 1 + t;
                float y = 0.0f;
                bool v = in && w.kind[i] != 2 && j < lines && w.kind[j] != 2;
                if (v) {
                    v = w.a[i] != w.a[j];
                }
                if (v) {
                    y = (w.b[j] - w.b[i]) / (w.a[i] - w.a[j]);
                    v = y > -hy && y < hy;
                }
                if (v) {
                    const float x = w.a[i] * y + w.b[i];
                    v = fabsf(x) <= hx + SLACK && warp_on_edge(w, i, j, x, y, SLACK) && warp_on_edge(w, j, i, x, y, SLACK);
                }
                fits = warp_offer(w, &heights, v, y, gap, pad, lane);
            }
        }
        if (!fits) {
            return WARP_BIGGER_HEIGHTS;
        }
        heights = warp_compact(w, heights, gap, pad, lane);
        *breaks_out = heights;
#ifdef BCU_WALK_COUNTERS
        const long long t_segments = clock64();
        if (lane == 0 && lines > 128) {
            walk_add(WC_WARP_PAIR_CYCLES, t_segments - t_pairs);
        }
#endif

        if constexpr (R::LINES > 32) {
            for (int k = lane; k < kept_cones; k += 32) {
                w.order[k] = static_cast<typename R::Index>(k);
            }
            __syncwarp();
        }

        // Each stretch between two heights that are farther apart than `gap`: the open length at its middle times its height.
        float sum = 0.0f, previous = -hy;
        for (int k = 0; k <= heights; ++k) {
            const float h = k < heights ? w.brk[k] : hy;
            if (k < heights && h - previous < gap) {
                continue;
            }
            sum += (h - previous) * warp_open_length(w, kept_cones, hx, 0.5f * (previous + h), lane);
            previous = h;
        }
#ifdef BCU_WALK_COUNTERS
        if (lane == 0 && lines > 128) {
            walk_add(WC_WARP_SEGMENT_CYCLES, clock64() - t_segments);
            walk_add(WC_WARP_BIG_STRIPS, 1);
            walk_add(WC_WARP_BIG_SEGMENTS, heights + 1);
        }
#endif
        *area = sum;
        return WARP_AREA;
    }

}  // namespace bcu
