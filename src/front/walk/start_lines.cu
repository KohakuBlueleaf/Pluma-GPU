// The starting lines on the device: their plans (build_field.cpp's piece_strata), then build_field.cpp's entry_lines,
// stratum_point, triangle_map and squares.hpp's face_square_direction, one thread an in-entry, each operation as the
// host writes it and in its order (no fused multiply-adds: --fmad=false; a double constant's product rounded to a Real
// where the host's is), but the cosine and sine, the device's own (real_trig.cuh), which differ from the host's by
// rounding.
#include "start_lines.hpp"

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>

#include "../device_memory.hpp"

#include "real_trig.cuh"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;
        // build_field.cpp's purposes of the jitter's numbers.
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;
        constexpr Real PI_REAL = 3.14159265358979323846f;

        __device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }

        __device__ __forceinline__ Real keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event,
                                                      std::uint64_t purpose) {
            std::uint64_t h = mix64(stream);
            h = mix64(h ^ sample);
            h = mix64(h ^ event);
            h = mix64(h ^ purpose);
            constexpr int bits = 24;
            static_assert(sizeof(Real) == 4, "the device draws in single precision");
            constexpr Real scale = Real(1) / static_cast<Real>(std::uint64_t(1) << bits);
            return static_cast<Real>(h >> (64 - bits)) * scale;
        }

        __device__ __forceinline__ V2 add(V2 a, V2 b) {
            return {a.x + b.x, a.y + b.y};
        }
        __device__ __forceinline__ V2 sub(V2 a, V2 b) {
            return {a.x - b.x, a.y - b.y};
        }
        __device__ __forceinline__ V2 mul(Real s, V2 a) {
            return {s * a.x, s * a.y};
        }
        __device__ __forceinline__ V3 add(V3 a, V3 b) {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }
        __device__ __forceinline__ V3 mul(Real s, V3 a) {
            return {s * a.x, s * a.y, s * a.z};
        }

        // squares.hpp: square_to_disc and face_square_direction (into the cell).
        __device__ V2 square_to_disc(V2 s) {
            const Real a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
            if (a == 0.0f && b == 0.0f) {
                return {0.0f, 0.0f};
            }
            Real r, phi;
            if (fabsf(a) > fabsf(b)) {
                r = a;
                phi = (PI_REAL / 4.0f) * (b / a);
            } else {
                r = b;
                phi = PI_REAL / 2.0f - (PI_REAL / 4.0f) * (a / b);
            }
            return {r * real_cos(phi), r * real_sin(phi)};
        }

        __device__ V3 square_direction_in(const LineFace& f, V2 s) {
            const V2 d = square_to_disc(s);
            const Real q = 1.0f - d.x * d.x - d.y * d.y;
            const Real z = sqrtf(q < Real(0.0f) ? Real(0.0f) : q);
            return add(add(mul(d.x, f.t1), mul(d.y, f.t2)), mul(-z, f.m));
        }

        // build_field.cpp: triangle_map and stratum_point.
        __device__ V2 triangle_map(V2 a, V2 b, V2 c, Real u, Real v) {
            const Real su = sqrtf(u);
            return add(add(mul(static_cast<Real>(1.0f - su), a), mul(static_cast<Real>(su * (1.0f - v)), b)),
                       mul(su * v, c));
        }

        __device__ V2 stratum_point(const LineStratum& t, const LineFan* fan, int fan_count, std::uint64_t stream,
                                    std::uint64_t ray) {
            const Real ju = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U);
            const Real jv = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V);
            if (t.k > 0) {
                return triangle_map(t.a, t.b, t.c, (t.x + ju) / t.k, (t.y + jv) / t.k);
            }
            const LineFan& last = fan[fan_count - 1];
            const Real total = last.before + last.area;
            const Real at = (t.s + ju) * (total / t.of);
            int i = 0;
            while (i + 1 < fan_count && at >= fan[i + 1].before) {
                ++i;
            }
            const LineFan& f = fan[i];
            const Real r = (at - f.before) / f.area;
            const Real above = Real(0.0f) < r ? r : Real(0.0f);
            const Real fraction = above < Real(1.0f) ? above : Real(1.0f);
            const V2 far = add(f.b, mul(fraction, sub(f.c, f.b)));
            return add(f.a, mul(sqrtf(jv), sub(far, f.a)));
        }

        __global__ void draw_lines(LineDraw d) {
            const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (t >= d.threads) {
                return;
            }
            int lo = 0, hi = d.piece_count;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                if (d.pieces[mid].thread_first <= t) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const LinePiece& pc = d.pieces[lo];
            const int k = t - pc.thread_first;
            const int K = pc.K, l_d = d.l_d;
            const std::uint64_t stream = mix64(pc.base ^ static_cast<std::uint64_t>(k));
            const LineFace& face = d.faces[pc.line_face];
            const LineFan* fan = d.fan + pc.fan_first;
            StartLine* out = d.lines + d.line_start[pc.in_first + k];
            std::uint64_t ray = 0;
            for (int i = 0; i < pc.strata_count; ++i) {
                const LineStratum wp = d.strata[pc.strata_first + i];
                for (int b = 0; b < l_d; ++b) {
                    for (int a = 0; a < l_d; ++a, ++ray) {
                        const V2 s{(k % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) / l_d) / K,
                                   (k / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) / l_d) / K};
                        StartLine line;
                        line.face = pc.face;
                        line.st = stratum_point(wp, fan, pc.fan_count, stream, ray);
                        line.origin = add(add(face.origin, mul(line.st.x, face.eu)), mul(line.st.y, face.ev));
                        line.direction = square_direction_in(face, s);
                        line.weight = wp.each;
                        line.key = mix64(stream ^ ray);
                        *out++ = line;
                    }
                }
            }
        }

        // build_field.cpp: the key of a piece's rays (piece_stream).
        constexpr std::uint64_t FIELD_STREAM = 2ULL << 60;

        // A piece's plan (piece_strata and entry_lines' weights), each operation as the host writes it and in its
        // order: counted (`fill` false: the counts only) or written from the starts given.
        __device__ void plan_piece(const LinePlan& d, int i, bool fill) {
            const PlanPiece& pp = d.pieces[i];
            const Cell& cell = d.cells[pp.cell];
            const Face& g = cell.faces[pp.face];
            const LineFace& lf = d.faces[pp.line_face];
            const EntryPiece& pc = cell.entry_pieces[pp.piece];
            // grid_cell_area and FaceGeometry::scale.
            const Real scale = sqrtf(lf.eu.x * lf.eu.x + lf.eu.y * lf.eu.y + lf.eu.z * lf.eu.z) *
                               sqrtf(lf.ev.x * lf.ev.x + lf.ev.y * lf.ev.y + lf.ev.z * lf.ev.z);
            const Real area_cell =
                (g.hi.x - g.lo.x) / static_cast<Real>(g.nu) * ((g.hi.y - g.lo.y) / static_cast<Real>(g.nv)) * scale;
            const int fan_at = fill ? d.fan_first[i] : 0;
            int fans = 0;
            Real total = 0.0f, first_area = 0.0f, second_area = 0.0f;
            for (int q = pc.polygon_first; q < pc.polygon_first + pc.polygon_count; ++q) {
                const int v0 = cell.polygon_start[q], v1 = cell.polygon_start[q + 1];
                for (int v = v0 + 1; v + 1 < v1; ++v) {
                    const V2 a = cell.vertices[v0], b = cell.vertices[v], c = cell.vertices[v + 1];
                    const V2 u = sub(b, a), w = sub(c, a);
                    const Real cr = u.x * w.y - u.y * w.x;
                    const Real area_t = Real(0.5f) * fabsf(cr) * scale;
                    if (area_t == Real(0.0f)) {
                        continue;
                    }
                    if (fill && d.totals->over == 0) {
                        d.fan[fan_at + fans] = {a, b, c, total, area_t};
                    }
                    first_area = fans == 0 ? area_t : first_area;
                    second_area = fans == 1 ? area_t : second_area;
                    ++fans;
                    total += area_t;
                }
            }
            const bool halves = fans == 2 && fabsf(first_area - second_area) <= d.sliver * total;
            int k0 = 0, k1 = 0, n = 0;
            if (halves) {
                k0 = max(1, static_cast<int>(lroundf(static_cast<Real>(d.l_p) * sqrtf(first_area / area_cell))));
                k1 = max(1, static_cast<int>(lroundf(static_cast<Real>(d.l_p) * sqrtf(second_area / area_cell))));
                n = k0 * k0 + k1 * k1;
            } else if (fans > 0) {
                const int k =
                    max(1, static_cast<int>(lroundf(static_cast<Real>(d.l_p) * sqrtf(total / (2.0f * area_cell)))));
                n = 2 * k * k;
            }
            const int lines = n * d.l_d * d.l_d;
            if (!fill) {
                d.strata_first[i] = n;
                d.fan_first[i] = fans;
                for (int k = 0; k < pp.K * pp.K; ++k) {
                    d.line_start[pp.in_first + k] = lines;
                }
                return;
            }
            const int at = d.strata_first[i];
            n = d.totals->over != 0 ? 0 : n;
            LinePiece& out = d.line_pieces[i];
            std::uint64_t h = mix64(FIELD_STREAM ^ d.stream);
            h = mix64(h ^ static_cast<std::uint64_t>(pp.face));
            h = mix64(h ^ static_cast<std::uint64_t>(pp.iu));
            h = mix64(h ^ static_cast<std::uint64_t>(pp.iv));
            out.base = mix64(h ^ static_cast<std::uint64_t>(pp.rank));
            out.K = pp.K;
            out.face = pp.face;
            out.line_face = pp.line_face;
            out.in_first = pp.in_first;
            out.strata_first = at;
            out.strata_count = n;
            out.fan_first = fan_at;
            out.fan_count = fans;
            out.thread_first = pp.thread_first;
            if (n == 0) {
                return;
            }
            // The weight of a line as entry_lines makes it: the strata's weights summed in their order.
            const Real ld = static_cast<Real>(d.l_d);
            if (halves) {
                const LineFan f0 = d.fan[fan_at], f1 = d.fan[fan_at + 1];
                const Real w0 = f0.area / (static_cast<Real>(k0) * static_cast<Real>(k0));
                const Real w1 = f1.area / (static_cast<Real>(k1) * static_cast<Real>(k1));
                Real sum = 0.0f;
                for (int s = 0; s < k0 * k0; ++s) {
                    sum += w0;
                }
                for (int s = 0; s < k1 * k1; ++s) {
                    sum += w1;
                }
                int o = at;
                for (int t = 0; t < 2; ++t) {
                    const LineFan& f = t == 0 ? f0 : f1;
                    const int k = t == 0 ? k0 : k1;
                    const Real each = (t == 0 ? w0 : w1) / (sum * ld * ld);
                    for (int y = 0; y < k; ++y) {
                        for (int x = 0; x < k; ++x) {
                            d.strata[o++] = {f.a, f.b, f.c, x, y, k, each, 0, 0};
                        }
                    }
                }
                return;
            }
            const Real w = total / static_cast<Real>(n);
            Real sum = 0.0f;
            for (int s = 0; s < n; ++s) {
                sum += w;
            }
            const Real each = w / (sum * ld * ld);
            for (int s = 0; s < n; ++s) {
                d.strata[at + s] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, 0, 0, 0, each, s, n};
            }
        }

        __global__ void plan_counts(LinePlan d) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < d.piece_count) {
                plan_piece(d, i, false);
            }
        }

        // The totals, and whether one is past its room (or past an int).
        __global__ void plan_totals(LinePlan d) {
            const int strata = d.strata_first[d.piece_count], fan = d.fan_first[d.piece_count],
                      lines = d.line_start[d.entries];
            const bool over = strata < 0 || fan < 0 || lines < 0 || strata > d.strata_room || fan > d.fan_room ||
                              lines > d.lines_room;
            *d.totals = {strata, fan, lines, over ? 1 : 0};
        }

        // Past a room: no in-entry has a line.
        __global__ void plan_over(LinePlan d) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e <= d.entries && d.totals->over != 0) {
                d.line_start[e] = 0;
            }
        }

        __global__ void plan_fill(LinePlan d) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < d.piece_count) {
                plan_piece(d, i, true);
            }
        }

    }  // namespace

    std::size_t most_strata(int l_p) {
        const Real side = static_cast<Real>(l_p) * std::sqrt(Real(0.5f));
        const std::size_t k = static_cast<std::size_t>(std::max(1L, std::lround(side)));
        return 2 * k * k;
    }

    std::size_t plan_scratch_bytes(int pieces, int entries) {
        std::size_t bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), std::max(pieces, entries) + 1),
              "the plans' sums");
        return bytes;
    }

    void plan_start_lines(const LinePlan& d, void* scratch, std::size_t bytes, cudaStream_t stream) {
        const int blocks = (d.piece_count + THREADS - 1) / THREADS;
        if (d.piece_count > 0) {
            plan_counts<<<blocks, THREADS, 0, stream>>>(d);
        }
        // Each made running sums from 0, the count past the end none: its sum the total.
        const auto sum = [&](int* counts, int n) {
            check(cudaMemsetAsync(counts + n, 0, sizeof(int), stream), "cudaMemset");
            std::size_t held = bytes;
            check(cub::DeviceScan::ExclusiveSum(scratch, held, counts, n + 1, stream), "the plans' sums");
        };
        sum(d.strata_first, d.piece_count);
        sum(d.fan_first, d.piece_count);
        sum(d.line_start, d.entries);
        plan_totals<<<1, 1, 0, stream>>>(d);
        plan_over<<<(d.entries + THREADS) / THREADS, THREADS, 0, stream>>>(d);
        if (d.piece_count > 0) {
            plan_fill<<<blocks, THREADS, 0, stream>>>(d);
        }
        check(cudaGetLastError(), "the starting lines' plans");
    }

    void draw_start_lines(const LineDraw& d, cudaStream_t stream) {
        if (d.threads > 0) {
            draw_lines<<<(d.threads + THREADS - 1) / THREADS, THREADS, 0, stream>>>(d);
        }
    }

}  // namespace bolt::device_walk
