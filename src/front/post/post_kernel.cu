// The field parts on the device from the walks: build_field.cpp's build_part after its walks (the lines' outcome
// tables and their effect, the columns' errors, the fine content, the hand-on lists, the beams' two passes and their
// statistics, ray_share.cpp's grid_side, PieceGrid::cell, SubCells::of and direction_quarter, raw_estimate, beam_stat
// and table_effect), every cell of a run at once: one thread a line, an exit, an in-entry, a piece or a key, each
// written in the host's operations in the host's order, the sums over many threads added atomically (in no fixed
// order). The literals keep their type, as in walk_device.cuh; the arc tangent of the direction maps is evaluated in
// double precision and rounded (walk_device.cuh's exception).
#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>

#include <cmath>
#include <cstdint>

#include "post_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;
        constexpr Real PI_REAL = 3.14159265358979323846f;
        // ray_share.hpp's CHI_SQUARE_MIN_EXPECTED, SIGNIFICANT_SDS, SUB_CELLS.
        constexpr Real CHI_SQUARE_MIN_EXPECTED = 5.0f;
        constexpr Real SIGNIFICANT_SDS = 2.0f;
        constexpr int SUB_CELLS = 16;
        // unified/ray_share.hpp's HandOn.
        constexpr int HAND_ON_BOUND = 1, HAND_ON_NONE = 0;

        __device__ __forceinline__ Real real_max(Real a, Real b) {
            return a < b ? b : a;
        }
        __device__ __forceinline__ Real largest(V3 c) {
            return real_max(real_max(c.x, c.y), c.z);
        }
        __device__ __forceinline__ Real real_atan2(Real y, Real x) {
            return atan2f(y, x);
        }

        // core/squares.hpp's disc_to_square.
        __device__ V2 disc_to_square(V2 d) {
            const Real r = sqrtf(d.x * d.x + d.y * d.y);
            if (r == 0.0f) {
                return {0.5f, 0.5f};
            }
            Real phi = real_atan2(d.y, d.x);
            if (phi < -PI_REAL / 4.0f) {
                phi += 2.0f * PI_REAL;
            }
            Real a, b;
            if (phi < PI_REAL / 4.0f) {
                a = r;
                b = phi * a / (PI_REAL / 4.0f);
            } else if (phi < 3.0f * PI_REAL / 4.0f) {
                b = r;
                a = -(phi - PI_REAL / 2.0f) * b / (PI_REAL / 4.0f);
            } else if (phi < 5.0f * PI_REAL / 4.0f) {
                a = -r;
                b = (phi - PI_REAL) * a / (PI_REAL / 4.0f);
            } else {
                b = -r;
                a = -(phi - 3.0f * PI_REAL / 2.0f) * b / (PI_REAL / 4.0f);
            }
            return {Real(0.5f * (a + 1.0f)), Real(0.5f * (b + 1.0f))};
        }

        // The quarter (du + 2 dv) of the entry's direction square (square `square` of K x K) holding w, the face's
        // frame (t1, t2) (SubCells::direction_quarter).
        __device__ int direction_quarter(const Face& face, int K, int square, V3 w) {
            const V2 s = disc_to_square({w.x * face.t1.x + w.y * face.t1.y + w.z * face.t1.z,
                                         w.x * face.t2.x + w.y * face.t2.y + w.z * face.t2.z});
            const int du = s.x * K - static_cast<Real>(square % K) >= 0.5f ? 1 : 0;
            const int dv = s.y * K - static_cast<Real>(square / K) >= 0.5f ? 1 : 0;
            return du + 2 * dv;
        }

        // The cell of a piece's grid of `side` cells a side (its cuts: side - 1 in s, then in t) holding st
        // (PieceGrid::cell: the cuts at most the coordinate counted, as std::upper_bound).
        __device__ int grid_cell(const Real* cuts, int side, V2 st) {
            int si = 0, ti = 0;
            while (si < side - 1 && !(st.x < cuts[si])) {
                ++si;
            }
            while (ti < side - 1 && !(st.y < cuts[side - 1 + ti])) {
                ++ti;
            }
            return si + side * ti;
        }

        // ray_share.cpp's grid_side.
        __device__ int grid_side(Real lines, int rows_per_cell) {
            const Real per_side =
                sqrtf(real_max(Real(0.0f), lines) / (CHI_SQUARE_MIN_EXPECTED * static_cast<Real>(rows_per_cell)));
            const int side = static_cast<int>(floorf(per_side));
            return side < 2 ? 2 : side;
        }

        // unified/ray_share.hpp's hand_on_factor.
        __device__ Real hand_on_factor(int setting, Real t2) {
            if (setting == HAND_ON_BOUND) {
                return 1.0f;
            }
            if (setting == HAND_ON_NONE) {
                return 0.0f;
            }
            const Real q = t2 / (t2 + 0.5f);
            const Real b = 1.0f - q * sqrtf(q);
            return b * b;
        }

        // The largest i in [0, n) with at(i) <= v (at ascending, at(0) <= v).
        template <class F> __device__ int last_at_most(int n, long long v, F at) {
            int lo = 0, hi = n;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (static_cast<long long>(at(mid)) <= v ? lo : hi) = mid;
            }
            return lo;
        }

        // The exit at place i of the exits by in-entry.
        __device__ __forceinline__ const Exit& exit_at(const Post& p, long long i) {
            return p.made[p.order[i]];
        }

        __device__ __forceinline__ Real mean_weight(const Exit& x) {
            return (x.weight.x + x.weight.y + x.weight.z) / 3.0f;
        }

        // ray_share.cpp's raw_estimate.
        struct Raw {
            Real n_eff, spread, sd;
            __device__ bool carries() const { return n_eff > 0.0f && spread > SIGNIFICANT_SDS * sd; }
        };
        __device__ Raw raw_estimate(const Real* bins, const Real* measure, int cells, Real sum, Real square) {
            Raw out{0.0f, 0.0f, 0.0f};
            if (!(sum > 0.0f) || !(square > 0.0f)) {
                return out;
            }
            out.n_eff = sum * sum / square;
            Real chi = 0.0f;
            int m = 0;
            for (int s = 0; s < cells; ++s) {
                if (!(measure[s] > 0.0f)) {
                    continue;
                }
                const Real d = bins[s] / sum - measure[s];
                chi += d * d / measure[s];
                ++m;
            }
            out.spread = chi - static_cast<Real>(m - 1) / out.n_eff;
            out.sd = sqrtf(2.0f * static_cast<Real>(m - 1)) / out.n_eff;
            return out;
        }

        // The run's cell of an own beam's key.
        __device__ int cell_of_own(const Post& p, int key) {
            return last_at_most(p.cell_count, key, [&](int c) { return p.post_cells[c].own_first; });
        }

        __global__ void count_exits(Post p, int* counts) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e < p.entries) {
                counts[e] = p.ledgers[e].exits;
            } else if (e == p.entries) {
                counts[e] = 0;
            }
        }

        // Each exit to its place.
        __global__ void place_exits(Post p) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= p.made_room || static_cast<unsigned long long>(k) >= *p.made_count) {
                return;
            }
            const Exit x = p.made[k];
            p.order[p.exit_start[x.entry] + x.seq] = static_cast<int>(k);
        }

        // A line: its outcome (its heaviest exit) into its piece's table by its start cell and direction quarter,
        // and the fine content it met.
        __global__ void line_outcomes(Post p) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= p.line_room || i >= p.line_start[p.entries]) {
                return;
            }
            const int e = last_at_most(p.entries + 1, i, [&](int k) { return p.line_start[k]; });
            const int c = p.cell_of_entry[e];
            const Cell& cell = p.cells[c];
            const PostCell& pc = p.post_cells[c];
            const PostPiece& piece = p.pieces[p.in_piece[e]];
            const StartLine& line = p.lines[i];
            const bool first = i == p.line_start[e];
            const int x0 = p.exit_start[e];
            const int first_exit = first ? 0 : p.exits_after[i - 1], end_exit = p.exits_after[i];
            int outcome = 0;
            Real heaviest = 0.0f;
            for (int x = first_exit; x < end_exit; ++x) {
                const Exit& ex = exit_at(p, x0 + x);
                const Real w = largest(ex.weight);
                if (outcome == 0 || w > heaviest) {
                    heaviest = w;
                    outcome = ex.field_law ? 2 + ex.face : 1;
                }
            }
            const int row = 4 * grid_cell(p.start_cuts + piece.start_cut, piece.start_side, line.st) +
                            direction_quarter(cell.faces[piece.face], cell.K, p.in_square[e], line.direction);
            atomicAdd(&p.tables[piece.table_first + row * pc.classes + outcome], Real(1.0f));
            const bool crossed = p.passes_after[i] > (first ? 0 : p.passes_after[i - 1]);
            const bool met = p.blocks_after[i] > (first ? 0 : p.blocks_after[i - 1]);
            unsigned int* f = p.fine + 4 * static_cast<long long>(p.in_piece[e]);
            atomicAdd(f, 1u);
            if (crossed) {
                atomicAdd(f + 1, 1u);
            }
            if (met) {
                atomicAdd(f + 2, 1u);
            }
            if (crossed || met) {
                atomicAdd(f + 3, 1u);
            }
        }

        // The hand-on of an exit: its weight x the hand-on factor of its flight over its out-entry's piece.
        __device__ Real carried(const Post& p, const Exit& x, int out_first) {
            const Real area = p.pieces[p.out_piece[out_first + x.out]].area;
            const Real t2 = x.reach * x.reach / area;
            const Real value = (x.weight.x + x.weight.y + x.weight.z) / 3.0f * hand_on_factor(p.hand_on, t2);
            return value;
        }

        // The out-entry after `last` with the least number among an in-entry's field-law exits, or -1.
        __device__ int next_out(const Post& p, int x0, int x1, int last) {
            int best = -1;
            for (int x = x0; x < x1; ++x) {
                const Exit& ex = exit_at(p, x);
                if (ex.field_law && ex.out > last && (best < 0 || ex.out < best)) {
                    best = ex.out;
                }
            }
            return best;
        }

        // An in-entry: its column's error (from its lines' landed light) and the length of its hand-on list.
        __global__ void entry_sums(Post p, int* hands) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e == p.entries) {
                hands[e] = 0;
            }
            if (e >= p.entries) {
                return;
            }
            Real sxx[3] = {0, 0, 0}, sxs[3] = {0, 0, 0}, sss = 0.0f;
            V3 sx{0, 0, 0}, before{0, 0, 0};
            for (int i = p.line_start[e]; i < p.line_start[e + 1]; ++i) {
                const Real each = p.lines[i].weight;
                const V3 landed = p.landed_after[i];
                const Real x[3] = {landed.x - before.x, landed.y - before.y, landed.z - before.z};
                before = landed;
                for (int ch = 0; ch < 3; ++ch) {
                    sxx[ch] += x[ch] * x[ch];
                    sxs[ch] += x[ch] * each;
                }
                sss += each * each;
                sx = {sx.x + x[0], sx.y + x[1], sx.z + x[2]};
            }
            Real se[3];
            const Real sxc[3] = {sx.x, sx.y, sx.z};
            for (int ch = 0; ch < 3; ++ch) {
                const Real y = sxc[ch];
                const Real v = sxx[ch] - 2.0f * y * sxs[ch] + y * y * sss;
                se[ch] = sqrtf(real_max(Real(0.0f), v));
            }
            p.entry[e].column_se = {se[0], se[1], se[2]};
            int n = 0;
            const int x0 = p.exit_start[e], x1 = p.exit_start[e + 1];
            for (int out = next_out(p, x0, x1, -1); out >= 0; out = next_out(p, x0, x1, out)) {
                ++n;
            }
            p.entry[e].hands = n;
            hands[e] = n;
        }

        // An in-entry's hand-on list: its field-law exits' out-entries in order, each with the sum of their hand-on
        // in the exits' order.
        __global__ void entry_hands(Post p) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e >= p.entries) {
                return;
            }
            const int out_first = p.post_cells[p.cell_of_entry[e]].out_first;
            const int x0 = p.exit_start[e], x1 = p.exit_start[e + 1];
            int at = p.hand_start[e];
            for (int out = next_out(p, x0, x1, -1); out >= 0; out = next_out(p, x0, x1, out)) {
                Real sum = 0.0f;
                for (int x = x0; x < x1; ++x) {
                    const Exit& ex = exit_at(p, x);
                    if (ex.field_law && ex.out == out) {
                        sum += carried(p, ex, out_first);
                    }
                }
                p.hand_out[at] = out;
                p.hand_value[at] = sum;
                ++at;
            }
        }

        // A piece: its table's effect (table_effect with lines) and its fine content, given to its in-entries.
        __global__ void piece_tables(Post p) {
            const int q = blockIdx.x * blockDim.x + threadIdx.x;
            if (q >= p.piece_count) {
                return;
            }
            const PostPiece& piece = p.pieces[q];
            const Cell& cell = p.cells[piece.cell];
            const int classes = p.post_cells[piece.cell].classes;
            const int rows_count = 4 * piece.start_side * piece.start_side;
            const Real* table = p.tables + piece.table_first;
            Real column[MAX_CLASSES];
            for (int k = 0; k < classes; ++k) {
                column[k] = 0.0f;
            }
            Real total = 0.0f;
            for (int s = 0; s < rows_count; ++s) {
                for (int k = 0; k < classes; ++k) {
                    const Real n = table[s * classes + k];
                    column[k] += n;
                    total += n;
                }
            }
            Real spread = 0.0f, noise = 0.0f;
            if (total > 0.0f && !(total < 2.0f)) {
                Real phi = 0.0f;
                int rows = 0, columns = 0;
                for (int s = 0; s < rows_count; ++s) {
                    Real row = 0.0f;
                    for (int k = 0; k < classes; ++k) {
                        row += table[s * classes + k];
                    }
                    rows += row > 0.0f ? 1 : 0;
                    for (int k = 0; k < classes; ++k) {
                        const Real rc = row * column[k];
                        if (!(rc > 0.0f)) {
                            continue;
                        }
                        const Real d = table[s * classes + k] - rc / total;
                        phi += d * d / rc;
                    }
                }
                for (int k = 0; k < classes; ++k) {
                    columns += column[k] > 0.0f ? 1 : 0;
                }
                const Real dof = static_cast<Real>((rows - 1) * (columns - 1));
                phi -= dof / (total - 1.0f);
                noise = sqrtf(2.0f * dof) / total;
                spread = phi;
            }
            const unsigned int* f = p.fine + 4 * static_cast<long long>(q);
            const long pool_lines = f[0], pool_crossed = f[1], pool_met = f[2], pool_fine = f[3];
            const Real fine_share = pool_crossed > 0 && pool_met > 0 && pool_lines > 0
                                        ? static_cast<Real>(pool_fine) / static_cast<Real>(pool_lines)
                                        : 0.0f;
            const Real fine_noise =
                pool_lines > 0 ? sqrtf(fine_share * (1.0f - fine_share) / static_cast<Real>(pool_lines)) : 0.0f;
            const Real holes = pool_lines > 0 ? static_cast<Real>(pool_crossed) / static_cast<Real>(pool_lines) : 0.0f;
            for (int k = 0; k < cell.K * cell.K; ++k) {
                EntryProduct& out = p.entry[piece.in_first + k];
                out.spread = spread;
                out.spread_noise = noise;
                out.fine = fine_share;
                out.fine_noise = fine_noise;
                out.holes = holes;
                out.side = piece.start_side;
            }
        }

        // The key of an exit's pooled beam (out piece, in-face), run-wide.
        __device__ int pooled_key(const Post& p, const Exit& x, int c) {
            const PostCell& pc = p.post_cells[c];
            const int piece = p.out_piece[pc.out_first + x.out];
            const int f = p.pieces[p.in_piece[x.entry]].face;
            return pc.pooled_first + (piece - pc.piece_first) * pc.slots + f;
        }

        // Pass 1: the field-law exits' weights into their pooled beam's sum and square.
        __global__ void pass_one(Post p) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= p.exit_start[p.entries]) {
                return;
            }
            const Exit& x = exit_at(p, k);
            if (!x.field_law) {
                return;
            }
            const int c = p.cell_of_entry[x.entry];
            const int key = pooled_key(p, x, c);
            const Real w = mean_weight(x);
            atomicAdd(&p.pooled_sum[key], w);
            atomicAdd(&p.pooled_square[key], w * w);
            const PostCell& pc = p.post_cells[c];
            p.own_has[pc.own_first + x.out * pc.slots + p.pieces[p.in_piece[x.entry]].face] = 1;
        }

        __global__ void pooled_sides(Post p) {
            const int key = blockIdx.x * blockDim.x + threadIdx.x;
            if (key >= p.pooled_count) {
                return;
            }
            const Real sum = p.pooled_sum[key], square = p.pooled_square[key];
            p.side[key] = square > 0.0f ? grid_side(sum * sum / square, 1) : 0;
        }

        // Pass 2: the field-law exits into their own beam's sub-cells and their pooled beam's grid cells.
        __global__ void pass_two(Post p) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= p.exit_start[p.entries] || *p.outgrown) {
                return;
            }
            const Exit& x = exit_at(p, k);
            if (!x.field_law) {
                return;
            }
            const int c = p.cell_of_entry[x.entry];
            const PostCell& pc = p.post_cells[c];
            const Cell& cell = p.cells[c];
            const int f = p.pieces[p.in_piece[x.entry]].face;
            const int out = pc.out_first + x.out;
            const PostPiece& piece = p.pieces[p.out_piece[out]];
            const Real w = mean_weight(x);
            // SubCells::of: the position quarter by the piece's medians and the direction quarter.
            const int pu = x.st.x >= piece.median.x ? 1 : 0, pv = x.st.y >= piece.median.y ? 1 : 0;
            const int sub =
                pu + 2 * pv + 4 * direction_quarter(cell.faces[piece.face], cell.K, p.out_square[out], x.direction);
            const int own = pc.own_first + x.out * pc.slots + f;
            Real* sums = p.own + OWN_SUMS * static_cast<long long>(p.own_slot[own]);
            atomicAdd(&sums[sub], w);
            atomicAdd(&sums[SUB_CELLS], w);
            atomicAdd(&sums[SUB_CELLS + 1], w * w);
            const int key = pooled_key(p, x, c);
            const int side = p.side[key];
            if (side < 1) {
                return;
            }
            atomicAdd(&p.bins[p.bin_first[key] + grid_cell(p.cuts + p.cut_first[key], side, x.st)], w);
            atomicAdd(&p.bin_sum[key], w);
            atomicAdd(&p.bin_square[key], w * w);
        }

        // A beam (out-entry, in-face) with lines: beam_stat of its own sums and its pooled beam's.
        __global__ void beam_stats(Post p) {
            const int key = blockIdx.x * blockDim.x + threadIdx.x;
            if (key >= p.own_count || *p.outgrown) {
                return;
            }
            ProductBeam out{0.0f, 0.0f};
            int out_side = 0;
            if (p.own_has[key]) {
                const int c = cell_of_own(p, key);
                const PostCell& pc = p.post_cells[c];
                const int local = key - pc.own_first;
                const int o = local / pc.slots, f = local % pc.slots;
                const int piece = p.out_piece[pc.out_first + o];
                const int pkey = pc.pooled_first + (piece - pc.piece_first) * pc.slots + f;
                const Real* own = p.own + OWN_SUMS * static_cast<long long>(p.own_slot[key]);
                Real measure[SUB_CELLS];
                for (int s = 0; s < SUB_CELLS; ++s) {
                    measure[s] = 0.25f * p.pieces[piece].quarter[s % 4];
                }
                Real positions[4] = {0, 0, 0, 0}, folded[4] = {0, 0, 0, 0};
                for (int s = 0; s < SUB_CELLS; ++s) {
                    positions[s % 4] += measure[s];
                    folded[s % 4] += own[s];
                }
                const Real sum = own[SUB_CELLS], square = own[SUB_CELLS + 1];
                const Raw entry = raw_estimate(own, measure, SUB_CELLS, sum, square);
                const Raw quarters = raw_estimate(folded, positions, 4, sum, square);
                const int side = p.side[pkey];
                const Raw grid = side < 1 ? Raw{0.0f, 0.0f, 0.0f}
                                          : raw_estimate(p.bins + p.bin_first[pkey], p.measure + p.bin_first[pkey],
                                                         side * side, p.bin_sum[pkey], p.bin_square[pkey]);
                out.n_eff = entry.n_eff;
                const Real position = grid.carries() ? grid.spread : 0.0f;
                const Real direction = entry.carries() ? real_max(Real(0.0f), entry.spread - quarters.spread) : 0.0f;
                const Real whole = entry.carries() ? entry.spread : Real(0.0f);
                const Real both = position + direction;
                out.spread = both < whole ? whole : both;
                out_side = side;
            }
            p.product.beam[key] = out;
            p.product.beam_side[key] = out_side;
        }

        // An exit as the host holds it.
        __global__ void product_exits(Post p) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= p.exit_start[p.entries]) {
                return;
            }
            const Exit& x = exit_at(p, k);
            p.product.exits[k] = {x.out, x.face, x.st, x.direction, x.weight, x.start, x.key, x.field_law != 0};
        }

        // An in-entry's ledgers and products as the host holds them, and its counts into its cell's totals.
        __global__ void product_entries(Post p) {
            const int e = blockIdx.x * blockDim.x + threadIdx.x;
            if (e >= p.entries) {
                return;
            }
            const Ledger& L = p.ledgers[e];
            const EntryProduct& q = p.entry[e];
            const Product& d = p.product;
            const int rays = p.line_start[e + 1] - p.line_start[e];
            d.absorbed[e] = L.absorbed;
            d.cut[e] = L.cut;
            d.lost[e] = L.lost;
            d.unresolved[e] = L.unresolved;
            d.column_se[e] = q.column_se;
            d.rays[e] = rays;
            d.answers[e] = L.answers;
            d.spread[e] = q.spread;
            d.spread_noise[e] = q.spread_noise;
            d.fine[e] = q.fine;
            d.fine_noise[e] = q.fine_noise;
            d.holes[e] = q.holes;
            d.side[e] = q.side;
            unsigned long long* totals = d.totals + CELL_TOTALS * static_cast<long long>(p.cell_of_entry[e]);
            atomicAdd(totals, static_cast<unsigned long long>(rays));
            atomicAdd(totals + 1, static_cast<unsigned long long>(L.answers));
            atomicAdd(totals + 2, static_cast<unsigned long long>(L.events));
            atomicAdd(totals + 3, static_cast<unsigned long long>(L.draws));
        }

        unsigned int blocks_of(long long n) {
            return static_cast<unsigned int>((n + THREADS - 1) / THREADS);
        }

    }  // namespace

    std::size_t post_scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                      count + 1);
        return (bytes + 255) / 256 * 256 + (static_cast<std::size_t>(count) + 1) * sizeof(int);
    }

    namespace {

        // The in-entries' counts (in the scratch past the scan's room) to `start`, exclusively summed.
        template <class Fill>
        void scan_into(const Post& p, int* start, void* scratch, std::size_t scratch_bytes, cudaStream_t s, Fill fill) {
            const std::size_t counts_bytes = (static_cast<std::size_t>(p.entries) + 1) * sizeof(int);
            int* counts = reinterpret_cast<int*>(static_cast<char*>(scratch) + scratch_bytes - counts_bytes);
            std::size_t temp = scratch_bytes - counts_bytes;
            fill(counts);
            cub::DeviceScan::ExclusiveSum(scratch, temp, counts, start, p.entries + 1, s);
        }

    }  // namespace

    void post_sort(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        scan_into(post, post.exit_start, scratch, scratch_bytes, s,
                  [&](int* counts) { count_exits<<<blocks_of(post.entries + 1), THREADS, 0, s>>>(post, counts); });
        if (post.made_room > 0) {
            place_exits<<<blocks_of(post.made_room), THREADS, 0, s>>>(post);
        }
    }

    void post_before_grids(const Post& post, void* scratch, std::size_t scratch_bytes, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.line_room > 0) {
            line_outcomes<<<blocks_of(post.line_room), THREADS, 0, s>>>(post);
        }
        scan_into(post, post.hand_start, scratch, scratch_bytes, s,
                  [&](int* counts) { entry_sums<<<blocks_of(post.entries + 1), THREADS, 0, s>>>(post, counts); });
        if (post.piece_count > 0) {
            piece_tables<<<blocks_of(post.piece_count), THREADS, 0, s>>>(post);
        }
        if (post.made_room > 0) {
            pass_one<<<blocks_of(post.made_room), THREADS, 0, s>>>(post);
        }
        if (post.pooled_count > 0) {
            pooled_sides<<<blocks_of(post.pooled_count), THREADS, 0, s>>>(post);
        }
        std::size_t temp = scratch_bytes;
        cub::DeviceScan::ExclusiveSum(scratch, temp, post.own_has, post.own_slot, post.own_count + 1, s);
    }

    void post_after_grids(const Post& post, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        if (post.entries > 0) {
            entry_hands<<<blocks_of(post.entries), THREADS, 0, s>>>(post);
        }
        if (post.made_room > 0) {
            pass_two<<<blocks_of(post.made_room), THREADS, 0, s>>>(post);
        }
        if (post.own_count > 0) {
            beam_stats<<<blocks_of(post.own_count), THREADS, 0, s>>>(post);
        }
        if (post.made_room > 0) {
            product_exits<<<blocks_of(post.made_room), THREADS, 0, s>>>(post);
        }
        if (post.entries > 0) {
            product_entries<<<blocks_of(post.entries), THREADS, 0, s>>>(post);
        }
    }

}  // namespace bolt::device_walk
