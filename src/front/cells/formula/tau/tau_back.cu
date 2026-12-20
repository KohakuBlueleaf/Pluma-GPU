// The back end of tau (see tau_back.hpp). Reduction of the records by key with
// the sort of CUB (the terms of one key in the order the walk wrote them), the
// slot graph, the balance exactly as the host iterates it (formula_tau.cpp 1779
// to 1936: every sweep is a few launches over all the nodes of all the cells
// still going, each cell stopping at the host's sweep), the hand-out (1937 to
// 2085).
#include <cub/cub.cuh>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "bolt/frontend/formula/formula_constants.hpp"
#include "frontend/formula/formula_exp_log.hpp"
#include "tau_back.hpp"
#include "tau_buffer.hpp"
#include "tau_finite.hpp"
#include "tau_math.cuh"

namespace bolt::tau {

    namespace {

        using bolt::formula_constants::BALANCE_FIRST_CHECK;
        constexpr float NEGF = -INFINITY;

        // A scratch block for the calls of CUB, kept between them.
        struct Temp {
            DeviceBuf<char> buf;
            void* get(std::size_t bytes) {
                if (buf.size() < bytes) {
                    buf.allocate(bytes);
                }
                return buf.get();
            }
        };

        template <class F> void with_temp(Temp& t, F&& call) {
            std::size_t bytes = 0;
            call(nullptr, bytes);
            void* p = t.get(bytes);
            call(p, bytes);
        }

        // ------------------------------------------------------------------------------------------------------------
        // the reduction of the records

        __global__ void k_tri_keys(const TauTriple* t, std::uint64_t* key, std::uint32_t* idx, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t[i].source)) << 32) |
                         static_cast<std::uint32_t>(t[i].destination);
                idx[i] = static_cast<std::uint32_t>(i);
            }
        }
        __global__ void k_heads(const std::uint64_t* key, int* flag, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                flag[i] = (i == 0 || key[i] != key[i - 1]) ? 1 : 0;
            }
        }
        __global__ void k_seg_first(const int* flag, const int* scan, int* first, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n && flag[i]) {
                first[scan[i]] = static_cast<int>(i);
            }
        }
        // G: one thread a key, the terms in the order of the sorted records (the walk's
        // order within a key).
        __global__ void k_tri_sum(const TauTriple* t, const std::uint32_t* idx, const std::uint64_t* key,
                                  const int* first, int nseg, long long n, int* g_src, int* g_dest, float* g_w,
                                  float* g_mom) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const int begin = first[s], end = s + 1 < nseg ? first[s + 1] : static_cast<int>(n);
            float w = 0.0f, m[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = begin; i < end; ++i) {
                const TauTriple& r = t[idx[i]];
                w += r.weight;
                for (int q = 0; q < MOMENTS; ++q) {
                    m[q] += r.mom[q];
                }
            }
            g_src[s] = static_cast<int>(key[begin] >> 32);
            g_dest[s] = static_cast<int>(key[begin] & 0xffffffffu);
            g_w[s] = w;
            for (int q = 0; q < MOMENTS; ++q) {
                g_mom[static_cast<std::size_t>(s) * MOMENTS + q] = m[q];
            }
        }

        __global__ void k_sink_keys(const TauSink* t, std::uint32_t* key, std::uint32_t* idx, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = static_cast<std::uint32_t>(t[i].source);
                idx[i] = static_cast<std::uint32_t>(i);
            }
        }
        __global__ void k_sink_heads(const std::uint32_t* key, int* flag, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                flag[i] = (i == 0 || key[i] != key[i - 1]) ? 1 : 0;
            }
        }
        __global__ void k_sink_sum(const TauSink* t, const std::uint32_t* idx, const std::uint32_t* key,
                                   const int* first, int nseg, long long n, float* sink, float* sink_mom) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const int begin = first[s], end = s + 1 < nseg ? first[s + 1] : static_cast<int>(n);
            float w = 0.0f, m[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = begin; i < end; ++i) {
                const TauSink& r = t[idx[i]];
                w += r.weight;
                for (int q = 0; q < MOMENTS; ++q) {
                    m[q] += r.mom[q];
                }
            }
            const int node = static_cast<int>(key[begin]);
            sink[node] = w;
            for (int q = 0; q < MOMENTS; ++q) {
                sink_mom[static_cast<std::size_t>(node) * MOMENTS + q] = m[q];
            }
        }

        __global__ void k_arr_keys(const TauArrivalRec* t, std::uint32_t* key, std::uint32_t* idx, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = static_cast<std::uint32_t>(t[i].a);
                idx[i] = static_cast<std::uint32_t>(i);
            }
        }
        __global__ void k_arr_sum(const TauArrivalRec* t, const std::uint32_t* idx, const std::uint32_t* key,
                                  const int* first, int nseg, long long n, float* arrived, float* arrived_x,
                                  float* arrived_z, float* albedo, float* reached, int* x_ops, int* z_ops, float* rays,
                                  int* x_nt, int* z_nt, float* allow) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const int begin = first[s], end = s + 1 < nseg ? first[s + 1] : static_cast<int>(n);
            if (key[begin] == 0xffffffffu) {
                return; // an arrival the host's event_at refused: not booked
            }
            float w = 0.0f, wx = 0.0f, wz = 0.0f, al[3] = {0.0f, 0.0f, 0.0f}, reach = 0.0f, ry[3] = {0.0f, 0.0f, 0.0f},
                  al_max = 0.0f;
            int xo = 0, zo = 0, xn = 0, zn = 0;
            for (int i = begin; i < end; ++i) {
                const TauArrivalRec& r = t[idx[i]];
                w += r.w;
                if (r.phase == 0) {
                    reach += r.w;
                }
                if (r.flags & ARRIVAL_FROM_ENTRY) {
                    wx += r.w;
                    xo += 1;
                } else {
                    wz += r.w;
                    zo += 1;
                }
                for (int q = 0; q < 3; ++q) {
                    al[q] += r.albedo[q];
                    ry[q] += r.rays[q];
                }
                xn += r.x_num_terms;
                zn += r.z_num_terms;
                al_max = al_max < r.allowance ? r.allowance : al_max;
            }
            const int a = static_cast<int>(key[begin]);
            x_nt[a] = xn;
            z_nt[a] = zn;
            allow[a] = al_max;
            for (int q = 0; q < 3; ++q) {
                rays[static_cast<std::size_t>(a) * 3 + q] = ry[q];
            }
            arrived[a] = w;
            arrived_x[a] = wx;
            arrived_z[a] = wz;
            reached[a] = reach;
            x_ops[a] = xo;
            z_ops[a] = zo;
            for (int q = 0; q < 3; ++q) {
                albedo[static_cast<std::size_t>(a) * 3 + q] = al[q];
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // the slot graph

        __global__ void k_slot_start(const int* g_src, int nseg, int nodes, int* start) {
            const int node = blockIdx.x * blockDim.x + threadIdx.x;
            if (node > nodes) {
                return;
            }
            int lo = 0, hi = nseg; // the first slot whose source is >= node
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (g_src[mid] >= node) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            start[node] = lo;
        }
        __global__ void k_to(const int* g_src, const int* g_dest, const int* node_cell, const TauCellDesc* desc,
                             const int* dest_node, int nseg, int* to, std::uint64_t* key2, std::uint32_t* idx2) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const int node = g_src[s];
            const TauCellDesc& cd = desc[node_cell[node]];
            const int t = dest_node[cd.dest_base + g_dest[s]];
            to[s] = t;
            key2[s] =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(node)) << 32) | static_cast<std::uint32_t>(t);
            idx2[s] = static_cast<std::uint32_t>(s);
        }
        __global__ void k_rev(const int* g_src, const int* to, const std::uint64_t* sorted,
                              const std::uint32_t* sorted_idx, int nseg, int* rev) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const std::uint64_t want = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(to[s])) << 32) |
                                       static_cast<std::uint32_t>(g_src[s]);
            int lo = 0, hi = nseg;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sorted[mid] >= want) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            rev[s] = (lo < nseg && sorted[lo] == want) ? static_cast<int>(sorted_idx[lo]) : -1;
        }

        // ------------------------------------------------------------------------------------------------------------
        // the balance

        struct BalanceIn {
            int nodes, cells;
            const int* start;
            const int* to;
            const int* rev;
            const float* exact;
            const int* node_cell;
            float* log_j;
            float* log_s;
            float* log_e;
            float* log_r;
            char* active;
            float* u;
        };

        // The slots of a row are read UNROLL at a time into registers before they are used (the loads of a row are
        // independent of each other; one at a time, a row waits one memory latency a slot), the arithmetic and its
        // order unchanged: the maximum, then the sum in slot order.
        constexpr int ROW_UNROLL = 8;
        __device__ inline float log_row(const float* lj, const float* ls, const int* start, int s) {
            const int first = start[s], last = start[s + 1];
            float m = ls[s];
            int slot = first;
            for (; slot + ROW_UNROLL <= last; slot += ROW_UNROLL) {
                float v[ROW_UNROLL];
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    v[k] = lj[slot + k];
                }
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    m = m < v[k] ? v[k] : m;
                }
            }
            for (; slot < last; ++slot) {
                m = m < lj[slot] ? lj[slot] : m;
            }
            if (!(m > NEGF)) {
                return NEGF;
            }
            float sum = ls[s] > NEGF ? exp_log::exp_f(ls[s] - m) : 0.0f;
            slot = first;
            for (; slot + ROW_UNROLL <= last; slot += ROW_UNROLL) {
                float v[ROW_UNROLL];
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    v[k] = lj[slot + k];
                }
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    if (v[k] > NEGF) {
                        sum += exp_log::exp_f(v[k] - m);
                    }
                }
            }
            for (; slot < last; ++slot) {
                if (lj[slot] > NEGF) {
                    sum += exp_log::exp_f(lj[slot] - m);
                }
            }
            return m + exp_log::log_f(sum);
        }

        __global__ void k_init_balance(const float* g_w, const int* rev, const float* sink, const float* exact,
                                       const int* start, int nseg, int nodes, float* raw, float* log_j, float* log_j0,
                                       float* log_s, float* log_e) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < nseg) {
                raw[i] = g_w[i];
                const int back = rev[i];
                const float w = back >= 0 ? 0.5f * (g_w[i] + g_w[back]) : g_w[i];
                const float lj = w > 0.0f ? exp_log::log_f(w) : NEGF;
                log_j[i] = lj;
                log_j0[i] = lj;
            }
            if (i < nodes) {
                log_e[i] = exact[i] > 0.0f ? exp_log::log_f(exact[i]) : NEGF;
                log_s[i] = sink[i] > 0.0f ? exp_log::log_f(sink[i]) : NEGF;
            }
        }
        __global__ void k_init_rows(BalanceIn B, float* d_node, int* nf_node) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= B.nodes) {
                return;
            }
            const float lr = log_row(B.log_j, B.log_s, B.start, s);
            B.log_r[s] = lr;
            const char act = (B.exact[s] > 0.0f && lr > NEGF) ? 1 : 0;
            B.active[s] = act;
            float d = 0.0f;
            int nf = 0;
            if (act) {
                d = fabsf(exp_log::expm1_f(lr - B.log_e[s]));
                if (!isfinite(d)) {
                    nf = 1;
                    d = 0.0f;
                }
            }
            d_node[s] = d;
            nf_node[s] = nf;
        }

        struct CellState {
            int going, apply, need_keep, stop, sweeps, kept_last, note, limit, bad, nonfinite, comp_first, comp_count,
                nkeep;
            float worst, worst_before, moved, previous_loss, measure_active, top, kept_loss, solve_stop;
        };

        // The sweep, as functions of a node or of a cell: the multi-kernel path (the large cells) and the block's own
        // loop (the small cells) call the same ones, so that they do the same arithmetic.

        // S1 of a node: u from the present rows, its move, a row that is not finite.
        __device__ inline void bal_u(const BalanceIn& B, bool going, int s, float* moved, int* bad) {
            B.u[s] = 0.0f;
            *moved = 0.0f;
            *bad = 0;
            if (!going || !B.active[s]) {
                return;
            }
            const float v = 0.5f * (B.log_e[s] - B.log_r[s]);
            if (!isfinite(v)) {
                *bad = 1;
            } else {
                B.u[s] = v;
                *moved = fabsf(exp_log::expm1_f(v));
            }
        }
        // S3 of a cell: the cell whose rows left the finite range stops; the others apply the sweep.
        __device__ inline void bal_apply(CellState& x, float cell_moved, int cell_bad) {
            x.apply = 0;
            x.need_keep = 0;
            if (!x.going) {
                return;
            }
            x.moved = cell_moved > 0.0f ? cell_moved : 0.0f;
            x.bad = cell_bad;
            if (x.bad > 0) {
                x.stop = 3;
                x.note = 1;
                x.going = 0;
                return;
            }
            x.apply = 1;
        }
        // S4 of a node: the factors and the edges.
        __device__ inline void bal_update(const BalanceIn& B, int s) {
            const float us = B.u[s];
            B.log_s[s] += us;
            const int first = B.start[s], last = B.start[s + 1];
            int slot = first;
            for (; slot + ROW_UNROLL <= last; slot += ROW_UNROLL) {
                float uo[ROW_UNROLL], lj[ROW_UNROLL];
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    uo[k] = B.u[B.to[slot + k]];
                    lj[k] = B.log_j[slot + k];
                }
#pragma unroll
                for (int k = 0; k < ROW_UNROLL; ++k) {
                    B.log_j[slot + k] = lj[k] + (us + uo[k]);
                }
            }
            for (; slot < last; ++slot) {
                B.log_j[slot] += us + B.u[B.to[slot]];
            }
        }
        // S5 of a node: the row again.
        __device__ inline void bal_rows(const BalanceIn& B, bool apply, int s, float* d, int* nf) {
            *d = 0.0f;
            *nf = 0;
            if (!apply || !B.active[s]) {
                return;
            }
            const float lr = log_row(B.log_j, B.log_s, B.start, s);
            B.log_r[s] = lr;
            const float v = fabsf(exp_log::expm1_f(lr - B.log_e[s]));
            if (!isfinite(v)) {
                *nf = 1;
            } else {
                *d = v;
            }
        }
        // S7 of a cell: the host's tests after a sweep, in its order.
        __device__ inline void bal_decide(CellState& x, float cell_top, int cell_nf) {
            if (!x.apply) {
                return;
            }
            x.sweeps += 1;
            x.kept_last = 0;
            x.worst = cell_nf > 0 ? NAN : (cell_top > 0.0f ? cell_top : 0.0f);
            const float tol = static_cast<float>(bolt::formula_constants::BALANCE_TOLERANCE);
            if (!isfinite(x.worst)) {
                x.stop = 3;
                x.going = 0;
                return;
            }
            if (x.worst <= tol) {
                x.going = 0;
                return;
            }
            if (x.moved <= x.solve_stop) {
                x.stop = 1;
                x.going = 0;
                return;
            }
            if (x.sweeps >= BALANCE_FIRST_CHECK && (x.sweeps & (x.sweeps - 1)) == 0) {
                x.need_keep = 1;
            }
            if (x.sweeps >= x.limit) {
                x.going = 0;
            }
        }

        // THE KEEP, as functions of a node, a component or a cell (the whole-array kernels, the large cells' kernels
        // and the block's own loop call the same ones).

        // The loss of a node at the present candidate (loss_pass), for the cells that keep.
        __device__ inline void bal_node_loss(const BalanceIn& B, bool keeping, const float* lj, float* node_l, int s) {
            node_l[s] = 0.0f;
            if (!B.active[s] || !keeping) {
                return;
            }
            float l = 0.0f;
            for (int slot = B.start[s]; slot < B.start[s + 1]; ++slot) {
                if (!(lj[slot] > NEGF)) {
                    continue;
                }
                const int t = B.to[slot];
                const int back = B.rev[slot];
                const float dab = B.exact[s] * exp_log::exp_f(lj[slot] - B.log_r[s]);
                const float dba = back >= 0 && B.active[t] && lj[back] > NEGF
                                      ? B.exact[t] * exp_log::exp_f(lj[back] - B.log_r[t])
                                      : 0.0f;
                l += dab - (dab < dba ? dab : dba);
            }
            node_l[s] = l;
        }
        // A component: the sum over its members in ascending node order (the host's order).
        __device__ inline void bal_comp_sum(int c, const int* comp_first, const int* comp_node, const float* node_l,
                                            float* cand) {
            float sum = 0.0f;
            for (int k = comp_first[c]; k < comp_first[c + 1]; ++k) {
                sum += node_l[comp_node[k]];
            }
            cand[c] = sum;
        }
        // (rec_sweep, rec_val: by component, `kmax` slots, the losses the host's `keep` offers, in order; sweep -1
        // where unused)
        __device__ inline void bal_comp_keep(int c, const CellState& x, const float* cand, float* best_loss,
                                             int* best_at, int* improved, int* rec_sweep, float* rec_val, int kmax) {
            improved[c] = 0;
            if (x.need_keep && x.nkeep < kmax) {
                rec_sweep[c * kmax + x.nkeep] = x.sweeps;
                rec_val[c * kmax + x.nkeep] = cand[c];
            }
            if (x.need_keep && cand[c] < best_loss[c]) {
                best_loss[c] = cand[c];
                best_at[c] = x.sweeps;
                improved[c] = 1;
            }
        }
        __device__ inline void bal_copy_best(const BalanceIn& B, const int* comp_of, const int* improved, float* best_j,
                                             float* best_s, int s) {
            if (!B.active[s]) {
                return;
            }
            if (improved[comp_of[s]]) {
                best_s[s] = B.log_s[s];
                for (int slot = B.start[s]; slot < B.start[s + 1]; ++slot) {
                    best_j[slot] = B.log_j[slot];
                }
            }
        }
        // A cell, after the keep: the tests that follow it in the host's loop.
        __device__ inline void bal_keep_decide(CellState& x, const float* best_loss, int comp_first, int comp_count) {
            if (!x.need_keep) {
                return;
            }
            x.nkeep += 1;
            x.kept_last = 1;
            float kept = 0.0f;
            for (int k = 0; k < comp_count; ++k) {
                kept += best_loss[comp_first + k];
            }
            x.kept_loss = kept;
            if (!(x.worst < x.worst_before)) {
                x.stop = 3;
                x.going = 0;
                return;
            }
            if (x.sweeps > BALANCE_FIRST_CHECK &&
                x.previous_loss - kept <=
                    static_cast<float>(bolt::formula_constants::BALANCE_GAIN) * x.measure_active) {
                x.stop = 2;
                x.going = 0;
                return;
            }
            x.previous_loss = kept;
        }

        __global__ void k_node_loss(BalanceIn B, const CellState* cs, const float* lj, float* node_l, bool force) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s < B.nodes) {
                bal_node_loss(B, force || cs[B.node_cell[s]].need_keep, lj, node_l, s);
            }
        }
        __global__ void k_comp_sum(int comps, const int* comp_first, const int* comp_node, const int* comp_cell,
                                   const CellState* cs, const float* node_l, float* cand, bool force) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c < comps && (force || cs[comp_cell[c]].need_keep)) { // (only the cells at a checkpoint keep)
                bal_comp_sum(c, comp_first, comp_node, node_l, cand);
            }
        }
        __global__ void k_comp_init(int comps, const float* cand, float* best_loss, int* best_at, int* improved,
                                    int* rec_sweep, float* rec_val, int kmax) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c < comps) {
                best_loss[c] = cand[c];
                best_at[c] = 0;
                improved[c] = 0;
                rec_sweep[c * kmax] = 0;
                rec_val[c * kmax] = cand[c];
            }
        }
        __global__ void k_comp_keep(int comps, const int* comp_cell, const CellState* cs, const float* cand,
                                    float* best_loss, int* best_at, int* improved, int* rec_sweep, float* rec_val,
                                    int kmax) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c < comps) {
                bal_comp_keep(c, cs[comp_cell[c]], cand, best_loss, best_at, improved, rec_sweep, rec_val, kmax);
            }
        }
        __global__ void k_copy_best(BalanceIn B, const int* comp_of, const int* improved, float* best_j,
                                    float* best_s) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s < B.nodes) {
                bal_copy_best(B, comp_of, improved, best_j, best_s, s);
            }
        }
        __global__ void k_keep_decide(CellState* cs, int cells, const float* best_loss, const int* cell_comp_first,
                                      const int* cell_comp_count) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c < cells) {
                bal_keep_decide(cs[c], best_loss, cell_comp_first[c], cell_comp_count[c]);
            }
        }
        // The end of the loop, a thread a cell: the limit's stop, and the cells that
        // still have to keep their last candidate.
        __global__ void k_final_flags(CellState* cs, int cells) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= cells) {
                return;
            }
            CellState& x = cs[c];
            const float tol = static_cast<float>(bolt::formula_constants::BALANCE_TOLERANCE);
            if (x.stop == 0 && x.worst > tol && x.sweeps >= x.limit) {
                x.stop = 4;
            }
            x.need_keep = (!x.kept_last && isfinite(x.worst)) ? 1 : 0;
        }

        // ------------------------------------------------------------------------------------------------------------
        // THE CELLS THAT FIT A BLOCK run their sweeps inside it: one launch, no host, the stop and the keeps decided in
        // the block; the maxima and sums of the cell are the block's (exact: a maximum and sums of integers), every sum
        // that feeds a decision (a row, a component) is made by one thread in the order of the host.

        struct KeepIn {
            const int *comp_first, *comp_node, *comp_cell, *comp_of;
            float *node_l, *cand, *best_loss, *best_j, *best_s, *rec_val;
            int *best_at, *improved, *rec_sweep;
            int kmax;
        };

        __device__ inline float block_max(float v, float* shared) {
            for (int o = 16; o > 0; o >>= 1) {
                const float w = __shfl_xor_sync(0xffffffffu, v, o);
                v = v < w ? w : v;
            }
            const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            __syncthreads();
            if (lane == 0) {
                shared[warp] = v;
            }
            __syncthreads();
            float r = shared[0];
            for (int w = 1; w < (blockDim.x >> 5); ++w) {
                r = r < shared[w] ? shared[w] : r;
            }
            return r;
        }
        __device__ inline int block_sum(int v, int* shared) {
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            __syncthreads();
            if (lane == 0) {
                shared[warp] = v;
            }
            __syncthreads();
            int r = 0;
            for (int w = 0; w < (blockDim.x >> 5); ++w) {
                r += shared[w];
            }
            return r;
        }

        constexpr int CELL_BLOCK = 512;
        __global__ void __launch_bounds__(CELL_BLOCK)
            k_cell_block(BalanceIn B, CellState* cs, const int* cell_list, const int* cell_begin, const int* cell_end,
                         KeepIn K, const int* cell_comp_first, const int* cell_comp_count) {
            __shared__ float sh_f[32];
            __shared__ int sh_i[32];
            const int c = cell_list[blockIdx.x];
            CellState& x = cs[c];
            const int begin = cell_begin[c], end = cell_end[c];
            for (int guard = 0; guard <= x.limit + 1; ++guard) {
                __syncthreads();
                if (!x.going) {
                    break;
                }
                // S1
                float moved = 0.0f;
                int bad = 0;
                for (int s = begin + threadIdx.x; s < end; s += blockDim.x) {
                    float mv;
                    int bd;
                    bal_u(B, true, s, &mv, &bd);
                    moved = moved < mv ? mv : moved;
                    bad += bd;
                }
                const float cell_moved = block_max(moved, sh_f);
                const int cell_bad = block_sum(bad, sh_i);
                if (threadIdx.x == 0) {
                    bal_apply(x, cell_moved, cell_bad);
                }
                __syncthreads();
                // S4 and S5 (a node's own slots only: the same thread)
                float top = 0.0f;
                int nonfinite = 0;
                const bool apply = x.apply != 0;
                for (int s = begin + threadIdx.x; s < end; s += blockDim.x) {
                    if (apply) {
                        bal_update(B, s);
                    }
                }
                __syncthreads(); // (S5 reads the rows of its own node only, but S4 of a neighbour's slots has finished)
                for (int s = begin + threadIdx.x; s < end; s += blockDim.x) {
                    float d;
                    int nf;
                    bal_rows(B, apply, s, &d, &nf);
                    top = top < d ? d : top;
                    nonfinite += nf;
                }
                const float cell_top = block_max(top, sh_f);
                const int cell_nf = block_sum(nonfinite, sh_i);
                if (threadIdx.x == 0) {
                    bal_decide(x, cell_top, cell_nf);
                }
                __syncthreads();
                if (x.need_keep) {
                    for (int s = begin + threadIdx.x; s < end; s += blockDim.x) {
                        bal_node_loss(B, true, B.log_j, K.node_l, s);
                    }
                    __syncthreads();
                    for (int k = threadIdx.x; k < cell_comp_count[c]; k += blockDim.x) {
                        const int comp = cell_comp_first[c] + k;
                        bal_comp_sum(comp, K.comp_first, K.comp_node, K.node_l, K.cand);
                    }
                    __syncthreads();
                    for (int k = threadIdx.x; k < cell_comp_count[c]; k += blockDim.x) {
                        const int comp = cell_comp_first[c] + k;
                        bal_comp_keep(comp, x, K.cand, K.best_loss, K.best_at, K.improved, K.rec_sweep, K.rec_val,
                                      K.kmax);
                    }
                    __syncthreads();
                    for (int s = begin + threadIdx.x; s < end; s += blockDim.x) {
                        bal_copy_best(B, K.comp_of, K.improved, K.best_j, K.best_s, s);
                    }
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        bal_keep_decide(x, K.best_loss, cell_comp_first[c], cell_comp_count[c]);
                    }
                }
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // THE LARGE CELLS: the sweep as two kernels over the TILES (256 nodes of the list of the large cells' nodes; a
        // tile belongs to one cell, a cell's tiles are consecutive) of the cells that are still going: `active_tile`
        // lists their tiles, `n_active` (in device memory) says how many. A block does its tile and counts itself in at
        // the cell's counter; the last block of a cell makes the cell's own step (S3 after the first kernel, S7 after
        // the second), reading the tiles' partial maxima and sums in order. Nothing is moved when a cell stops: the
        // next list is made without it.

        __device__ inline bool last_tile(int* counter, int tiles_of_cell) {
            __shared__ int last;
            __threadfence();
            if (threadIdx.x == 0) {
                const int seen = atomicAdd(counter, 1);
                last = seen == tiles_of_cell - 1 ? 1 : 0;
                if (last) {
                    *counter = 0;
                }
            }
            __syncthreads();
            return last != 0;
        }

        // S1 (u, the move, a row not finite) of the tile's nodes, and S3 of the cell by its last tile.
        __global__ void k_big_u(BalanceIn B, CellState* cs, const int* big_node, const int* big_cell,
                                const int* tile_i0, const int* tile_i1, const int* tile_cell, const int* active_tile,
                                const int* n_active, const int* cell_tile0, const int* cell_tile1, float* tile_moved,
                                int* tile_bad, int* cell_count) {
            if (blockIdx.x >= *n_active) {
                return;
            }
            __shared__ float sh_f[32];
            __shared__ int sh_i[32];
            const int q = active_tile[blockIdx.x];
            const int i = tile_i0[q] + threadIdx.x;
            float moved = 0.0f;
            int bad = 0;
            if (i < tile_i1[q]) {
                const int s = big_node[i];
                bal_u(B, cs[B.node_cell[s]].going != 0, s, &moved, &bad);
            }
            const float m = block_max(moved, sh_f);
            const int b = block_sum(bad, sh_i);
            if (threadIdx.x == 0) {
                tile_moved[q] = m;
                tile_bad[q] = b;
            }
            const int cell = tile_cell[q];
            if (last_tile(cell_count + cell, cell_tile1[cell] - cell_tile0[cell]) && threadIdx.x == 0) {
                const volatile float* vm = tile_moved;
                const volatile int* vb = tile_bad;
                float mm = 0.0f;
                int bb = 0;
                for (int p = cell_tile0[cell]; p < cell_tile1[cell]; ++p) {
                    mm = mm < vm[p] ? vm[p] : mm;
                    bb += vb[p];
                }
                bal_apply(cs[big_cell[cell]], mm, bb);
            }
        }
        // S4 (the factors and the edges of the tile's nodes) and S5 (their rows again): a node's own thread does both;
        // then S7 of the cell by its last tile.
        __global__ void k_big_sweep(BalanceIn B, CellState* cs, const int* big_node, const int* big_cell,
                                    const int* tile_i0, const int* tile_i1, const int* tile_cell,
                                    const int* active_tile, const int* n_active, const int* cell_tile0,
                                    const int* cell_tile1, float* tile_top, int* tile_nf, int* cell_count) {
            if (blockIdx.x >= *n_active) {
                return;
            }
            __shared__ float sh_f[32];
            __shared__ int sh_i[32];
            const int q = active_tile[blockIdx.x];
            const int i = tile_i0[q] + threadIdx.x;
            float d = 0.0f;
            int nf = 0;
            if (i < tile_i1[q]) {
                const int s = big_node[i];
                const bool apply = cs[B.node_cell[s]].apply != 0;
                if (apply) {
                    bal_update(B, s);
                }
                bal_rows(B, apply, s, &d, &nf);
            }
            const float m = block_max(d, sh_f);
            const int n = block_sum(nf, sh_i);
            if (threadIdx.x == 0) {
                tile_top[q] = m;
                tile_nf[q] = n;
            }
            const int cell = tile_cell[q];
            if (last_tile(cell_count + cell, cell_tile1[cell] - cell_tile0[cell]) && threadIdx.x == 0) {
                const volatile float* vt = tile_top;
                const volatile int* vn = tile_nf;
                float mm = 0.0f;
                int nn = 0;
                for (int p = cell_tile0[cell]; p < cell_tile1[cell]; ++p) {
                    mm = mm < vt[p] ? vt[p] : mm;
                    nn += vn[p];
                }
                bal_decide(cs[big_cell[cell]], mm, nn);
            }
        }
        // The list of the cells still going and of their tiles, made after each graph: a count a cell, a prefix sum
        // (the library's), a write; `off[nbc]` is the number of tiles (the host reads it, and the kernels read it on
        // the device).
        __global__ void k_active_count(const CellState* cs, const int* big_cell, int nbc, const int* cell_tile0,
                                       const int* cell_tile1, int* count) {
            const int b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b < nbc) {
                count[b] = cs[big_cell[b]].going ? cell_tile1[b] - cell_tile0[b] : 0;
            } else if (b == nbc) {
                count[b] = 0;
            }
        }
        __global__ void k_active_write(int nbc, const int* count, const int* off, const int* cell_tile0,
                                       int* active_tile) {
            const int b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b < nbc) {
                for (int i = 0; i < count[b]; ++i) {
                    active_tile[off[b] + i] = cell_tile0[b] + i;
                }
            }
        }

        __global__ void k_big_node_loss(BalanceIn B, const CellState* cs, const int* big_node, int nbig,
                                        const float* lj, float* node_l) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < nbig) {
                const int s = big_node[i];
                bal_node_loss(B, cs[B.node_cell[s]].need_keep != 0, lj, node_l, s);
            }
        }
        __global__ void k_big_copy_best(BalanceIn B, const int* big_node, int nbig, const int* comp_of,
                                        const int* improved, float* best_j, float* best_s) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < nbig) {
                bal_copy_best(B, comp_of, improved, best_j, best_s, big_node[i]);
            }
        }
        __global__ void k_big_comp_sum(int ncb, const int* comp_list, const int* comp_first, const int* comp_node,
                                       const int* comp_cell, const CellState* cs, const float* node_l, float* cand) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < ncb && cs[comp_cell[comp_list[i]]].need_keep) {
                bal_comp_sum(comp_list[i], comp_first, comp_node, node_l, cand);
            }
        }
        __global__ void k_big_comp_keep(int ncb, const int* comp_list, const int* comp_cell, const CellState* cs,
                                        const float* cand, float* best_loss, int* best_at, int* improved,
                                        int* rec_sweep, float* rec_val, int kmax) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < ncb) {
                const int c = comp_list[i];
                bal_comp_keep(c, cs[comp_cell[c]], cand, best_loss, best_at, improved, rec_sweep, rec_val, kmax);
            }
        }
        __global__ void k_big_keep_decide(CellState* cs, const int* big_cell, int nbc, const float* best_loss,
                                          const int* cell_comp_first, const int* cell_comp_count) {
            const int b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b < nbc) {
                const int c = big_cell[b];
                bal_keep_decide(cs[c], best_loss, cell_comp_first[c], cell_comp_count[c]);
            }
        }
        // One int: whether any cell is still going (the host reads it every sixteen sweeps).
        __global__ void k_any_going(const CellState* cs, int cells, int* flag) {
            int any = 0;
            for (int c = threadIdx.x; c < cells; c += blockDim.x) {
                any |= cs[c].going;
            }
            __shared__ int seen;
            if (threadIdx.x == 0) {
                seen = 0;
            }
            __syncthreads();
            if (any) {
                atomicOr(&seen, 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                *flag = seen;
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        // the hand-out

        __global__ void k_final_rows(BalanceIn B, const float* best_j, const float* best_s, float* lr_out) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s < B.nodes) {
                lr_out[s] = B.active[s] ? log_row(best_j, best_s, B.start, s) : NEGF;
            }
        }
        __global__ void k_edge_factors(BalanceIn B, const float* log_j0, const float* best_j, float* lo, float* hi) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= B.nodes) {
                return;
            }
            float l = 1.0f, h = 1.0f;
            for (int slot = B.start[s]; slot < B.start[s + 1]; ++slot) {
                if (log_j0[slot] > NEGF && best_j[slot] > NEGF) {
                    const float f = exp_log::exp_f(best_j[slot] - log_j0[slot]);
                    l = l < f ? l : f;
                    h = h < f ? f : h;
                }
            }
            lo[s] = l;
            hi[s] = h;
        }

        struct HandOut {
            const float* best_j;
            const float* best_s;
            const float* lr;  // log_r of the kept candidate, by node
            const float* raw; // the lines' weights by slot
            const float* g_mom;
            const float* sink;
            const float* sink_mom;
            float* slot_tau;
            float* slot_mom;
            float* node_sink;
            float* node_loss;
            float* node_loss_weight;
            float* node_sink_mom;
            float* node_loss_mom;
            float* node_mean;
        };

        __global__ void k_hand_out(BalanceIn B, HandOut H) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= B.nodes) {
                return;
            }
            const float e = B.exact[s];
            const int first = B.start[s], last = B.start[s + 1];
            for (int q = 0; q < MOMENTS; ++q) {
                H.node_sink_mom[static_cast<std::size_t>(s) * MOMENTS + q] = 0.0f;
                H.node_loss_mom[static_cast<std::size_t>(s) * MOMENTS + q] = 0.0f;
                H.node_mean[static_cast<std::size_t>(s) * MOMENTS + q] = 0.0f;
            }
            H.node_sink[s] = 0.0f;
            H.node_loss[s] = 0.0f;
            H.node_loss_weight[s] = 0.0f;
            if (!(e > 0.0f) || !B.active[s]) {
                for (int slot = first; slot < last; ++slot) {
                    H.slot_tau[slot] = 0.0f;
                    for (int q = 0; q < MOMENTS; ++q) {
                        H.slot_mom[static_cast<std::size_t>(slot) * MOMENTS + q] = 0.0f;
                    }
                }
                if (e > 0.0f) {
                    H.node_loss[s] = 1.0f; // a target and no line at all: the whole measure
                                           // is quadrature loss
                }
                return;
            }
            const float lr = H.lr[s];
            float accepted_total[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                  refused_total[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float loss_weight = 0.0f;
            for (int slot = first; slot < last; ++slot) {
                const int t = B.to[slot];
                const int back = B.rev[slot];
                float h = 0.0f, d = 0.0f;
                if (H.best_j[slot] > NEGF) {
                    d = e * exp_log::exp_f(H.best_j[slot] - lr);
                    const float dba = back >= 0 && B.active[t] && H.best_j[back] > NEGF
                                          ? B.exact[t] * exp_log::exp_f(H.best_j[back] - H.lr[t])
                                          : 0.0f;
                    h = d < dba ? d : dba;
                }
                const float w = H.raw[slot];
                float accepted[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                      refused[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (w > 0.0f) {
                    for (int q = 0; q < MOMENTS; ++q) {
                        const float mq = H.g_mom[static_cast<std::size_t>(slot) * MOMENTS + q];
                        accepted[q] = mq * (h / w);
                        refused[q] = mq * ((d - h) / w);
                    }
                }
                for (int q = 0; q < MOMENTS; ++q) {
                    accepted_total[q] += accepted[q];
                    refused_total[q] += refused[q];
                    H.slot_mom[static_cast<std::size_t>(slot) * MOMENTS + q] = accepted[q];
                }
                loss_weight += d - h;
                H.slot_tau[slot] = h;
            }
            const float h_sink = H.best_s[s] > NEGF ? e * exp_log::exp_f(H.best_s[s] - lr) : 0.0f;
            float sink_moment[MOMENTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (H.sink[s] > 0.0f) {
                for (int q = 0; q < MOMENTS; ++q) {
                    sink_moment[q] = H.sink_mom[static_cast<std::size_t>(s) * MOMENTS + q] * (h_sink / H.sink[s]);
                }
            }
            float mean[MOMENTS];
            for (int q = 0; q < MOMENTS; ++q) {
                mean[q] = (accepted_total[q] + sink_moment[q] + refused_total[q]) / e;
                H.node_mean[static_cast<std::size_t>(s) * MOMENTS + q] = mean[q];
            }
            for (int slot = first; slot < last; ++slot) {
                const float h = H.slot_tau[slot];
                for (int q = 0; q < MOMENTS; ++q) {
                    H.slot_mom[static_cast<std::size_t>(slot) * MOMENTS + q] -= h * mean[q];
                }
                H.slot_tau[slot] = h / e;
            }
            for (int q = 0; q < MOMENTS; ++q) {
                H.node_sink_mom[static_cast<std::size_t>(s) * MOMENTS + q] = sink_moment[q] - h_sink * mean[q];
                H.node_loss_mom[static_cast<std::size_t>(s) * MOMENTS + q] = refused_total[q] - loss_weight * mean[q];
            }
            H.node_sink[s] = h_sink / e;
            H.node_loss[s] = loss_weight / e;
            H.node_loss_weight[s] = loss_weight;
        }

        template <class T> std::vector<T> down(const DeviceBuf<T>& b, std::size_t n) {
            return b.download(0, n);
        }

    } // namespace

    BackOut run_back(const TauHostData& H, WalkRecords* rec, BackKept* kept, bool tables,
                     const std::function<void(long long)>& on_slots) {
        BackOut out;
        const int cells = static_cast<int>(H.desc.size());
        const int nodes = H.n_nodes;
        const int block = 128;
        const auto grid = [&](long long n) { return static_cast<int>((n + block - 1) / block); };
        Temp temp;

        // ---- the static tables on the device
        DeviceBuf<TauCellDesc> d_desc;
        d_desc.upload(H.desc);
        DeviceBuf<int> d_node_cell, d_dest_node;
        d_node_cell.upload(H.node_cell);
        d_dest_node.upload(H.dest_node);
        DeviceBuf<float> d_exact;
        d_exact.upload(H.exact);

        // ---- G: sort and sum the triples
        out.triples_in = rec->n_tri;
        DeviceBuf<int> g_src, g_dest;
        DeviceBuf<float> g_w, g_mom;
        int nseg = 0;
        {
            TauClock clock("sums G: sort the segments' triples by key");
            const long long n = rec->n_tri;
            DeviceBuf<std::uint64_t> key_in(static_cast<std::size_t>(n)), key_out(static_cast<std::size_t>(n));
            DeviceBuf<std::uint32_t> idx_in(static_cast<std::size_t>(n)), idx_out(static_cast<std::size_t>(n));
            k_tri_keys<<<grid(n), block>>>(rec->tri.get(), key_in.get(), idx_in.get(), n);
            if (n > 0) {
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceRadixSort::SortPairs(p, bytes, key_in.get(), key_out.get(), idx_in.get(), idx_out.get(),
                                                    static_cast<int>(n), 0, 64);
                });
            }
            key_in.release();
            idx_in.release();
            clock.stop();
            TauClock clock2("sums G: sum the terms of each key");
            DeviceBuf<int> flag(static_cast<std::size_t>(n)), scan(static_cast<std::size_t>(n)),
                first(static_cast<std::size_t>(n));
            if (n > 0) {
                k_heads<<<grid(n), block>>>(key_out.get(), flag.get(), n);
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceScan::ExclusiveSum(p, bytes, flag.get(), scan.get(), static_cast<int>(n));
                });
                int last_flag = 0, last_scan = 0;
                check(cudaMemcpy(&last_flag, flag.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                check(cudaMemcpy(&last_scan, scan.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                nseg = last_scan + last_flag;
                k_seg_first<<<grid(n), block>>>(flag.get(), scan.get(), first.get(), n);
            }
            g_src.allocate(static_cast<std::size_t>(nseg));
            g_dest.allocate(static_cast<std::size_t>(nseg));
            g_w.allocate(static_cast<std::size_t>(nseg));
            g_mom.allocate(static_cast<std::size_t>(nseg) * MOMENTS);
            if (nseg > 0) {
                k_tri_sum<<<grid(nseg), block>>>(rec->tri.get(), idx_out.get(), key_out.get(), first.get(), nseg, n,
                                                 g_src.get(), g_dest.get(), g_w.get(), g_mom.get());
            }
            clock2.stop();
        }
        rec->tri.release();
        out.triples_reduced = nseg;
        out.slots = nseg;
        if (on_slots) {
            on_slots(nseg);
        }

        // ---- the sink and the arrivals
        DeviceBuf<float> d_sink(static_cast<std::size_t>(nodes)), d_sink_mom(static_cast<std::size_t>(nodes) * MOMENTS);
        d_sink.zero();
        d_sink_mom.zero();
        {
            TauClock clock("sums: sort and sum the sink's records");
            const long long n = rec->n_sink;
            if (n > 0) {
                DeviceBuf<std::uint32_t> key_in(static_cast<std::size_t>(n)), key_out(static_cast<std::size_t>(n)),
                    idx_in(static_cast<std::size_t>(n)), idx_out(static_cast<std::size_t>(n));
                k_sink_keys<<<grid(n), block>>>(rec->sink.get(), key_in.get(), idx_in.get(), n);
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceRadixSort::SortPairs(p, bytes, key_in.get(), key_out.get(), idx_in.get(), idx_out.get(),
                                                    static_cast<int>(n), 0, 32);
                });
                DeviceBuf<int> flag(static_cast<std::size_t>(n)), scan(static_cast<std::size_t>(n)),
                    first(static_cast<std::size_t>(n));
                k_sink_heads<<<grid(n), block>>>(key_out.get(), flag.get(), n);
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceScan::ExclusiveSum(p, bytes, flag.get(), scan.get(), static_cast<int>(n));
                });
                int last_flag = 0, last_scan = 0;
                check(cudaMemcpy(&last_flag, flag.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                check(cudaMemcpy(&last_scan, scan.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                const int ns = last_scan + last_flag;
                k_seg_first<<<grid(n), block>>>(flag.get(), scan.get(), first.get(), n);
                k_sink_sum<<<grid(ns), block>>>(rec->sink.get(), idx_out.get(), key_out.get(), first.get(), ns, n,
                                                d_sink.get(), d_sink_mom.get());
            }
            clock.stop();
        }
        rec->sink.release();
        const int n_arrive = H.n_arrive;
        DeviceBuf<float> d_arrived(static_cast<std::size_t>(n_arrive)), d_arrived_x(static_cast<std::size_t>(n_arrive)),
            d_arrived_z(static_cast<std::size_t>(n_arrive)), d_albedo(static_cast<std::size_t>(n_arrive) * 3),
            d_reached(static_cast<std::size_t>(n_arrive));
        DeviceBuf<int> d_x_ops(static_cast<std::size_t>(n_arrive)), d_z_ops(static_cast<std::size_t>(n_arrive));
        d_arrived.zero();
        d_arrived_x.zero();
        d_arrived_z.zero();
        d_albedo.zero();
        d_reached.zero();
        d_x_ops.zero();
        DeviceBuf<float> d_rays(static_cast<std::size_t>(n_arrive) * 3), d_allow(static_cast<std::size_t>(n_arrive));
        DeviceBuf<int> d_x_nt(static_cast<std::size_t>(n_arrive)), d_z_nt(static_cast<std::size_t>(n_arrive));
        d_rays.zero();
        d_allow.zero();
        d_x_nt.zero();
        d_z_nt.zero();
        d_z_ops.zero();
        {
            TauClock clock("sums: sort and sum the arrivals' records");
            const long long n = rec->n_arr;
            if (n > 0) {
                DeviceBuf<std::uint32_t> key_in(static_cast<std::size_t>(n)), key_out(static_cast<std::size_t>(n)),
                    idx_in(static_cast<std::size_t>(n)), idx_out(static_cast<std::size_t>(n));
                k_arr_keys<<<grid(n), block>>>(rec->arr.get(), key_in.get(), idx_in.get(), n);
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceRadixSort::SortPairs(p, bytes, key_in.get(), key_out.get(), idx_in.get(), idx_out.get(),
                                                    static_cast<int>(n), 0, 32);
                });
                DeviceBuf<int> flag(static_cast<std::size_t>(n)), scan(static_cast<std::size_t>(n)),
                    first(static_cast<std::size_t>(n));
                k_sink_heads<<<grid(n), block>>>(key_out.get(), flag.get(), n);
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceScan::ExclusiveSum(p, bytes, flag.get(), scan.get(), static_cast<int>(n));
                });
                int last_flag = 0, last_scan = 0;
                check(cudaMemcpy(&last_flag, flag.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                check(cudaMemcpy(&last_scan, scan.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "segments");
                const int ns = last_scan + last_flag;
                k_seg_first<<<grid(n), block>>>(flag.get(), scan.get(), first.get(), n);
                k_arr_sum<<<grid(ns), block>>>(rec->arr.get(), idx_out.get(), key_out.get(), first.get(), ns, n,
                                               d_arrived.get(), d_arrived_x.get(), d_arrived_z.get(), d_albedo.get(),
                                               d_reached.get(), d_x_ops.get(), d_z_ops.get(), d_rays.get(),
                                               d_x_nt.get(), d_z_nt.get(), d_allow.get());
            }
            clock.stop();
        }
        rec->arr.release();
        if (tables) {
            out.arrived = down(d_arrived, static_cast<std::size_t>(n_arrive));
            out.arrived_x = down(d_arrived_x, static_cast<std::size_t>(n_arrive));
            out.arrived_z = down(d_arrived_z, static_cast<std::size_t>(n_arrive));
            out.albedo = down(d_albedo, static_cast<std::size_t>(n_arrive) * 3);
            out.reached = down(d_reached, static_cast<std::size_t>(n_arrive));
            out.x_ops = down(d_x_ops, static_cast<std::size_t>(n_arrive));
            out.rays = down(d_rays, static_cast<std::size_t>(n_arrive) * 3);
            out.x_nt = down(d_x_nt, static_cast<std::size_t>(n_arrive));
            out.z_nt = down(d_z_nt, static_cast<std::size_t>(n_arrive));
            out.allowance = down(d_allow, static_cast<std::size_t>(n_arrive));
            out.z_ops = down(d_z_ops, static_cast<std::size_t>(n_arrive));
        }
        if (kept != nullptr) {
            kept->arrived = std::move(d_arrived);
            kept->arrived_x = std::move(d_arrived_x);
            kept->arrived_z = std::move(d_arrived_z);
            kept->albedo = std::move(d_albedo);
            kept->reached = std::move(d_reached);
            kept->rays = std::move(d_rays);
        }
        d_arrived.release();
        d_arrived_x.release();
        d_arrived_z.release();
        d_albedo.release();
        d_reached.release();

        // ---- the slot graph
        DeviceBuf<int> start(static_cast<std::size_t>(nodes) + 1), to(static_cast<std::size_t>(nseg)),
            rev(static_cast<std::size_t>(nseg));
        {
            TauClock clock("slot graph: starts, destinations, reverse slots");
            k_slot_start<<<grid(nodes + 1), block>>>(g_src.get(), nseg, nodes, start.get());
            DeviceBuf<std::uint64_t> key2(static_cast<std::size_t>(nseg)), sorted2(static_cast<std::size_t>(nseg));
            DeviceBuf<std::uint32_t> idx2(static_cast<std::size_t>(nseg)), sidx2(static_cast<std::size_t>(nseg));
            if (nseg > 0) {
                k_to<<<grid(nseg), block>>>(g_src.get(), g_dest.get(), d_node_cell.get(), d_desc.get(),
                                            d_dest_node.get(), nseg, to.get(), key2.get(), idx2.get());
                with_temp(temp, [&](void* p, std::size_t& bytes) {
                    cub::DeviceRadixSort::SortPairs(p, bytes, key2.get(), sorted2.get(), idx2.get(), sidx2.get(), nseg,
                                                    0, 64);
                });
                k_rev<<<grid(nseg), block>>>(g_src.get(), to.get(), sorted2.get(), sidx2.get(), nseg, rev.get());
            }
            clock.stop();
        }

        // ---- the balance
        DeviceBuf<float> raw(static_cast<std::size_t>(nseg)), log_j(static_cast<std::size_t>(nseg)),
            log_j0(static_cast<std::size_t>(nseg)), log_s(static_cast<std::size_t>(nodes)),
            log_e(static_cast<std::size_t>(nodes)), log_r(static_cast<std::size_t>(nodes)),
            u(static_cast<std::size_t>(nodes));
        DeviceBuf<char> active(static_cast<std::size_t>(nodes));
        BalanceIn B{nodes,       cells,       start.get(), to.get(),    rev.get(),    d_exact.get(), d_node_cell.get(),
                    log_j.get(), log_s.get(), log_e.get(), log_r.get(), active.get(), u.get()};
        DeviceBuf<float> d_node(static_cast<std::size_t>(nodes)), moved_node(static_cast<std::size_t>(nodes));
        DeviceBuf<int> nf_node(static_cast<std::size_t>(nodes)), bad_node(static_cast<std::size_t>(nodes));
        {
            TauClock clock("balance: initial logarithms and rows");
            const int n = nseg > nodes ? nseg : nodes;
            k_init_balance<<<grid(n), block>>>(g_w.get(), rev.get(), d_sink.get(), d_exact.get(), start.get(), nseg,
                                               nodes, raw.get(), log_j.get(), log_j0.get(), log_s.get(), log_e.get());
            k_init_rows<<<grid(nodes), block>>>(B, d_node.get(), nf_node.get());
            clock.stop(2);
        }
        // The host's own serial part: the support graph's components (a depth-first
        // search over the slots that carry weight).
        std::vector<int> h_start = start.download(), h_to = to.download();
        std::vector<char> h_active = active.download();
        std::vector<float> h_exact = H.exact;
        std::vector<float> h_sink = d_sink.download();
        std::vector<float> h_logj = log_j.download();
        out.components.assign(static_cast<std::size_t>(cells), 0);
        out.components_raw.assign(static_cast<std::size_t>(cells), 0);
        out.components_unequal.assign(static_cast<std::size_t>(cells), 0);
        out.note.assign(static_cast<std::size_t>(cells), std::string());
        std::vector<int> comp_of(static_cast<std::size_t>(nodes), -1), comp_cell, comp_first{0}, comp_node;
        std::vector<int> cell_comp_first(static_cast<std::size_t>(cells), 0),
            cell_comp_count(static_cast<std::size_t>(cells), 0);
        {
            HostClock hc("balance: components of the support graph (host)");
            std::vector<char> side(static_cast<std::size_t>(nodes), 0);
            std::vector<int> stack;
            std::vector<int> member_count;
            for (int c = 0; c < cells; ++c) {
                const TauCellDesc& cd = H.desc[static_cast<std::size_t>(c)];
                cell_comp_first[static_cast<std::size_t>(c)] = static_cast<int>(member_count.size());
                const int nbegin = cd.node_base, nend = cd.node_base + cd.nin + cd.nL;
                for (int root = nbegin; root < nend; ++root) {
                    if (!h_active[static_cast<std::size_t>(root)] || comp_of[static_cast<std::size_t>(root)] >= 0) {
                        continue;
                    }
                    const int id = static_cast<int>(member_count.size());
                    member_count.push_back(0);
                    comp_cell.push_back(c);
                    bool grounded = false;
                    float sum_side[2] = {0.0f, 0.0f};
                    comp_of[static_cast<std::size_t>(root)] = id;
                    stack.assign(1, root);
                    while (!stack.empty()) {
                        const int s = stack.back();
                        stack.pop_back();
                        member_count[static_cast<std::size_t>(id)] += 1;
                        sum_side[static_cast<int>(side[static_cast<std::size_t>(s)])] +=
                            h_exact[static_cast<std::size_t>(s)];
                        grounded = grounded || h_sink[static_cast<std::size_t>(s)] > 0.0f;
                        for (int slot = h_start[static_cast<std::size_t>(s)];
                             slot < h_start[static_cast<std::size_t>(s) + 1]; ++slot) {
                            const int t = h_to[static_cast<std::size_t>(slot)];
                            if (!(h_logj[static_cast<std::size_t>(slot)] > NEGF) ||
                                !h_active[static_cast<std::size_t>(t)]) {
                                continue;
                            }
                            if (t == s) {
                                grounded = true;
                            } else if (comp_of[static_cast<std::size_t>(t)] < 0) {
                                comp_of[static_cast<std::size_t>(t)] = id;
                                side[static_cast<std::size_t>(t)] =
                                    static_cast<char>(1 - side[static_cast<std::size_t>(s)]);
                                stack.push_back(t);
                            } else if (side[static_cast<std::size_t>(t)] == side[static_cast<std::size_t>(s)]) {
                                grounded = true;
                            }
                        }
                    }
                    if (!grounded && std::abs(sum_side[0] - sum_side[1]) > H.solve_stop * (sum_side[0] + sum_side[1])) {
                        out.components_unequal[static_cast<std::size_t>(c)] += 1;
                        if (out.note[static_cast<std::size_t>(c)].empty()) {
                            out.note[static_cast<std::size_t>(c)] =
                                "a component of " + std::to_string(member_count[static_cast<std::size_t>(id)]) +
                                " elements has no sink and no odd cycle and the targets of its "
                                "two sides are " +
                                std::to_string(sum_side[0]) + " and " + std::to_string(sum_side[1]) +
                                ": no exact scaling exists (proven)";
                        }
                    }
                }
                cell_comp_count[static_cast<std::size_t>(c)] =
                    static_cast<int>(member_count.size()) - cell_comp_first[static_cast<std::size_t>(c)];
                out.components[static_cast<std::size_t>(c)] = cell_comp_count[static_cast<std::size_t>(c)];
            }
            // the members of each component in ascending node order
            comp_first.assign(member_count.size() + 1, 0);
            for (std::size_t k = 0; k < member_count.size(); ++k) {
                comp_first[k + 1] = comp_first[k] + member_count[k];
            }
            comp_node.assign(static_cast<std::size_t>(comp_first.back()), 0);
            std::vector<int> fill(member_count.size(), 0);
            for (int s = 0; s < nodes; ++s) {
                const int c = comp_of[static_cast<std::size_t>(s)];
                if (c >= 0) {
                    comp_node[static_cast<std::size_t>(comp_first[static_cast<std::size_t>(c)] +
                                                       fill[static_cast<std::size_t>(c)]++)] = s;
                }
            }
        }
        const int comps = static_cast<int>(comp_cell.size());
        // the cells' states on the device
        std::vector<CellState> h_cs(static_cast<std::size_t>(cells));
        std::vector<float> measure_active(static_cast<std::size_t>(cells), 0.0f);
        for (int c = 0; c < cells; ++c) {
            const TauCellDesc& cd = H.desc[static_cast<std::size_t>(c)];
            float m = 0.0f;
            for (int s = cd.node_base; s < cd.node_base + cd.nin + cd.nL; ++s) {
                m += h_active[static_cast<std::size_t>(s)] ? h_exact[static_cast<std::size_t>(s)] : 0.0f;
            }
            CellState x{};
            x.limit = cd.balance_sweeps > 0 ? cd.balance_sweeps : 0;
            x.kept_last = 1;
            x.nkeep = 1; // the raw table's loss is the first offer
            x.solve_stop = H.solve_stop;
            x.measure_active = m;
            x.comp_first = cell_comp_first[static_cast<std::size_t>(c)];
            x.comp_count = cell_comp_count[static_cast<std::size_t>(c)];
            h_cs[static_cast<std::size_t>(c)] = x;
        }
        std::vector<int> cell_begin(static_cast<std::size_t>(cells)), cell_end(static_cast<std::size_t>(cells));
        for (int c = 0; c < cells; ++c) {
            cell_begin[static_cast<std::size_t>(c)] = H.desc[static_cast<std::size_t>(c)].node_base;
            cell_end[static_cast<std::size_t>(c)] = H.desc[static_cast<std::size_t>(c)].node_base +
                                                    H.desc[static_cast<std::size_t>(c)].nin +
                                                    H.desc[static_cast<std::size_t>(c)].nL;
        }
        DeviceBuf<CellState> d_cs;
        d_cs.upload(h_cs);
        DeviceBuf<int> d_begin, d_end, d_comp_of, d_comp_first, d_comp_node, d_comp_cell, d_cell_comp_first,
            d_cell_comp_count, d_best_at, d_improved;
        d_begin.upload(cell_begin);
        d_end.upload(cell_end);
        d_comp_of.upload(comp_of);
        d_comp_first.upload(comp_first);
        d_comp_node.upload(comp_node);
        d_comp_cell.upload(comp_cell);
        d_cell_comp_first.upload(cell_comp_first);
        d_cell_comp_count.upload(cell_comp_count);
        d_best_at.allocate(static_cast<std::size_t>(comps));
        d_improved.allocate(static_cast<std::size_t>(comps));
        DeviceBuf<float> cand(static_cast<std::size_t>(comps)), best_loss(static_cast<std::size_t>(comps)),
            node_l(static_cast<std::size_t>(nodes));
        DeviceBuf<float> best_j(static_cast<std::size_t>(nseg)), best_s(static_cast<std::size_t>(nodes));
        DeviceBuf<float> cell_max(static_cast<std::size_t>(cells)), cell_max2(static_cast<std::size_t>(cells));
        DeviceBuf<int> cell_sum(static_cast<std::size_t>(cells)), cell_sum2(static_cast<std::size_t>(cells));
        const auto seg_max = [&](const float* in, float* o) {
            with_temp(temp, [&](void* p, std::size_t& bytes) {
                cub::DeviceSegmentedReduce::Max(p, bytes, in, o, cells, d_begin.get(), d_end.get());
            });
        };
        const auto seg_sum = [&](const int* in, int* o) {
            with_temp(temp, [&](void* p, std::size_t& bytes) {
                cub::DeviceSegmentedReduce::Sum(p, bytes, in, o, cells, d_begin.get(), d_end.get());
            });
        };
        out.choice.assign(static_cast<std::size_t>(comps), {});
        out.cell_comp_first = cell_comp_first;
        out.cell_comp_count = cell_comp_count;
        // The offers of `keep` (the raw table's loss, then each checkpoint's, then the last) are recorded on the
        // device, by component.
        int max_limit = 0;
        for (const CellState& x : h_cs) {
            max_limit = x.limit > max_limit ? x.limit : max_limit;
        }
        int kmax = 3;
        for (long long p = 1; p <= max_limit; p *= 2) {
            kmax += p >= BALANCE_FIRST_CHECK ? 1 : 0;
        }
        DeviceBuf<int> rec_sweep(static_cast<std::size_t>(comps > 0 ? comps : 1) * static_cast<std::size_t>(kmax));
        DeviceBuf<float> rec_val(static_cast<std::size_t>(comps > 0 ? comps : 1) * static_cast<std::size_t>(kmax));
        check(cudaMemset(rec_sweep.get(), 0xff, rec_sweep.size() * sizeof(int)), "rec");
        const auto keep_round = [&](bool force) {
            // loss of every node at the present candidate, the components' sums, the
            // keeping and the copy
            k_node_loss<<<grid(nodes), block>>>(B, d_cs.get(), log_j.get(), node_l.get(), force);
            if (comps > 0) {
                k_comp_sum<<<grid(comps), block>>>(comps, d_comp_first.get(), d_comp_node.get(), d_comp_cell.get(),
                                                   d_cs.get(), node_l.get(), cand.get(), force);
                if (force) {
                    k_comp_init<<<grid(comps), block>>>(comps, cand.get(), best_loss.get(), d_best_at.get(),
                                                        d_improved.get(), rec_sweep.get(), rec_val.get(), kmax);
                } else {
                    k_comp_keep<<<grid(comps), block>>>(comps, d_comp_cell.get(), d_cs.get(), cand.get(),
                                                        best_loss.get(), d_best_at.get(), d_improved.get(),
                                                        rec_sweep.get(), rec_val.get(), kmax);
                    k_copy_best<<<grid(nodes), block>>>(B, d_comp_of.get(), d_improved.get(), best_j.get(),
                                                        best_s.get());
                }
            }
        };
        {
            TauClock clock("balance: the first residual and the loss of the raw table");
            seg_max(d_node.get(), cell_max.get());
            seg_sum(nf_node.get(), cell_sum.get());
            check(cudaMemcpy(best_j.get(), log_j.get(), static_cast<std::size_t>(nseg) * sizeof(float),
                             cudaMemcpyDeviceToDevice),
                  "copy");
            check(cudaMemcpy(best_s.get(), log_s.get(), static_cast<std::size_t>(nodes) * sizeof(float),
                             cudaMemcpyDeviceToDevice),
                  "copy");
            keep_round(true);
            clock.stop(5);
        }
        {
            // the first worst of each cell; the cells that begin the loop
            std::vector<float> top = cell_max.download();
            std::vector<int> nf = cell_sum.download();
            for (int c = 0; c < cells; ++c) {
                CellState& x = h_cs[static_cast<std::size_t>(c)];
                x.worst = nf[static_cast<std::size_t>(c)] > 0
                              ? NAN
                              : (top[static_cast<std::size_t>(c)] > 0.0f ? top[static_cast<std::size_t>(c)] : 0.0f);
                x.worst_before = x.worst;
                x.going =
                    (x.limit > 0 && x.worst > static_cast<float>(bolt::formula_constants::BALANCE_TOLERANCE)) ? 1 : 0;
            }
            d_cs.upload(h_cs);
        }
        long long launches = 0;
        {
            TauClock clock("balance: sweeps (small cells in a block each, large cells by the list, graphs of sixteen)");
            // The cells still going are of two kinds: those whose nodes fit a block run all their sweeps inside it (one
            // launch); the others are swept by kernels over the list of their nodes, sixteen sweeps a graph, the host
            // reading one flag between two graphs. The two run at once on two streams; a cell owns its range of the
            // arrays and nothing moves.
            constexpr int SMALL_NODES = 1024;
            std::vector<int> small_cells, big_cells, big_node, big_off{0}, big_comp;
            for (int c = 0; c < cells; ++c) {
                if (!h_cs[static_cast<std::size_t>(c)].going) {
                    continue;
                }
                const int n_c = cell_end[static_cast<std::size_t>(c)] - cell_begin[static_cast<std::size_t>(c)];
                if (n_c <= SMALL_NODES) {
                    small_cells.push_back(c);
                } else {
                    big_cells.push_back(c);
                    for (int s = cell_begin[static_cast<std::size_t>(c)]; s < cell_end[static_cast<std::size_t>(c)];
                         ++s) {
                        big_node.push_back(s);
                    }
                    big_off.push_back(static_cast<int>(big_node.size()));
                    for (int k = 0; k < cell_comp_count[static_cast<std::size_t>(c)]; ++k) {
                        big_comp.push_back(cell_comp_first[static_cast<std::size_t>(c)] + k);
                    }
                }
            }
            const int nsmall = static_cast<int>(small_cells.size()), nbc = static_cast<int>(big_cells.size()),
                      nbig = static_cast<int>(big_node.size()), ncb = static_cast<int>(big_comp.size());
            std::vector<int> big_begin(big_off.begin(), big_off.end() - 1), big_end(big_off.begin() + 1, big_off.end());
            DeviceBuf<int> d_small, d_big_node, d_big_cell, d_big_begin, d_big_end, d_big_comp;
            d_small.upload(small_cells);
            d_big_node.upload(big_node);
            d_big_cell.upload(big_cells);
            d_big_begin.upload(big_begin);
            d_big_end.upload(big_end);
            d_big_comp.upload(big_comp);
            // the tiles of the large cells (256 nodes of the list a tile, a cell's tiles consecutive)
            std::vector<int> tile_i0, tile_i1, cell_tile0, cell_tile1;
            for (int b = 0; b < nbc; ++b) {
                cell_tile0.push_back(static_cast<int>(tile_i0.size()));
                for (int i = big_begin[static_cast<std::size_t>(b)]; i < big_end[static_cast<std::size_t>(b)];
                     i += 256) {
                    tile_i0.push_back(i);
                    tile_i1.push_back(std::min(i + 256, big_end[static_cast<std::size_t>(b)]));
                }
                cell_tile1.push_back(static_cast<int>(tile_i0.size()));
            }
            const int ntiles = static_cast<int>(tile_i0.size());
            std::vector<int> tile_cell;
            for (int b = 0; b < nbc; ++b) {
                for (int q = cell_tile0[static_cast<std::size_t>(b)]; q < cell_tile1[static_cast<std::size_t>(b)];
                     ++q) {
                    tile_cell.push_back(b);
                }
            }
            DeviceBuf<int> d_tile_i0, d_tile_i1, d_cell_tile0, d_cell_tile1, d_tile_cell;
            d_tile_i0.upload(tile_i0);
            d_tile_i1.upload(tile_i1);
            d_cell_tile0.upload(cell_tile0);
            d_cell_tile1.upload(cell_tile1);
            d_tile_cell.upload(tile_cell);
            DeviceBuf<float> tile_moved(static_cast<std::size_t>(ntiles)), tile_top(static_cast<std::size_t>(ntiles));
            DeviceBuf<int> tile_bad(static_cast<std::size_t>(ntiles)), tile_nf(static_cast<std::size_t>(ntiles));
            DeviceBuf<int> cell_count1(static_cast<std::size_t>(nbc)), cell_count2(static_cast<std::size_t>(nbc));
            cell_count1.zero();
            cell_count2.zero();
            DeviceBuf<int> active_count(static_cast<std::size_t>(nbc) + 1),
                active_off(static_cast<std::size_t>(nbc) + 1), active_tile(static_cast<std::size_t>(ntiles));
            DeviceBuf<char> active_temp;
            KeepIn K{d_comp_first.get(), d_comp_node.get(),
                     d_comp_cell.get(),  d_comp_of.get(),
                     node_l.get(),       cand.get(),
                     best_loss.get(),    best_j.get(),
                     best_s.get(),       rec_val.get(),
                     d_best_at.get(),    d_improved.get(),
                     rec_sweep.get(),    kmax};
            check(cudaDeviceSynchronize(), "before the sweeps");
            cudaStream_t st_small = nullptr, st_big = nullptr;
            check(cudaStreamCreateWithFlags(&st_small, cudaStreamNonBlocking), "stream");
            check(cudaStreamCreateWithFlags(&st_big, cudaStreamNonBlocking), "stream");
            if (nsmall > 0) {
                k_cell_block<<<nsmall, CELL_BLOCK, 0, st_small>>>(B, d_cs.get(), d_small.get(), d_begin.get(),
                                                                  d_end.get(), K, d_cell_comp_first.get(),
                                                                  d_cell_comp_count.get());
                launches += 1;
            }
            if (nbig > 0) {
                // the list of the cells still going, and of their tiles, on the device
                std::size_t scan_bytes = 0;
                cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, active_count.get(), active_off.get(), nbc + 1,
                                              st_big);
                active_temp.allocate(scan_bytes);
                const auto relist = [&]() {
                    k_active_count<<<grid(nbc + 1), block, 0, st_big>>>(
                        d_cs.get(), d_big_cell.get(), nbc, d_cell_tile0.get(), d_cell_tile1.get(), active_count.get());
                    cub::DeviceScan::ExclusiveSum(active_temp.get(), scan_bytes, active_count.get(), active_off.get(),
                                                  nbc + 1, st_big);
                    k_active_write<<<grid(nbc), block, 0, st_big>>>(nbc, active_count.get(), active_off.get(),
                                                                    d_cell_tile0.get(), active_tile.get());
                    launches += 3;
                };
                const auto one_sweep = [&](cudaStream_t st) {
                    k_big_u<<<ntiles, 256, 0, st>>>(B, d_cs.get(), d_big_node.get(), d_big_cell.get(), d_tile_i0.get(),
                                                    d_tile_i1.get(), d_tile_cell.get(), active_tile.get(),
                                                    active_off.get() + nbc, d_cell_tile0.get(), d_cell_tile1.get(),
                                                    tile_moved.get(), tile_bad.get(), cell_count1.get());
                    k_big_sweep<<<ntiles, 256, 0, st>>>(
                        B, d_cs.get(), d_big_node.get(), d_big_cell.get(), d_tile_i0.get(), d_tile_i1.get(),
                        d_tile_cell.get(), active_tile.get(), active_off.get() + nbc, d_cell_tile0.get(),
                        d_cell_tile1.get(), tile_top.get(), tile_nf.get(), cell_count2.get());
                };
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                check(cudaStreamBeginCapture(st_big, cudaStreamCaptureModeRelaxed), "capture");
                for (int i = 0; i < 16; ++i) {
                    one_sweep(st_big);
                }
                check(cudaStreamEndCapture(st_big, &graph), "capture");
                check(cudaGraphInstantiate(&exec, graph, 0), "graph");
                // the graph's kernel nodes, whose grids are made as large as the list
                // (cudaGraphExecKernelNodeSetParams)
                std::vector<cudaGraphNode_t> kernel_nodes;
                {
                    std::size_t count = 0;
                    check(cudaGraphGetNodes(graph, nullptr, &count), "nodes");
                    std::vector<cudaGraphNode_t> nodes(count);
                    check(cudaGraphGetNodes(graph, nodes.data(), &count), "nodes");
                    for (cudaGraphNode_t node : nodes) {
                        cudaGraphNodeType type;
                        check(cudaGraphNodeGetType(node, &type), "node");
                        if (type == cudaGraphNodeTypeKernel) {
                            kernel_nodes.push_back(node);
                        }
                    }
                }
                relist();
                int active = 0;
                // TAU_BALANCE_MODE: tiles (the default: graphs over the tiles of the cells going), mixed (the first
                // graph as tiles, then the cells still going as one block each), blocks (one block a cell from the
                // start)
                const char* mode_text = std::getenv("TAU_BALANCE_MODE");
                const bool mode_blocks = mode_text != nullptr && std::strcmp(mode_text, "blocks") == 0;
                const bool mode_mixed = mode_text != nullptr && std::strcmp(mode_text, "mixed") == 0;
                for (int group = 1; !mode_blocks && 16 * (group - 1) < max_limit; ++group) {
                    check(cudaMemcpyAsync(&active, active_off.get() + nbc, sizeof(int), cudaMemcpyDeviceToHost, st_big),
                          "active tiles");
                    check(cudaStreamSynchronize(st_big), "active tiles");
                    if (active == 0) {
                        break;
                    }
                    for (cudaGraphNode_t node : kernel_nodes) {
                        cudaKernelNodeParams p;
                        check(cudaGraphKernelNodeGetParams(node, &p), "node");
                        p.gridDim = dim3(static_cast<unsigned>(active), 1, 1);
                        check(cudaGraphExecKernelNodeSetParams(exec, node, &p), "node");
                    }
                    check(cudaGraphLaunch(exec, st_big), "graph launch");
                    launches += 16 * 2;
                    const int sweep = 16 * group;
                    if (sweep >= BALANCE_FIRST_CHECK && (sweep & (sweep - 1)) == 0) {
                        // the large cells at a checkpoint keep their candidate
                        k_big_node_loss<<<grid(nbig), block, 0, st_big>>>(B, d_cs.get(), d_big_node.get(), nbig,
                                                                          log_j.get(), node_l.get());
                        k_big_comp_sum<<<grid(ncb), block, 0, st_big>>>(ncb, d_big_comp.get(), d_comp_first.get(),
                                                                        d_comp_node.get(), d_comp_cell.get(),
                                                                        d_cs.get(), node_l.get(), cand.get());
                        k_big_comp_keep<<<grid(ncb), block, 0, st_big>>>(
                            ncb, d_big_comp.get(), d_comp_cell.get(), d_cs.get(), cand.get(), best_loss.get(),
                            d_best_at.get(), d_improved.get(), rec_sweep.get(), rec_val.get(), kmax);
                        k_big_copy_best<<<grid(nbig), block, 0, st_big>>>(B, d_big_node.get(), nbig, d_comp_of.get(),
                                                                          d_improved.get(), best_j.get(), best_s.get());
                        k_big_keep_decide<<<grid(nbc), block, 0, st_big>>>(d_cs.get(), d_big_cell.get(), nbc,
                                                                           best_loss.get(), d_cell_comp_first.get(),
                                                                           d_cell_comp_count.get());
                        launches += 5;
                    }
                    relist();
                    if (mode_mixed) {
                        break;
                    }
                }
                if (mode_blocks || mode_mixed) {
                    // (a block of a cell that has stopped leaves at once)
                    k_cell_block<<<nbc, CELL_BLOCK, 0, st_big>>>(B, d_cs.get(), d_big_cell.get(), d_begin.get(),
                                                                 d_end.get(), K, d_cell_comp_first.get(),
                                                                 d_cell_comp_count.get());
                    launches += 1;
                }
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
            check(cudaStreamSynchronize(st_small), "the small cells");
            check(cudaStreamSynchronize(st_big), "the large cells");
            cudaStreamDestroy(st_small);
            cudaStreamDestroy(st_big);
            k_final_flags<<<grid(cells), block>>>(d_cs.get(), cells);
            keep_round(false); // the host's last keep(sweeps), for the cells that have not kept their last candidate
            launches += 7;
            clock.stop(launches + 2);
        }
        if (comps > 0) {
            const std::vector<int> rs = rec_sweep.download();
            const std::vector<float> rv = rec_val.download();
            for (int k = 0; k < comps; ++k) {
                for (int r = 0; r < kmax; ++r) {
                    if (rs[static_cast<std::size_t>(k) * kmax + r] >= 0) {
                        out.choice[static_cast<std::size_t>(k)].push_back(
                            {rs[static_cast<std::size_t>(k) * kmax + r], rv[static_cast<std::size_t>(k) * kmax + r]});
                    }
                }
            }
        }
        {
            std::vector<CellState> fin = d_cs.download();
            out.sweeps.assign(static_cast<std::size_t>(cells), 0);
            out.stop.assign(static_cast<std::size_t>(cells), 0);
            out.residual_before.assign(static_cast<std::size_t>(cells), 0.0f);
            out.residual.assign(static_cast<std::size_t>(cells), 0.0f);
            out.note_code.assign(static_cast<std::size_t>(cells), 0);
            out.note_sweeps.assign(static_cast<std::size_t>(cells), 0);
            for (int c = 0; c < cells; ++c) {
                out.sweeps[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].sweeps;
                out.stop[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].stop;
                out.residual_before[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].worst_before;
                out.residual[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].worst;
                out.note_code[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].note;
                out.note_sweeps[static_cast<std::size_t>(c)] = fin[static_cast<std::size_t>(c)].sweeps;
            }
            const std::vector<int> best_at = d_best_at.download();
            for (int k = 0; k < comps; ++k) {
                out.components_raw[static_cast<std::size_t>(comp_cell[static_cast<std::size_t>(k)])] +=
                    best_at[static_cast<std::size_t>(k)] == 0 ? 1 : 0;
            }
        }

        // ---- the hand-out
        DeviceBuf<float> lr(static_cast<std::size_t>(nodes)), lo(static_cast<std::size_t>(nodes)),
            hi(static_cast<std::size_t>(nodes));
        DeviceBuf<float> slot_tau(static_cast<std::size_t>(nseg)), slot_mom(static_cast<std::size_t>(nseg) * MOMENTS);
        DeviceBuf<float> n_sink(static_cast<std::size_t>(nodes)), n_loss(static_cast<std::size_t>(nodes)),
            n_loss_w(static_cast<std::size_t>(nodes)), n_sink_mom(static_cast<std::size_t>(nodes) * MOMENTS),
            n_loss_mom(static_cast<std::size_t>(nodes) * MOMENTS), n_mean(static_cast<std::size_t>(nodes) * MOMENTS);
        {
            TauClock clock("hand-out: rows of the kept candidates, the transfers, the moments");
            k_final_rows<<<grid(nodes), block>>>(B, best_j.get(), best_s.get(), lr.get());
            k_edge_factors<<<grid(nodes), block>>>(B, log_j0.get(), best_j.get(), lo.get(), hi.get());
            HandOut Hd{best_j.get(), best_s.get(),     lr.get(),         raw.get(),        g_mom.get(),
                       d_sink.get(), d_sink_mom.get(), slot_tau.get(),   slot_mom.get(),   n_sink.get(),
                       n_loss.get(), n_loss_w.get(),   n_sink_mom.get(), n_loss_mom.get(), n_mean.get()};
            k_hand_out<<<grid(nodes), block>>>(B, Hd);
            clock.stop(3);
        }
        out.factor_min.assign(static_cast<std::size_t>(cells), 1.0f);
        out.factor_max.assign(static_cast<std::size_t>(cells), 1.0f);
        {
            const std::vector<float> h_lo = lo.download(), h_hi = hi.download();
            for (int c = 0; c < cells; ++c) {
                float l = 1.0f, h = 1.0f;
                for (int s = cell_begin[static_cast<std::size_t>(c)]; s < cell_end[static_cast<std::size_t>(c)]; ++s) {
                    l = l < h_lo[static_cast<std::size_t>(s)] ? l : h_lo[static_cast<std::size_t>(s)];
                    h = h < h_hi[static_cast<std::size_t>(s)] ? h_hi[static_cast<std::size_t>(s)] : h;
                }
                out.factor_min[static_cast<std::size_t>(c)] = l;
                out.factor_max[static_cast<std::size_t>(c)] = h;
            }
        }
        if (tables) {
            HostClock hc("download of the tables (host)");
            out.slot_start = h_start;
            out.slot_dest = g_dest.download();
            out.slot_tau = slot_tau.download();
            out.slot_mom = slot_mom.download();
            out.node_sink = n_sink.download();
            out.node_loss = n_loss.download();
            out.node_loss_weight = n_loss_w.download();
            out.node_lr = lr.download();
            out.node_sink_mom = n_sink_mom.download();
            out.node_loss_mom = n_loss_mom.download();
            out.node_mean = n_mean.download();
            out.node_active = h_active;
        }
        if (kept != nullptr) {
            kept->slot_start = std::move(start);
            kept->slot_dest = std::move(g_dest);
            kept->slot_tau = std::move(slot_tau);
            kept->slot_mom = std::move(slot_mom);
            kept->node_exact = std::move(d_exact);
            kept->node_mean = std::move(n_mean);
            kept->node_active = std::move(active);
            kept->node_sink = std::move(n_sink);
            kept->node_loss = std::move(n_loss);
            kept->node_sink_mom = std::move(n_sink_mom);
        }
        return out;
    }

    namespace {

        __global__ void k_finite_array(const float* p, long long n, int* flag) {
            for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<long long>(gridDim.x) * blockDim.x) {
                if (!tau_finite(p[i])) {
                    *flag = 0;
                }
            }
        }
        // The host's test of the columns (formula_operator.cpp): the slots' transfers and moments of every node, and of
        // a node with a measure the sink, the loss and the sink's moments.
        __global__ void k_finite_nodes(const float* exact, const float* sink, const float* loss, const float* sink_mom,
                                       int nodes, int* flag) {
            for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < nodes; s += gridDim.x * blockDim.x) {
                if (!(exact[s] > 0.0f)) {
                    continue;
                }
                bool ok = tau_finite(exact[s]) && tau_finite(sink[s]) && tau_finite(loss[s]);
                for (int q = 0; q < MOMENTS; ++q) {
                    ok = ok && tau_finite(sink_mom[static_cast<long long>(s) * MOMENTS + q]);
                }
                if (!ok) {
                    *flag = 0;
                }
            }
        }
        // B: the uniform sides' albedo over the weight that arrived, and the law's entries over the weight of their
        // kind.
        __global__ void k_finite_b(const float* arrived, const float* albedo, int nstates, const TauLawRec* law,
                                   long long nlaw, const float* arrived_x, const float* arrived_z, int* flag) {
            const long long total = static_cast<long long>(nstates) + nlaw;
            for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
                 i += static_cast<long long>(gridDim.x) * blockDim.x) {
                if (i < nstates) {
                    const float w = arrived[i];
                    if (w > 0.0f) {
                        const float inv = 1.0f / w;
                        for (int q = 0; q < 3; ++q) {
                            const float v = albedo[i * 3 + q];
                            if (v != 0.0f && !tau_finite(inv * v)) {
                                *flag = 0;
                            }
                        }
                    }
                } else {
                    const TauLawRec& r = law[i - nstates];
                    const float w = r.from_entry ? arrived_x[r.a] : arrived_z[r.a];
                    if (w > 0.0f) {
                        const float inv = 1.0f / w;
                        for (int q = 0; q < 3; ++q) {
                            if (!tau_finite(inv * r.v[q])) {
                                *flag = 0;
                            }
                        }
                    }
                }
            }
        }

    } // namespace

    void launch_finite_check(const BackKept& kept, const void* law, long long nlaw, int nodes, long long nslots,
                             int nstates, int* flag) {
        const int block = 256;
        const auto grid = [&](long long n) {
            return static_cast<int>(std::min<long long>((n + block - 1) / block + 1, 4096));
        };
        k_finite_array<<<grid(nslots), block>>>(kept.slot_tau.get(), nslots, flag);
        k_finite_array<<<grid(nslots * MOMENTS), block>>>(kept.slot_mom.get(), nslots * MOMENTS, flag);
        k_finite_nodes<<<grid(nodes), block>>>(kept.node_exact.get(), kept.node_sink.get(), kept.node_loss.get(),
                                               kept.node_sink_mom.get(), nodes, flag);
        k_finite_array<<<grid(nstates), block>>>(kept.arrived.get(), nstates, flag);
        k_finite_array<<<grid(nstates), block>>>(kept.arrived_x.get(), nstates, flag);
        k_finite_array<<<grid(nstates), block>>>(kept.arrived_z.get(), nstates, flag);
        k_finite_array<<<grid(nstates * 3LL), block>>>(kept.rays.get(), nstates * 3LL, flag);
        k_finite_b<<<grid(nstates + nlaw), block>>>(kept.arrived.get(), kept.albedo.get(), nstates,
                                                    static_cast<const TauLawRec*>(law), nlaw, kept.arrived_x.get(),
                                                    kept.arrived_z.get(), flag);
        check(cudaGetLastError(), "finite check");
    }

} // namespace bolt::tau
