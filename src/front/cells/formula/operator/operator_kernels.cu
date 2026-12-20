// The operator stage of the formula kind's cells on the device (S8c to S8e: formula_operator.cpp,
// formula_correction.cpp, the product `neighbours` of formula_patches.cpp and the entry locator): the products B S as
// records sorted and summed by key, the correction's stencils, widths, reaches, fits and moments, the neighbour table,
// and the locator's grid with its find. Single precision, no fused multiply-add
// (--fmad=false); the decisive arithmetic is operator_math.cuh, the host's too. A thread takes a column, a record of a
// product, an entry, a piece, a patch, a leaving state or a query; the sizes that are not known first are counted,
// scanned and written; sorts and scans are CUB's.
#include <cuda_runtime.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/front/device_memory.hpp"
#include "operator_batch.hpp"
#include "operator_math.cuh"

namespace bolt::detail::op_device {

    namespace dw = bolt::device_walk;
    using namespace bolt::op_math;

    namespace {

        constexpr int BLOCK = 256;
        constexpr int AXES = 5;

        inline int blocks_of(long long items) {
            return static_cast<int>((items + BLOCK - 1) / BLOCK);
        }

        // The pointers of the batch on the device.
        struct Dev {
            int C;
            long ncol, nin, nst, narr, nout, npiece, npatch, nface;
            int rowbits;
            const CellDev* cell;
            const int *col_cell, *arr_col, *out_col, *st_cell, *in_cell, *piece_cell, *patch_cell;
            const int *arr_start, *arr_len, *out_start, *out_len, *arr_idx, *out_idx;
            const float *arr_tau, *out_tau, *arr_mom, *out_mom, *col_nu, *col_mean, *col_exact;
            const int *mx_start, *mx_len, *mz_start, *mz_len, *mx_l, *mz_l;
            const float *mx_b, *mz_b, *first_rays;
            const int* p_lfirst;
            const unsigned char *p_uniform, *p_box;
            const float *p_area, *p_measure, *p_emitted, *p_frame, *p_centroid, *p_extent, *p_rho;
            const int *p_nb_start, *p_nb_len, *p_nb, *p_pv_start, *p_pv_len;
            const float* p_pv;
            const int* st_fit_off;
            const int *in_piece, *in_square;
            const float* in_measure;
            const int *in_gfirst, *in_gcount, *out_gfirst, *out_gcount;
            const int *pc_face, *pc_iu, *pc_iv, *pc_poly_start, *pc_poly_len, *pc_nb_start, *pc_nb_len;
            const int *poly_vtx_start, *poly_vtx_len;
            const float* vtx;
            const int* pn_piece;
            const float* pn_length;
            const float *f_eu, *f_ev, *f_lo, *f_hi, *f_frame;
            const int *f_nu, *f_nv, *f_grid0;
        };

        // ---- small device functions ----

        __device__ inline int owner_of(const int* first, int n, int index) {
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (first[mid] <= index) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo - 1;
        }

        __device__ inline V3 load3(const float* a, long i) {
            return {a[3 * i], a[3 * i + 1], a[3 * i + 2]};
        }

        __device__ inline Fr frame_of(const Dev& d, long gp) {
            const float* f = d.p_frame + 9 * gp;
            return {{f[0], f[1], f[2]}, {f[3], f[4], f[5]}, {f[6], f[7], f[8]}};
        }

        // The albedo B holds of a uniform side: the first entry of its column of B_z (the leaving state l is the
        // reverse of the arriving state l).
        __device__ inline V3 albedo_of(const Dev& d, const CellDev& c, int a, bool uniform) {
            const int ga = c.st0 + a;
            if (uniform && d.mz_len[ga] > 0) {
                return load3(d.mz_b, d.mz_start[ga]);
            }
            return {0.0f, 0.0f, 0.0f};
        }

        // PatchSet::state_of for a patch that is not uniform, and neighbour_state, as formula_patches.cpp writes them.
        __device__ inline int leaving_state_of(const Dev& d, const CellDev& c, int r, V3 away) {
            const long gr = c.pt0 + r;
            const int first = d.p_lfirst[gr];
            const int K = c.K, KK = c.K * c.K;
            if (d.p_uniform[gr]) {
                return first;
            }
            if (d.p_box[gr]) {
                const Fr up{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                const Fr down{{1.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}};
                return first + (away.z >= 0.0f ? face_square_of(up, away, K) : KK + face_square_of(down, away, K));
            }
            const Fr f = frame_of(d, gr);
            const float dm = dot3(away, f.m);
            if (!(dm > 0.0f)) {
                const V3 t{away.x - dm * f.m.x, away.y - dm * f.m.y, away.z - dm * f.m.z};
                const float tt = dot3(t, t);
                if (!(tt > 0.0f)) {
                    return -1;
                }
                const float inv_len = 1.0f / ::sqrtf(tt);
                const V3 n{inv_len * t.x, inv_len * t.y, inv_len * t.z};
                return first + face_square_of(f, n, K);
            }
            return first + face_square_of(f, away, K);
        }

        __device__ inline int neighbour_state_of(const Dev& d, const CellDev& c, int p, int s, int r) {
            const long gp = c.pt0 + p, gr = c.pt0 + r;
            if (d.p_uniform[gr]) {
                return d.p_lfirst[gr];
            }
            const bool box = d.p_box[gp] != 0;
            const Fr own = frame_of(d, gp);
            V3 toward = box ? V3{0.0f, 0.0f, 1.0f} : own.m;
            if (!d.p_uniform[gp]) {
                const int K = c.K, KK = c.K * c.K;
                const float inv = 1.0f / static_cast<float>(K);
                const int local = s % KK;
                const V2 centre{(static_cast<float>(local % K) + 0.5f) * inv,
                                (static_cast<float>(local / K) + 0.5f) * inv};
                const Fr up{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                const Fr down{{1.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}};
                toward = square_direction(box ? (s < KK ? up : down) : own, centre);
            }
            return leaving_state_of(d, c, r, toward);
        }

        // ---- the products B S: records, key, sort, sum by segment ----

        __global__ void pair_count_kernel(Dev d, int* count) {
            const long p = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (p >= d.narr) {
                return;
            }
            const int g = d.arr_col[p];
            const CellDev& c = d.cell[d.col_cell[g]];
            const int ga = c.st0 + d.arr_idx[p];
            count[p] = g - c.col0 < c.nin ? d.mx_len[ga] : d.mz_len[ga];
        }

        // The records of the pairs p0 .. p0 + np - 1, written from r0 (the offset of the first) on.
        __global__ void pair_fill_kernel(Dev d, const int* offset, long p0, long np, long r0, unsigned long long* key,
                                         int* index, float* value) {
            const long q = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (q >= np) {
                return;
            }
            const long p = p0 + q;
            const int g = d.arr_col[p];
            const CellDev& c = d.cell[d.col_cell[g]];
            const bool in = g - c.col0 < c.nin;
            const int ga = c.st0 + d.arr_idx[p];
            const int len = in ? d.mx_len[ga] : d.mz_len[ga];
            const int start = in ? d.mx_start[ga] : d.mz_start[ga];
            const int* rows = in ? d.mx_l : d.mz_l;
            const float* b = in ? d.mx_b : d.mz_b;
            const float t = d.arr_tau[p];
            for (int j = 0; j < len; ++j) {
                const long r = offset[p] - r0 + j;
                key[r] = (static_cast<unsigned long long>(g) << d.rowbits) |
                         static_cast<unsigned long long>(rows[start + j]);
                index[r] = static_cast<int>(r);
                value[3 * r] = t * b[3 * (start + j)];
                value[3 * r + 1] = t * b[3 * (start + j) + 1];
                value[3 * r + 2] = t * b[3 * (start + j) + 2];
            }
        }

        __global__ void head_kernel(const unsigned long long* key, long n, int* head) {
            const long r = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (r < n) {
                head[r] = r == 0 || key[r] != key[r - 1] ? 1 : 0;
            }
        }

        // One thread a segment: the terms of an entry added in the order the records were made (the sort is stable).
        __global__ void segment_sum_kernel(const unsigned long long* key, const int* index, const float* value,
                                           const int* head, const int* seg, long n, int rowbits, int* row, int* col,
                                           float* out) {
            const long r = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (r >= n || head[r] == 0) {
                return;
            }
            float x = 0.0f, y = 0.0f, z = 0.0f;
            for (long q = r; q < n && key[q] == key[r]; ++q) {
                const long v = index[q];
                x = x + value[3 * v];
                y = y + value[3 * v + 1];
                z = z + value[3 * v + 2];
            }
            const int s = seg[r];
            row[s] = static_cast<int>(key[r] & ((1ULL << rowbits) - 1ULL));
            col[s] = static_cast<int>(key[r] >> rowbits);
            out[3 * s] = x;
            out[3 * s + 1] = y;
            out[3 * s + 2] = z;
        }

        __global__ void range_kernel(Dev d, const int* col, long nseg, int* range) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i > 2 * d.C) {
                return;
            }
            int bound;
            if (i == 2 * d.C) {
                bound = static_cast<int>(d.ncol);
            } else {
                const CellDev& c = d.cell[i / 2];
                bound = c.col0 + (i % 2 == 0 ? 0 : c.nin);
            }
            long lo = 0, hi = nseg;
            while (lo < hi) {
                const long mid = (lo + hi) / 2;
                if (col[mid] < bound) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            range[i] = static_cast<int>(lo);
        }

        // The column of the block (an in-entry, or a leaving state) from the batch's column.
        __device__ inline int local_column(const Dev& d, int g) {
            const CellDev& c = d.cell[d.col_cell[g]];
            const int lc = g - c.col0;
            return lc < c.nin ? lc : lc - c.nin;
        }

        __global__ void localise_kernel(Dev d, int* col, long nseg) {
            const long s = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (s < nseg) {
                col[s] = local_column(d, col[s]);
            }
        }

        __global__ void emit_arrive_kernel(Dev d, int* col_local, float* mom) {
            const long p = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (p >= d.narr) {
                return;
            }
            col_local[p] = local_column(d, d.arr_col[p]);
            for (int q = 0; q < 5; ++q) {
                mom[5 * p + q] = d.arr_mom[5 * p + q];
            }
        }

        __global__ void emit_out_kernel(Dev d, int* col_local, float* val3, float* mom) {
            const long p = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (p >= d.nout) {
                return;
            }
            col_local[p] = local_column(d, d.out_col[p]);
            const float t = d.out_tau[p];
            val3[3 * p] = t;
            val3[3 * p + 1] = t;
            val3[3 * p + 2] = t;
            for (int q = 0; q < 5; ++q) {
                mom[5 * p + q] = d.out_mom[5 * p + q];
            }
        }

        // One thread an in-entry: the first rays R = sum over its arrivals of tau * the arriving state's first rays.
        __global__ void first_rays_kernel(Dev d, float* out) {
            const int g = blockIdx.x * blockDim.x + threadIdx.x;
            if (g >= d.ncol) {
                return;
            }
            const CellDev& c = d.cell[d.col_cell[g]];
            const int lc = g - c.col0;
            if (lc >= c.nin) {
                return;
            }
            float x = 0.0f, y = 0.0f, z = 0.0f;
            for (int k = d.arr_start[g]; k < d.arr_start[g] + d.arr_len[g]; ++k) {
                const float t = d.arr_tau[k];
                const long a = c.st0 + d.arr_idx[k];
                x = x + t * d.first_rays[3 * a];
                y = y + t * d.first_rays[3 * a + 1];
                z = z + t * d.first_rays[3 * a + 2];
            }
            const long o = c.in0 + lc;
            out[3 * o] = x;
            out[3 * o + 1] = y;
            out[3 * o + 2] = z;
        }

        __global__ void arrival_kernel(Dev d, float* area, unsigned char* uniform, float* albedo, int* leaving_of) {
            const long ga = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (ga >= d.nst) {
                return;
            }
            const CellDev& c = d.cell[d.st_cell[ga]];
            const int a = static_cast<int>(ga) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, a);
            const long gp = c.pt0 + p;
            area[ga] = d.p_measure[gp];
            uniform[ga] = d.p_uniform[gp];
            const V3 b = albedo_of(d, c, a, d.p_uniform[gp] != 0);
            albedo[3 * ga] = b.x;
            albedo[3 * ga + 1] = b.y;
            albedo[3 * ga + 2] = b.z;
            leaving_of[ga] = d.p_lfirst[gp] + (a - d.p_lfirst[gp]);
        }

        __global__ void leaving_kernel(Dev d, float* priv, unsigned char* by_law) {
            const long gl = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gl >= d.nst) {
                return;
            }
            const int ci = d.st_cell[gl];
            const CellDev& c = d.cell[ci];
            const int l = static_cast<int>(gl) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, l);
            const long gp = c.pt0 + p;
            const float nu = d.col_nu[c.col0 + c.nin + l];
            const bool uniform = d.p_uniform[gp] != 0;
            const V3 b = uniform ? albedo_of(d, c, d.p_lfirst[gp] + (l - d.p_lfirst[gp]), true) : V3{1.0f, 1.0f, 1.0f};
            priv[3 * gl] = b.x * nu;
            priv[3 * gl + 1] = b.y * nu;
            priv[3 * gl + 2] = b.z * nu;
            if (!uniform) {
                by_law[ci] = 1;
            }
        }

        __global__ void in_entry_kernel(Dev d, float* in_nu, float* gap) {
            const long gi = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gi >= d.nin) {
                return;
            }
            const CellDev& c = d.cell[d.in_cell[gi]];
            const int i = static_cast<int>(gi) - c.in0;
            const float nu = d.col_nu[c.col0 + i];
            const float own = d.in_measure[gi];
            in_nu[gi] = nu;
            gap[gi] = ::fabsf(nu - own) / own;
        }

        // The largest and the mean (added in the entries' order, as the host does) of the gaps, a thread a cell.
        __global__ void gap_reduce_kernel(Dev d, const float* gap, float* largest, float* mean) {
            const int ci = blockIdx.x * blockDim.x + threadIdx.x;
            if (ci >= d.C) {
                return;
            }
            const CellDev& c = d.cell[ci];
            float top = 0.0f, sum = 0.0f;
            const int divisor = c.nin > 1 ? c.nin : 1;
            for (int i = 0; i < c.nin; ++i) {
                const float g = gap[c.in0 + i];
                top = top < g ? g : top;
                sum += g / static_cast<float>(divisor);
            }
            largest[ci] = top;
            mean[ci] = sum;
        }

        __global__ void source_kernel(Dev d, float* source, unsigned char* emits) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npatch) {
                return;
            }
            const int ci = d.patch_cell[gp];
            const CellDev& c = d.cell[ci];
            const float ex = d.p_emitted[3 * gp], ey = d.p_emitted[3 * gp + 1], ez = d.p_emitted[3 * gp + 2];
            if (d.p_uniform[gp] && (ex > 0.0f || ey > 0.0f || ez > 0.0f)) {
                const float flux = PI_F * d.p_measure[gp];
                const long at = c.st0 + d.p_lfirst[gp];
                source[3 * at] = ex * flux;
                source[3 * at + 1] = ey * flux;
                source[3 * at + 2] = ez * flux;
                emits[ci] = 1;
            }
        }

        // ---- the correction ----

        // A piece's centre (the polygons' vertices averaged by area), its width and its reach, in lengths of the face's
        // own axes (formula_correction.cpp, shape_of).
        __global__ void piece_shape_kernel(Dev d, float* shape) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npiece) {
                return;
            }
            const CellDev& c = d.cell[d.piece_cell[gp]];
            const long gf = c.fc0 + d.pc_face[gp];
            const V3 eu = load3(d.f_eu, gf), ev = load3(d.f_ev, gf);
            const float sx = ::sqrtf(dot3(eu, eu)), sy = ::sqrtf(dot3(ev, ev));
            float total = 0.0f, cx = 0.0f, cy = 0.0f;
            const float big = FLT_MAX;
            float lox = big, loy = big, hix = -big, hiy = -big;
            for (int k = 0; k < d.pc_poly_len[gp]; ++k) {
                const long poly = d.pc_poly_start[gp] + k;
                const int n = d.poly_vtx_len[poly];
                if (n < 3) {
                    continue;
                }
                const float* v = d.vtx + 2L * d.poly_vtx_start[poly];
                float s = 0.0f;
                for (int i = 1; i + 1 < n; ++i) {
                    const float ax = v[2 * i] - v[0], ay = v[2 * i + 1] - v[1];
                    const float bx = v[2 * (i + 1)] - v[0], by = v[2 * (i + 1) + 1] - v[1];
                    s += ax * by - ay * bx;
                }
                const float a = ::fabsf(0.5f * s);
                float px = 0.0f, py = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float w = 1.0f / static_cast<float>(n);
                    const float vx = v[2 * i] * sx, vy = v[2 * i + 1] * sy;
                    px = px + w * vx;
                    py = py + w * vy;
                    lox = vx < lox ? vx : lox;
                    loy = vy < loy ? vy : loy;
                    hix = hix < vx ? vx : hix;
                    hiy = hiy < vy ? vy : hiy;
                }
                cx = cx + a * px;
                cy = cy + a * py;
                total += a;
            }
            float* o = shape + 6 * gp;
            o[0] = o[1] = o[2] = o[3] = o[4] = o[5] = 0.0f;
            if (total > 0.0f) {
                const float inv = 1.0f / total;
                const float mx = inv * cx, my = inv * cy;
                o[0] = mx;
                o[1] = my;
                o[2] = hix - lox;
                o[3] = hiy - loy;
                const float r0 = hix - mx, r1 = mx - lox, r2 = hiy - my, r3 = my - loy;
                o[4] = r0 < r1 ? r1 : r0;
                o[5] = r2 < r3 ? r3 : r2;
            }
        }

        struct CentreOf {
            const float* shape;
            long base;
            __device__ V2 operator()(int piece) const {
                return {shape[6 * (base + piece)], shape[6 * (base + piece) + 1]};
            }
        };

        // One thread an in-entry: the stencils of its four axes, its widths and reaches.
        __global__ void in_stencil_kernel(Dev d, const float* shape, StencilD* stencil, float* width, float* reach) {
            const long gi = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gi >= d.nin) {
                return;
            }
            const CellDev& c = d.cell[d.in_cell[gi]];
            const int e = static_cast<int>(gi) - c.in0;
            for (int a = 0; a < 4; ++a) {
                stencil[4 * gi + a] = {-1, -1, 0.0f, 0.0f};
                width[4 * gi + a] = 0.0f;
                reach[4 * gi + a] = 0.0f;
            }
            const int p = d.in_piece[gi];
            const int k = d.in_square[gi];
            const int K = c.K, KK = c.K * c.K;
            const long gp = c.pc0 + p;
            if (d.in_gcount[gp] != KK) {
                return;
            }
            const int nb0 = d.pc_nb_start[gp], nbn = d.pc_nb_len[gp];
            const Slots sl = stencil_slots(
                nbn, [&](int j) { return d.pn_piece[nb0 + j]; }, [&](int j) { return d.pn_length[nb0 + j]; },
                [&](int q) { return d.in_gcount[c.pc0 + q]; }, KK, CentreOf{shape, c.pc0}, p);
            const float inv = 1.0f / static_cast<float>(K);
            for (int axis = 0; axis < 2; ++axis) {
                if (sl.lo[axis] >= 0) {
                    stencil[4 * gi + axis].lo = d.in_gfirst[c.pc0 + sl.lo[axis]] + k;
                    stencil[4 * gi + axis].d_lo = sl.d_lo[axis];
                }
                if (sl.hi[axis] >= 0) {
                    stencil[4 * gi + axis].hi = d.in_gfirst[c.pc0 + sl.hi[axis]] + k;
                    stencil[4 * gi + axis].d_hi = sl.d_hi[axis];
                }
            }
            const int iu = k % K, iv = k / K;
            for (int axis = 0; axis < 2; ++axis) {
                const int i = axis == 0 ? iu : iv;
                const int step = axis == 0 ? 1 : K;
                StencilD& s = stencil[4 * gi + 2 + axis];
                if (i > 0) {
                    s.lo = e - step;
                    s.d_lo = inv;
                }
                if (i < K - 1) {
                    s.hi = e + step;
                    s.d_hi = inv;
                }
            }
            const float* sh = shape + 6 * gp;
            width[4 * gi] = sh[2];
            width[4 * gi + 1] = sh[3];
            width[4 * gi + 2] = inv;
            width[4 * gi + 3] = inv;
            reach[4 * gi] = sh[4];
            reach[4 * gi + 1] = sh[5];
            reach[4 * gi + 2] = 0.5f * inv;
            reach[4 * gi + 3] = 0.5f * inv;
        }

        // One thread a patch: its width and its reach along the three spatial axes.
        __global__ void patch_extent_kernel(Dev d, float* width, float* reach) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npatch) {
                return;
            }
            float w[3] = {0.0f, 0.0f, 0.0f}, r[3] = {0.0f, 0.0f, 0.0f};
            if (d.p_box[gp]) {
                for (int a = 0; a < 3; ++a) {
                    w[a] = d.p_extent[3 * gp + a];
                    r[a] = 0.5f * w[a];
                }
            } else {
                const Fr f = frame_of(d, gp);
                float lo[2] = {FLT_MAX, FLT_MAX}, hi[2] = {-FLT_MAX, -FLT_MAX};
                for (int k = 0; k < d.p_pv_len[gp]; ++k) {
                    const V3 v = load3(d.p_pv, d.p_pv_start[gp] + k);
                    const float t[2] = {dot3(v, f.t1), dot3(v, f.t2)};
                    for (int a = 0; a < 2; ++a) {
                        lo[a] = t[a] < lo[a] ? t[a] : lo[a];
                        hi[a] = hi[a] < t[a] ? t[a] : hi[a];
                    }
                }
                w[0] = hi[0] - lo[0];
                w[1] = hi[1] - lo[1];
                const V3 cen = load3(d.p_centroid, gp);
                const float centre[2] = {dot3(cen, f.t1), dot3(cen, f.t2)};
                for (int a = 0; a < 2; ++a) {
                    const float x = hi[a] - centre[a], y = centre[a] - lo[a];
                    r[a] = x < y ? y : x;
                }
            }
            for (int a = 0; a < 3; ++a) {
                width[3 * gp + a] = w[a];
                reach[3 * gp + a] = r[a];
            }
        }

        // One thread a patch: by axis and side the nearest neighbour whose centroid lies on that side, the axis being
        // the one its offset is largest along.
        __global__ void patch_best_kernel(Dev d, int* best, float* spacing) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npatch) {
                return;
            }
            const CellDev& c = d.cell[d.patch_cell[gp]];
            const int p = static_cast<int>(gp) - c.pt0;
            const bool box = d.p_box[gp] != 0;
            const int na = box ? 3 : 2;
            V3 axis[3];
            if (box) {
                axis[0] = {1.0f, 0.0f, 0.0f};
                axis[1] = {0.0f, 1.0f, 0.0f};
                axis[2] = {0.0f, 0.0f, 1.0f};
            } else {
                const Fr f = frame_of(d, gp);
                axis[0] = f.t1;
                axis[1] = f.t2;
            }
            int b[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
            float sp[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            float nearest[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            const V3 me = load3(d.p_centroid, gp);
            for (int j = 0; j < d.p_nb_len[gp]; ++j) {
                const int r = d.p_nb[d.p_nb_start[gp] + j];
                if (r == p) {
                    continue;
                }
                const V3 other = load3(d.p_centroid, c.pt0 + r);
                const V3 dd{other.x - me.x, other.y - me.y, other.z - me.z};
                int a = 0;
                for (int q = 1; q < na; ++q) {
                    if (::fabsf(dot3(dd, axis[q])) > ::fabsf(dot3(dd, axis[a]))) {
                        a = q;
                    }
                }
                const float along = dot3(dd, axis[a]);
                if (along == 0.0f) {
                    continue;
                }
                const int side = along < 0.0f ? 0 : 1;
                const float dist = ::sqrtf(dot3(dd, dd));
                if (b[a][side] < 0 || dist < nearest[a][side]) {
                    b[a][side] = r;
                    nearest[a][side] = dist;
                    sp[a][side] = ::fabsf(along);
                }
            }
            for (int a = 0; a < 3; ++a) {
                for (int s = 0; s < 2; ++s) {
                    best[6 * gp + 2 * a + s] = b[a][s];
                    spacing[6 * gp + 2 * a + s] = sp[a][s];
                }
            }
        }

        // One thread a leaving state: its row of the product `neighbours` and the correction's stencil, width, reach
        // and measure from it.
        __global__ void state_kernel(Dev d, const int* best, const float* spacing, const float* pwidth,
                                     const float* preach, float* nbt, StencilD* stencil, float* width, float* reach,
                                     float* nu_l) {
            const long gl = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gl >= d.nst) {
                return;
            }
            const CellDev& c = d.cell[d.st_cell[gl]];
            const int l = static_cast<int>(gl) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, l);
            const long gp = c.pt0 + p;
            const int s = l - d.p_lfirst[gp];
            const int K = c.K, KK = c.K * c.K;
            const float inv = 1.0f / static_cast<float>(K);
            const bool box = d.p_box[gp] != 0, uniform = d.p_uniform[gp] != 0;
            float* row = nbt + 6L * AXES * gl;  // 2 colours (3 floats) an axis
            for (int a = 0; a < AXES; ++a) {
                row[6 * a] = -1.0f;
                row[6 * a + 1] = -1.0f;
                row[6 * a + 2] = 0.0f;
                row[6 * a + 3] = 0.0f;
                row[6 * a + 4] = 0.0f;
                row[6 * a + 5] = 0.0f;
            }
            const auto put = [&](int axis, int side, int unknown, float space) {
                row[6 * axis + (side < 0 ? 0 : 1)] = static_cast<float>(unknown);
                row[6 * axis + 3 + (side < 0 ? 0 : 1)] = space;
            };
            const int na = box ? 3 : 2;
            for (int a = 0; a < na; ++a) {
                for (int side = 0; side < 2; ++side) {
                    const int r = best[6 * gp + 2 * a + side];
                    if (r < 0) {
                        continue;
                    }
                    const int q = neighbour_state_of(d, c, p, s, r);
                    if (q >= 0) {
                        put(a, side == 0 ? -1 : 1, q, spacing[6 * gp + 2 * a + side]);
                    }
                }
            }
            if (!uniform) {
                const int local = s % KK, iu = local % K, iv = local / K;
                const int base = s - local;
                const int first = d.p_lfirst[gp] + base;
                if (iu > 0) {
                    put(3, -1, first + local - 1, inv);
                }
                if (iu + 1 < K) {
                    put(3, 1, first + local + 1, inv);
                }
                if (iv > 0) {
                    put(4, -1, first + local - K, inv);
                }
                if (iv + 1 < K) {
                    put(4, 1, first + local + K, inv);
                }
            }
            for (int a = 0; a < AXES; ++a) {
                stencil[AXES * gl + a] = {static_cast<int>(::lroundf(row[6 * a])),
                                          static_cast<int>(::lroundf(row[6 * a + 1])), row[6 * a + 3], row[6 * a + 4]};
            }
            for (int a = 0; a < 3; ++a) {
                width[AXES * gl + a] = pwidth[3 * gp + a];
                reach[AXES * gl + a] = preach[3 * gp + a];
            }
            width[AXES * gl + 3] = width[AXES * gl + 4] = uniform ? 0.0f : inv;
            reach[AXES * gl + 3] = reach[AXES * gl + 4] = uniform ? 0.0f : 0.5f * inv;
            const float area = d.p_area[gp];
            nu_l[gl] = box ? (uniform ? area : area / static_cast<float>(2 * KK))
                           : PI_F * (uniform ? area : area / static_cast<float>(KK));
        }

        // One thread a patch (not a box): the least-squares fit's coefficients over its neighbours, at the neighbours'
        // slots.
        __global__ void patch_fit_kernel(Dev d, float* fit) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npatch || d.p_box[gp]) {
                return;
            }
            const CellDev& c = d.cell[d.patch_cell[gp]];
            const int p = static_cast<int>(gp) - c.pt0;
            const Fr f = frame_of(d, gp);
            const V3 me = load3(d.p_centroid, gp);
            const int n0 = d.p_nb_start[gp], n = d.p_nb_len[gp];
            float a00 = 0.0f, a01 = 0.0f, a11 = 0.0f;
            for (int j = 0; j < n; ++j) {
                const int r = d.p_nb[n0 + j];
                if (r == p || d.p_box[c.pt0 + r]) {
                    continue;
                }
                const V3 o = load3(d.p_centroid, c.pt0 + r);
                const V3 dd{o.x - me.x, o.y - me.y, o.z - me.z};
                const float x = dot3(dd, f.t1), y = dot3(dd, f.t2);
                a00 += x * x;
                a01 += x * y;
                a11 += y * y;
            }
            const float tr = a00 + a11, det = a00 * a11 - a01 * a01;
            const float q = 0.25f * tr * tr - det;
            const float disc = ::sqrtf(0.0f < q ? q : 0.0f);
            const float l1 = 0.5f * tr + disc, l2 = 0.5f * tr - disc;
            float e1x = 0.0f, e1y = 0.0f;
            const bool have = l1 > 0.0f;
            if (have) {
                e1x = l1 - a11;
                e1y = a01;
                const float ax = a01, ay = l1 - a00;
                if (ax * ax + ay * ay > e1x * e1x + e1y * e1y) {
                    e1x = ax;
                    e1y = ay;
                }
                const float n1 = ::sqrtf(e1x * e1x + e1y * e1y);
                if (!(n1 > 0.0f)) {
                    e1x = 1.0f;
                    e1y = 0.0f;
                } else {
                    e1x = e1x / n1;
                    e1y = e1y / n1;
                }
            }
            const float e2x = -e1y, e2y = e1x;
            for (int j = 0; j < n; ++j) {
                const int r = d.p_nb[n0 + j];
                float* o = fit + 4L * (n0 + j);
                if (r == p || d.p_box[c.pt0 + r]) {
                    o[0] = o[1] = o[2] = o[3] = 0.0f;
                    continue;
                }
                const V3 other = load3(d.p_centroid, c.pt0 + r);
                const V3 dd{other.x - me.x, other.y - me.y, other.z - me.z};
                const float x = dot3(dd, f.t1), y = dot3(dd, f.t2);
                float c0 = 0.0f, c1 = 0.0f;
                if (have) {
                    const float b1 = e1x * x + e1y * y;
                    c0 += e1x * b1 / l1;
                    c1 += e1y * b1 / l1;
                    if (l2 > SLOPE_FLOOR * l1) {
                        const float b2 = e2x * x + e2y * y;
                        c0 += e2x * b2 / l2;
                        c1 += e2y * b2 / l2;
                    }
                }
                o[0] = c0;
                o[1] = c1;
                o[2] = x;
                o[3] = y;
            }
        }

        // One thread a leaving state of a patch (not a box): the neighbours' states that carry the fit.
        __global__ void state_fit_kernel(Dev d, const float* fit, int* count, int* qs, float* cs) {
            const long gl = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gl >= d.nst) {
                return;
            }
            const CellDev& c = d.cell[d.st_cell[gl]];
            const int l = static_cast<int>(gl) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, l);
            const long gp = c.pt0 + p;
            count[gl] = 0;
            if (d.p_box[gp]) {
                return;
            }
            const int s = l - d.p_lfirst[gp];
            const int n0 = d.p_nb_start[gp], n = d.p_nb_len[gp];
            int m = 0;
            for (int j = 0; j < n; ++j) {
                const int r = d.p_nb[n0 + j];
                if (r == p || d.p_box[c.pt0 + r]) {
                    continue;
                }
                const int q = neighbour_state_of(d, c, p, s, r);
                if (q >= 0) {
                    const long at = d.st_fit_off[gl] + m;
                    qs[at] = q;
                    for (int u = 0; u < 4; ++u) {
                        cs[4 * at + u] = fit[4L * (n0 + j) + u];
                    }
                    ++m;
                }
            }
            count[gl] = m;
        }

        // The error of the lines' first moment: the largest |mean place - exact mean place| over the element's width,
        // by cell.
        __global__ void residual_kernel(Dev d, const float* in_width, const float* l_width, int* cell_max) {
            const long g = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (g >= d.ncol) {
                return;
            }
            const int ci = d.col_cell[g];
            const CellDev& c = d.cell[ci];
            const int lc = static_cast<int>(g) - c.col0;
            const bool in = lc < c.nin;
            const float nu = d.col_nu[g];
            if (!(nu > 0.0f)) {
                return;
            }
            const int axes = in ? 4 : AXES;
            float top = 0.0f;
            for (int q = 0; q < axes; ++q) {
                const float w =
                    in ? in_width[4L * (c.in0 + lc) + q] : l_width[AXES * static_cast<long>(c.st0 + lc - c.nin) + q];
                if (w > 0.0f) {
                    const float v = ::fabsf(d.col_mean[5 * g + q] - d.col_exact[5 * g + q]) / w;
                    if (v == v) {
                        top = top < v ? v : top;
                    }
                }
            }
            atomicMax(cell_max + ci, __float_as_int(top));
        }

        // ---- the locator ----

        __global__ void loc_key_kernel(Dev d, unsigned int* key, int* piece) {
            const long gp = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (gp >= d.npiece) {
                return;
            }
            const CellDev& c = d.cell[d.piece_cell[gp]];
            const long gf = c.fc0 + d.pc_face[gp];
            key[gp] = static_cast<unsigned int>(d.f_grid0[gf] + d.pc_iu[gp] + d.f_nu[gf] * d.pc_iv[gp]);
            piece[gp] = static_cast<int>(gp);
        }

        // first[g] = the position of the first sorted piece whose grid cell is >= g (one more cell than the grid has).
        __global__ void loc_first_kernel(const unsigned int* key, long n, long cells, int* first) {
            const long t = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (t >= n) {
                return;
            }
            const long prev = t == 0 ? -1 : static_cast<long>(key[t - 1]);
            for (long g = prev + 1; g <= static_cast<long>(key[t]); ++g) {
                if (t == 0 || g > prev) {
                    first[g] = static_cast<int>(t);
                }
            }
            if (t == n - 1) {
                for (long g = static_cast<long>(key[t]) + 1; g <= cells; ++g) {
                    first[g] = static_cast<int>(n);
                }
            }
        }

        __global__ void find_kernel(Dev d, LocView view, const int* face, const float* st, const float* w, int* result,
                                    unsigned char* side, long n) {
            const long q = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (q >= n) {
                return;
            }
            bool out = false;
            result[q] =
                locate_find(view, face[q], st[2 * q], st[2 * q + 1], {w[3 * q], w[3 * q + 1], w[3 * q + 2]}, &out, 0);
            side[q] = out ? 1 : 0;
        }

        // ---- the cells' owners, and the device-fed entry's conversion of tau's product ----

        __device__ inline int cell_first(const CellDev& c, int field) {
            switch (field) {
                case 0:
                    return c.col0;
                case 1:
                    return c.st0;
                case 2:
                    return c.in0;
                case 3:
                    return c.pc0;
                default:
                    return c.pt0;
            }
        }

        // The cell of each item of a list: the last cell whose first item is not after it.
        __global__ void owner_kernel(const CellDev* cell, int C, int field, long n, int* out) {
            const long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (i >= n) {
                return;
            }
            int lo = 0, hi = C;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (cell_first(cell[mid], field) <= i) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            out[i] = lo - 1;
        }

        // The column of each record of the arrivals and of the exits.
        __global__ void record_column_kernel(Dev d, int* arr_col, int* out_col) {
            const long g = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (g >= d.ncol) {
                return;
            }
            for (int j = 0; j < d.arr_len[g]; ++j) {
                arr_col[d.arr_start[g] + j] = static_cast<int>(g);
            }
            for (int j = 0; j < d.out_len[g]; ++j) {
                out_col[d.out_start[g] + j] = static_cast<int>(g);
            }
        }

        struct TauD {
            long nodes, nlaw;
            const int *slot_start, *slot_dest;
            const float *slot_tau, *slot_mom, *node_exact, *node_mean;
            const unsigned char* node_active;
            const float *node_exact_xy, *arrived, *arrived_x, *arrived_z, *albedo, *rays;
            const TauLawD* law;
        };

        __device__ inline int law_lower(const TauLawD* law, long n, int from_entry, int a) {
            long lo = 0, hi = n;
            while (lo < hi) {
                const long mid = (lo + hi) / 2;
                const TauLawD& r = law[mid];
                if (r.from_entry < from_entry || (r.from_entry == from_entry && r.a < a)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return static_cast<int>(lo);
        }

        // A thread a column (tau's node): how many of its slots are arrivals and how many exits, its measure, its mean
        // and the exact mean.
        __global__ void convert_count_kernel(Dev d, TauD t, int* arr_len, int* out_len, float* col_nu, float* col_mean,
                                             float* col_exact) {
            const long g = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (g >= d.ncol) {
                return;
            }
            const CellDev& c = d.cell[d.col_cell[g]];
            const int s = static_cast<int>(g) - c.col0;
            const long gn = c.tn0 + s;
            int na = 0, no = 0;
            for (int k = t.slot_start[gn]; k < t.slot_start[gn + 1]; ++k) {
                if (t.slot_dest[k] < c.nl) {
                    ++na;
                } else {
                    ++no;
                }
            }
            arr_len[g] = na;
            out_len[g] = no;
            const float e = t.node_exact[gn];
            col_nu[g] = e > 0.0f ? e : 0.0f;
            for (int q = 0; q < 5; ++q) {
                col_mean[5 * g + q] = e > 0.0f ? t.node_mean[5 * gn + q] : 0.0f;
                col_exact[5 * g + q] = 0.0f;
            }
            if (e > 0.0f && s < c.nin && t.node_active[gn]) {
                col_exact[5 * g] = t.node_exact_xy[2 * gn];
                col_exact[5 * g + 1] = t.node_exact_xy[2 * gn + 1];
            }
        }

        // A thread a column: its slots split, in their order, into the arrivals and the exits.
        __global__ void convert_scatter_kernel(Dev d, TauD t, int* arr_idx, float* arr_tau, float* arr_mom,
                                               int* out_idx, float* out_tau, float* out_mom) {
            const long g = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (g >= d.ncol) {
                return;
            }
            const CellDev& c = d.cell[d.col_cell[g]];
            const long gn = c.tn0 + (static_cast<int>(g) - c.col0);
            long ia = d.arr_start[g], io = d.out_start[g];
            for (int k = t.slot_start[gn]; k < t.slot_start[gn + 1]; ++k) {
                const int dest = t.slot_dest[k];
                if (dest < c.nl) {
                    arr_idx[ia] = dest;
                    arr_tau[ia] = t.slot_tau[k];
                    for (int q = 0; q < 5; ++q) {
                        arr_mom[5 * ia + q] = t.slot_mom[5L * k + q];
                    }
                    ++ia;
                } else {
                    out_idx[io] = dest - c.nl;
                    out_tau[io] = t.slot_tau[k];
                    for (int q = 0; q < 5; ++q) {
                        out_mom[5 * io + q] = t.slot_mom[5L * k + q];
                    }
                    ++io;
                }
            }
        }

        // A thread an arriving state: the ranges of the law's records of its column of B_x and of B_z, and the lengths
        // of the columns.
        __global__ void convert_matrix_count_kernel(Dev d, TauD t, int* mx_len, int* mz_len, int* xs0, int* xs1,
                                                    int* zs0, int* zs1) {
            const long ga = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (ga >= d.nst) {
                return;
            }
            const CellDev& c = d.cell[d.st_cell[ga]];
            const int a = static_cast<int>(ga) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, a);
            const bool uniform = d.p_uniform[c.pt0 + p] != 0;
            const int ta = c.ta0 + a;
            xs0[ga] = law_lower(t.law, t.nlaw, 1, ta);
            xs1[ga] = law_lower(t.law, t.nlaw, 1, ta + 1);
            zs0[ga] = law_lower(t.law, t.nlaw, 0, ta);
            zs1[ga] = law_lower(t.law, t.nlaw, 0, ta + 1);
            mx_len[ga] = (uniform ? 1 : 0) + (t.arrived_x[ta] > 0.0f ? xs1[ga] - xs0[ga] : 0);
            mz_len[ga] = (uniform ? 1 : 0) + (t.arrived_z[ta] > 0.0f ? zs1[ga] - zs0[ga] : 0);
        }

        // A thread an arriving state: B of the uniform side (the albedo the lines met, or the patch's), then the law's
        // records divided by the weight that arrived, and the first rays divided by the weight from the in-entries.
        __global__ void convert_matrix_kernel(Dev d, TauD t, const int* xs0, const int* xs1, const int* zs0,
                                              const int* zs1, int* mx_l, float* mx_b, int* mz_l, float* mz_b,
                                              float* first_rays) {
            const long ga = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (ga >= d.nst) {
                return;
            }
            const CellDev& c = d.cell[d.st_cell[ga]];
            const int a = static_cast<int>(ga) - c.st0;
            const int p = owner_of(d.p_lfirst + c.pt0, c.npatch, a);
            const long gp = c.pt0 + p;
            const bool uniform = d.p_uniform[gp] != 0;
            const int ta = c.ta0 + a;
            const float ax = t.arrived_x[ta], az = t.arrived_z[ta], w = t.arrived[ta];
            long ix = d.mx_start[ga], iz = d.mz_start[ga];
            if (uniform) {
                float rx, ry, rz;
                if (w > 0.0f) {
                    const float inv = 1.0f / w;
                    rx = inv * t.albedo[3L * ta];
                    ry = inv * t.albedo[3L * ta + 1];
                    rz = inv * t.albedo[3L * ta + 2];
                } else {
                    rx = d.p_rho[3 * gp];
                    ry = d.p_rho[3 * gp + 1];
                    rz = d.p_rho[3 * gp + 2];
                }
                mx_l[ix] = d.p_lfirst[gp];
                mx_b[3 * ix] = rx;
                mx_b[3 * ix + 1] = ry;
                mx_b[3 * ix + 2] = rz;
                ++ix;
                mz_l[iz] = d.p_lfirst[gp];
                mz_b[3 * iz] = rx;
                mz_b[3 * iz + 1] = ry;
                mz_b[3 * iz + 2] = rz;
                ++iz;
            }
            if (ax > 0.0f) {
                const float inv = 1.0f / ax;
                for (int r = xs0[ga]; r < xs1[ga]; ++r) {
                    mx_l[ix] = t.law[r].l - c.tl0;
                    mx_b[3 * ix] = inv * t.law[r].v[0];
                    mx_b[3 * ix + 1] = inv * t.law[r].v[1];
                    mx_b[3 * ix + 2] = inv * t.law[r].v[2];
                    ++ix;
                }
                first_rays[3 * ga] = inv * t.rays[3L * ta];
                first_rays[3 * ga + 1] = inv * t.rays[3L * ta + 1];
                first_rays[3 * ga + 2] = inv * t.rays[3L * ta + 2];
            } else {
                first_rays[3 * ga] = first_rays[3 * ga + 1] = first_rays[3 * ga + 2] = 0.0f;
            }
            if (az > 0.0f) {
                const float inv = 1.0f / az;
                for (int r = zs0[ga]; r < zs1[ga]; ++r) {
                    mz_l[iz] = t.law[r].l - c.tl0;
                    mz_b[3 * iz] = inv * t.law[r].v[0];
                    mz_b[3 * iz + 1] = inv * t.law[r].v[1];
                    mz_b[3 * iz + 2] = inv * t.law[r].v[2];
                    ++iz;
                }
            }
        }

        // ---- the host's side of the launches ----

    }  // namespace

    struct DeviceState::Impl {
        cudaStream_t copy = nullptr;
        std::vector<cudaEvent_t> events;
        cudaMemPool_t pool = nullptr;
        bool started = false;
        // The device's context, its pool (kept: what is freed stays in it), the second stream and the events; once.
        void start(float* context_seconds) {
            if (started) {
                return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            dw::check(cudaFree(nullptr), "the device's context");
            pool = dw::kept_pool();
            dw::check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "cudaStreamCreate");
            events.resize(40);
            for (cudaEvent_t& e : events) {
                dw::check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
            }
            started = true;
            if (context_seconds != nullptr) {
                *context_seconds += std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
            }
        }
        ~Impl() {
            for (cudaEvent_t e : events) {
                cudaEventDestroy(e);
            }
            if (copy != nullptr) {
                cudaStreamDestroy(copy);
            }
        }
    };

    DeviceState::DeviceState() : impl(new Impl()) {
    }
    DeviceState::~DeviceState() = default;

    namespace {

        // The device's blocks of one call, taken from the kept pool (stream-ordered, on the default stream) and given
        // back to it at the end of the call: the next call finds them there, and so does a call that comes after
        // `reserve_device` took the same blocks.
        class Memory {
        public:
            explicit Memory(DeviceState::Impl& s) : s_(s) {}
            template <class T> T* take(std::size_t count) {
                const auto t0 = std::chrono::steady_clock::now();
                auto block = std::make_unique<dw::PoolBlock>(nullptr);
                try {
                    block->allocate(count * sizeof(T));
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("operator device: device memory: the pool cannot give ") +
                                             std::to_string(static_cast<float>(count * sizeof(T)) / 1048576.0f) +
                                             " MB (" + std::to_string(live_ >> 20) +
                                             " MB taken by this call): " + e.what());
                }
                live_ += block->size;
                T* at = reinterpret_cast<T*>(block->data);
                blocks_.push_back(std::move(block));
                alloc_ += std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
                return at;
            }
            template <class T> T* up(const Pin<T>& from) {
                T* at = take<T>(from.size());
                if (from.size() > 0) {
                    dw::check(
                        cudaMemcpyAsync(at, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, nullptr),
                        "upload");
                }
                return at;
            }
            template <class T> T* zeros(std::size_t count) {
                T* at = take<T>(count);
                dw::check(cudaMemset(at, 0, std::max<std::size_t>(count * sizeof(T), 1)), "clear");
                return at;
            }
            std::size_t live() const { return live_; }
            float alloc_seconds() const { return alloc_; }

        private:
            DeviceState::Impl& s_;
            std::vector<std::unique_ptr<dw::PoolBlock>> blocks_;
            std::size_t live_ = 0;
            float alloc_ = 0.0f;
        };

        template <class T> T value_at(const T* from, long index) {
            T v{};
            dw::check(cudaMemcpy(&v, from + index, sizeof(T), cudaMemcpyDeviceToHost), "value");
            return v;
        }

        // A synchronous copy of a whole device array into a page-locked one.
        template <class T> void fetch(Pin<T>* to, const T* from, std::size_t n) {
            to->resize(n);
            if (n > 0) {
                dw::check(cudaMemcpy(to->data(), from, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
            }
        }

        // The slice [first, first + count) (times `mult` elements an item) of a device array, copied on the copy stream
        // into the same place of a page-locked array.
        template <class T>
        void slice(DeviceState::Impl& s, Pin<T>* to, const void* from, long first, long count, long mult = 1) {
            if (count <= 0) {
                return;
            }
            dw::check(cudaMemcpyAsync(to->data() + first * mult, static_cast<const T*>(from) + first * mult,
                                      static_cast<std::size_t>(count * mult) * sizeof(T), cudaMemcpyDeviceToHost,
                                      s.copy),
                      "download slice");
        }

        // Launches timed by the device's events, summed by name.
        class Stages {
        public:
            explicit Stages(std::vector<KernelStat>* sink) : sink_(sink) {}
            void start() { dw::check(cudaEventRecord(timer_.begin), "event"); }
            void stop(const char* name) {
                dw::check(cudaGetLastError(), name);
                dw::check(cudaEventRecord(timer_.end), "event");
                dw::check(cudaEventSynchronize(timer_.end), name);
                const float ms = timer_.elapsed();
                for (KernelStat& k : *sink_) {
                    if (k.name == name) {
                        k.launches += 1;
                        k.ms += ms;
                        return;
                    }
                }
                sink_->push_back({name, 1, ms});
            }

        private:
            std::vector<KernelStat>* sink_;
            dw::Timer timer_;
        };

#define LAUNCH(name, ...)                                                                                              \
    do {                                                                                                               \
        stages.start();                                                                                                \
        __VA_ARGS__;                                                                                                   \
        stages.stop(name);                                                                                             \
    } while (0)

        void scan_sum(Memory& mem, Stages& stages, const char* name, const int* in, int* out, long n) {
            std::size_t bytes = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, static_cast<int>(n));
            int* temp = mem.take<int>((bytes + 3) / 4);
            stages.start();
            cub::DeviceScan::ExclusiveSum(temp, bytes, in, out, static_cast<int>(n));
            stages.stop(name);
        }

        // One cell's ranges in the batch's lists.
        struct Range {
            long c0, c1, a0, a1, o0, o1, s0, s1, i0, i1, g0, g1, f0, f1, p0, p1, l0, l1, q0, q1, x0, x1, z0, z1;
        };

    }  // namespace

    void size_result(BatchResult* out, const Batch& batch, long narr, long nout, long nseg, long nq) {
        out->bs_row.resize(static_cast<std::size_t>(nseg));
        out->bs_col.resize(static_cast<std::size_t>(nseg));
        out->bs_val.resize(static_cast<std::size_t>(3 * nseg));
        out->arr_col_local.resize(static_cast<std::size_t>(narr));
        out->arr_mom_out.resize(static_cast<std::size_t>(5 * narr));
        out->out_col_local.resize(static_cast<std::size_t>(nout));
        out->out_val3.resize(static_cast<std::size_t>(3 * nout));
        out->out_mom_out.resize(static_cast<std::size_t>(5 * nout));
        out->first_rays_out.resize(static_cast<std::size_t>(3 * batch.nin));
        out->in_nu.resize(static_cast<std::size_t>(batch.nin));
        out->in_stencil.resize(static_cast<std::size_t>(4 * batch.nin));
        out->in_width.resize(static_cast<std::size_t>(4 * batch.nin));
        out->in_reach.resize(static_cast<std::size_t>(4 * batch.nin));
        out->st_area.resize(static_cast<std::size_t>(batch.nst));
        out->st_albedo.resize(static_cast<std::size_t>(3 * batch.nst));
        out->st_leaving_of.resize(static_cast<std::size_t>(batch.nst));
        out->st_uniform.resize(static_cast<std::size_t>(batch.nst));
        out->priv_measure.resize(static_cast<std::size_t>(3 * batch.nst));
        out->source.resize(static_cast<std::size_t>(3 * batch.nst));
        out->nu_l.resize(static_cast<std::size_t>(batch.nst));
        out->l_stencil.resize(static_cast<std::size_t>(AXES * batch.nst));
        out->l_width.resize(static_cast<std::size_t>(AXES * batch.nst));
        out->l_reach.resize(static_cast<std::size_t>(AXES * batch.nst));
        out->nbt.resize(static_cast<std::size_t>(6L * AXES * batch.nst));
        out->fit_count.resize(static_cast<std::size_t>(batch.nst));
        out->fit_q.resize(static_cast<std::size_t>(batch.nfit));
        out->fit_c.resize(static_cast<std::size_t>(4 * batch.nfit));
        out->loc_first.resize(static_cast<std::size_t>(batch.ngrid + 1));
        out->loc_piece.resize(static_cast<std::size_t>(batch.npiece));
        out->q_result.resize(static_cast<std::size_t>(nq));
        out->q_side.resize(static_cast<std::size_t>(nq));
    }

    void run_batch(DeviceState& state, Batch& b, const TauDeviceProduct* tau, BatchResult* out, long max_records,
                   std::vector<KernelStat>* kernel_stats, DeviceTimes* times, DeviceCounts* counts,
                   const std::function<void(int, int)>& on_cells) {
        using Clock = std::chrono::steady_clock;
        const auto seconds = [](Clock::time_point t) { return std::chrono::duration<float>(Clock::now() - t).count(); };
        DeviceState::Impl& S = *state.impl;
        S.start(&times->context);
        Memory mem(S);
        Stages stages(kernel_stats);
        auto t0 = Clock::now();
        const long C = b.cells;
        Dev d{};
        d.C = static_cast<int>(C);
        d.ncol = b.ncol;
        d.nin = b.nin;
        d.nst = b.nst;
        d.npiece = b.npiece;
        d.npatch = b.npatch;
        d.nface = b.nface;
        int colbits = 1;
        while ((1L << colbits) < b.ncol + 1) {
            ++colbits;
        }
        int rowbits = 1;
        while ((1L << rowbits) < static_cast<long>(b.max_state) + 1) {
            ++rowbits;
        }
        d.rowbits = rowbits;
        if (colbits + rowbits > 64) {
            throw std::runtime_error("operator device: the key of a record does not fit 64 bits");
        }
        // ---- up: the host's tables (and, host-fed, tau's)
        d.cell = mem.up(b.cell);
        d.p_lfirst = mem.up(b.p_lfirst);
        d.p_uniform = reinterpret_cast<const unsigned char*>(mem.up(b.p_uniform));
        d.p_box = reinterpret_cast<const unsigned char*>(mem.up(b.p_box));
        d.p_area = mem.up(b.p_area);
        d.p_measure = mem.up(b.p_measure);
        d.p_emitted = mem.up(b.p_emitted);
        d.p_frame = mem.up(b.p_frame);
        d.p_centroid = mem.up(b.p_centroid);
        d.p_extent = mem.up(b.p_extent);
        d.p_rho = mem.up(b.p_rho);
        d.p_nb_start = mem.up(b.p_nb_start);
        d.p_nb_len = mem.up(b.p_nb_len);
        d.p_nb = mem.up(b.p_nb);
        d.p_pv_start = mem.up(b.p_pv_start);
        d.p_pv_len = mem.up(b.p_pv_len);
        d.p_pv = mem.up(b.p_pv);
        d.st_fit_off = mem.up(b.st_fit_off);
        d.in_piece = mem.up(b.in_piece);
        d.in_square = mem.up(b.in_square);
        d.in_measure = mem.up(b.in_measure);
        d.in_gfirst = mem.up(b.in_gfirst);
        d.in_gcount = mem.up(b.in_gcount);
        d.out_gfirst = mem.up(b.out_gfirst);
        d.out_gcount = mem.up(b.out_gcount);
        d.pc_face = mem.up(b.pc_face);
        d.pc_iu = mem.up(b.pc_iu);
        d.pc_iv = mem.up(b.pc_iv);
        d.pc_poly_start = mem.up(b.pc_poly_start);
        d.pc_poly_len = mem.up(b.pc_poly_len);
        d.pc_nb_start = mem.up(b.pc_nb_start);
        d.pc_nb_len = mem.up(b.pc_nb_len);
        d.poly_vtx_start = mem.up(b.poly_vtx_start);
        d.poly_vtx_len = mem.up(b.poly_vtx_len);
        d.vtx = mem.up(b.vtx);
        d.pn_piece = mem.up(b.pn_piece);
        d.pn_length = mem.up(b.pn_length);
        d.f_eu = mem.up(b.f_eu);
        d.f_ev = mem.up(b.f_ev);
        d.f_lo = mem.up(b.f_lo);
        d.f_hi = mem.up(b.f_hi);
        d.f_frame = mem.up(b.f_frame);
        d.f_nu = mem.up(b.f_nu);
        d.f_nv = mem.up(b.f_nv);
        d.f_grid0 = mem.up(b.f_grid0);
        const int* q_face = mem.up(b.q_face);
        const float* q_st = mem.up(b.q_st);
        const float* q_w = mem.up(b.q_w);
        if (tau == nullptr) {
            d.arr_start = mem.up(b.arr_start);
            d.arr_len = mem.up(b.arr_len);
            d.out_start = mem.up(b.out_start);
            d.out_len = mem.up(b.out_len);
            d.arr_idx = mem.up(b.arr_idx);
            d.out_idx = mem.up(b.out_idx);
            d.arr_tau = mem.up(b.arr_tau);
            d.out_tau = mem.up(b.out_tau);
            d.arr_mom = mem.up(b.arr_mom);
            d.out_mom = mem.up(b.out_mom);
            d.col_nu = mem.up(b.col_nu);
            d.col_mean = mem.up(b.col_mean);
            d.col_exact = mem.up(b.col_exact);
            d.mx_start = mem.up(b.mx_start);
            d.mx_len = mem.up(b.mx_len);
            d.mz_start = mem.up(b.mz_start);
            d.mz_len = mem.up(b.mz_len);
            d.mx_l = mem.up(b.mx_l);
            d.mz_l = mem.up(b.mz_l);
            d.mx_b = mem.up(b.mx_b);
            d.mz_b = mem.up(b.mz_b);
            d.first_rays = mem.up(b.first_rays);
        }
        dw::check(cudaStreamSynchronize(nullptr), "upload");
        times->upload += seconds(t0);

        // ---- the cells' owners
        int* col_cell = mem.take<int>(b.ncol);
        int* st_cell = mem.take<int>(b.nst);
        int* in_cell = mem.take<int>(b.nin);
        int* piece_cell = mem.take<int>(b.npiece);
        int* patch_cell = mem.take<int>(b.npatch);
        d.col_cell = col_cell;
        d.st_cell = st_cell;
        d.in_cell = in_cell;
        d.piece_cell = piece_cell;
        d.patch_cell = patch_cell;
        if (b.ncol > 0) {
            LAUNCH("owners of the columns",
                   owner_kernel<<<blocks_of(b.ncol), BLOCK>>>(d.cell, d.C, 0, b.ncol, col_cell));
        }
        if (b.nst > 0) {
            LAUNCH("owners of the states", owner_kernel<<<blocks_of(b.nst), BLOCK>>>(d.cell, d.C, 1, b.nst, st_cell));
        }
        if (b.nin > 0) {
            LAUNCH("owners of the entries", owner_kernel<<<blocks_of(b.nin), BLOCK>>>(d.cell, d.C, 2, b.nin, in_cell));
        }
        if (b.npiece > 0) {
            LAUNCH("owners of the pieces",
                   owner_kernel<<<blocks_of(b.npiece), BLOCK>>>(d.cell, d.C, 3, b.npiece, piece_cell));
        }
        if (b.npatch > 0) {
            LAUNCH("owners of the patches",
                   owner_kernel<<<blocks_of(b.npatch), BLOCK>>>(d.cell, d.C, 4, b.npatch, patch_cell));
        }

        // ---- the device-fed entry: tau's product converted into the stage's columns and matrices
        long narr = b.narr, nout = b.nout;
        if (tau != nullptr) {
            const auto tc = Clock::now();
            TauD t{};
            t.nodes = tau->nodes;
            t.nlaw = tau->nlaw;
            t.slot_start = tau->slot_start;
            t.slot_dest = tau->slot_dest;
            t.slot_tau = tau->slot_tau;
            t.slot_mom = tau->slot_mom;
            t.node_exact = tau->node_exact;
            t.node_mean = tau->node_mean;
            t.node_active = tau->node_active;
            t.node_exact_xy = tau->node_exact_xy;
            t.arrived = tau->arrived;
            t.arrived_x = tau->arrived_x;
            t.arrived_z = tau->arrived_z;
            t.albedo = tau->albedo;
            t.rays = tau->rays;
            t.law = tau->law;
            int* arr_len = mem.take<int>(b.ncol);
            int* out_len = mem.take<int>(b.ncol);
            int* arr_start = mem.take<int>(b.ncol);
            int* out_start = mem.take<int>(b.ncol);
            float* col_nu = mem.take<float>(b.ncol);
            float* col_mean = mem.take<float>(5 * b.ncol);
            float* col_exact = mem.take<float>(5 * b.ncol);
            LAUNCH("tau: counts of a column's slots", convert_count_kernel<<<blocks_of(b.ncol), BLOCK>>>(
                                                          d, t, arr_len, out_len, col_nu, col_mean, col_exact));
            scan_sum(mem, stages, "tau: scan of the arrivals' counts", arr_len, arr_start, b.ncol);
            scan_sum(mem, stages, "tau: scan of the exits' counts", out_len, out_start, b.ncol);
            narr = b.ncol > 0 ? static_cast<long>(value_at(arr_start, b.ncol - 1)) + value_at(arr_len, b.ncol - 1) : 0;
            nout = b.ncol > 0 ? static_cast<long>(value_at(out_start, b.ncol - 1)) + value_at(out_len, b.ncol - 1) : 0;
            d.arr_start = arr_start;
            d.arr_len = arr_len;
            d.out_start = out_start;
            d.out_len = out_len;
            fetch(&b.arr_start, d.arr_start, static_cast<std::size_t>(b.ncol));
            fetch(&b.arr_len, d.arr_len, static_cast<std::size_t>(b.ncol));
            fetch(&b.out_start, d.out_start, static_cast<std::size_t>(b.ncol));
            fetch(&b.out_len, d.out_len, static_cast<std::size_t>(b.ncol));
            d.col_nu = col_nu;
            d.col_mean = col_mean;
            d.col_exact = col_exact;
            int* arr_idx = mem.take<int>(narr);
            float* arr_tau = mem.take<float>(narr);
            float* arr_mom = mem.take<float>(5 * narr);
            int* out_idx = mem.take<int>(nout);
            float* out_tau = mem.take<float>(nout);
            float* out_mom = mem.take<float>(5 * nout);
            LAUNCH("tau: slots split into arrivals and exits",
                   convert_scatter_kernel<<<blocks_of(b.ncol), BLOCK>>>(d, t, arr_idx, arr_tau, arr_mom, out_idx,
                                                                        out_tau, out_mom));
            d.arr_idx = arr_idx;
            d.arr_tau = arr_tau;
            d.arr_mom = arr_mom;
            d.out_idx = out_idx;
            d.out_tau = out_tau;
            d.out_mom = out_mom;
            int* mx_len = mem.take<int>(b.nst);
            int* mz_len = mem.take<int>(b.nst);
            int* mx_start = mem.take<int>(b.nst);
            int* mz_start = mem.take<int>(b.nst);
            int* xs0 = mem.take<int>(b.nst);
            int* xs1 = mem.take<int>(b.nst);
            int* zs0 = mem.take<int>(b.nst);
            int* zs1 = mem.take<int>(b.nst);
            if (b.nst > 0) {
                LAUNCH("tau: lengths of the columns of B", convert_matrix_count_kernel<<<blocks_of(b.nst), BLOCK>>>(
                                                               d, t, mx_len, mz_len, xs0, xs1, zs0, zs1));
            }
            scan_sum(mem, stages, "tau: scan of the lengths of B_x", mx_len, mx_start, b.nst);
            scan_sum(mem, stages, "tau: scan of the lengths of B_z", mz_len, mz_start, b.nst);
            const long nmx =
                b.nst > 0 ? static_cast<long>(value_at(mx_start, b.nst - 1)) + value_at(mx_len, b.nst - 1) : 0;
            const long nmz =
                b.nst > 0 ? static_cast<long>(value_at(mz_start, b.nst - 1)) + value_at(mz_len, b.nst - 1) : 0;
            d.mx_len = mx_len;
            d.mz_len = mz_len;
            d.mx_start = mx_start;
            d.mz_start = mz_start;
            int* mx_l = mem.take<int>(nmx);
            float* mx_b = mem.take<float>(3 * nmx);
            int* mz_l = mem.take<int>(nmz);
            float* mz_b = mem.take<float>(3 * nmz);
            float* first_rays = mem.take<float>(3 * b.nst);
            if (b.nst > 0) {
                LAUNCH("tau: B and the first rays", convert_matrix_kernel<<<blocks_of(b.nst), BLOCK>>>(
                                                        d, t, xs0, xs1, zs0, zs1, mx_l, mx_b, mz_l, mz_b, first_rays));
            }
            d.mx_l = mx_l;
            d.mx_b = mx_b;
            d.mz_l = mz_l;
            d.mz_b = mz_b;
            d.first_rays = first_rays;
            b.narr = narr;
            b.nout = nout;
            b.nmx = nmx;
            b.nmz = nmz;
            times->converter += seconds(tc);
        }
        d.narr = narr;
        d.nout = nout;
        int* arr_col = mem.take<int>(narr);
        int* out_col = mem.take<int>(nout);
        d.arr_col = arr_col;
        d.out_col = out_col;
        if (b.ncol > 0) {
            LAUNCH("column of each record", record_column_kernel<<<blocks_of(b.ncol), BLOCK>>>(d, arr_col, out_col));
        }

        // ---- the products B S_x and B S_z, the records held at most `max_records` at a time (a cell is never split)
        int* seg_range_dev = nullptr;
        long nseg = 0, R = 0;
        int* seg_row = nullptr;
        int* seg_col = nullptr;
        float* seg_val = nullptr;
        int* pair_count = nullptr;
        int* pair_offset = nullptr;
        int record_chunks = 0;
        if (narr > 0) {
            pair_count = mem.take<int>(narr);
            pair_offset = mem.take<int>(narr);
            LAUNCH("pair count", pair_count_kernel<<<blocks_of(narr), BLOCK>>>(d, pair_count));
            scan_sum(mem, stages, "scan of the records' counts", pair_count, pair_offset, narr);
            R = static_cast<long>(value_at(pair_offset, narr - 1)) + value_at(pair_count, narr - 1);
        }
        if (R > 0) {
            // the cells' first pair and first record
            std::vector<long> pair_at(static_cast<std::size_t>(C) + 1), record_at(static_cast<std::size_t>(C) + 1);
            for (long c = 0; c <= C; ++c) {
                const long col = c < C ? static_cast<long>(b.cell[static_cast<std::size_t>(c)].col0) : b.ncol;
                pair_at[static_cast<std::size_t>(c)] =
                    col < b.ncol ? static_cast<long>(b.arr_start[static_cast<std::size_t>(col)]) : narr;
                record_at[static_cast<std::size_t>(c)] =
                    pair_at[static_cast<std::size_t>(c)] < narr
                        ? static_cast<long>(value_at(pair_offset, pair_at[static_cast<std::size_t>(c)]))
                        : R;
            }
            std::vector<long> cut{0};
            long held = 0, most = 0;
            for (long c = 0; c < C; ++c) {
                const long rc = record_at[static_cast<std::size_t>(c) + 1] - record_at[static_cast<std::size_t>(c)];
                if (held > 0 && held + rc > max_records) {
                    cut.push_back(c);
                    most = std::max(most, held);
                    held = 0;
                }
                held += rc;
            }
            most = std::max(most, held);
            cut.push_back(C);
            auto* key = mem.take<unsigned long long>(most);
            auto* key_sorted = mem.take<unsigned long long>(most);
            int* index = mem.take<int>(most);
            int* index_sorted = mem.take<int>(most);
            float* value = mem.take<float>(3 * most);
            int* head = mem.take<int>(most);
            int* seg = mem.take<int>(most);
            seg_row = mem.take<int>(R);
            seg_col = mem.take<int>(R);
            seg_val = mem.take<float>(3 * R);
            std::size_t sort_bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, key, key_sorted, index, index_sorted,
                                            static_cast<int>(most), 0, colbits + rowbits);
            int* sort_temp = mem.take<int>((sort_bytes + 3) / 4);
            for (std::size_t k = 0; k + 1 < cut.size(); ++k) {
                const long c0 = cut[k], c1 = cut[k + 1];
                const long p0 = pair_at[static_cast<std::size_t>(c0)], np = pair_at[static_cast<std::size_t>(c1)] - p0;
                const long r0 = record_at[static_cast<std::size_t>(c0)],
                           Rc = record_at[static_cast<std::size_t>(c1)] - r0;
                if (Rc <= 0) {
                    continue;
                }
                ++record_chunks;
                LAUNCH("record write",
                       pair_fill_kernel<<<blocks_of(np), BLOCK>>>(d, pair_offset, p0, np, r0, key, index, value));
                {
                    std::size_t bytes = sort_bytes;
                    stages.start();
                    cub::DeviceRadixSort::SortPairs(sort_temp, bytes, key, key_sorted, index, index_sorted,
                                                    static_cast<int>(Rc), 0, colbits + rowbits);
                    stages.stop("sort of the records by (column, row)");
                }
                LAUNCH("segment heads", head_kernel<<<blocks_of(Rc), BLOCK>>>(key_sorted, Rc, head));
                scan_sum(mem, stages, "scan of the segment heads", head, seg, Rc);
                const long nc = static_cast<long>(value_at(seg, Rc - 1)) + value_at(head, Rc - 1);
                LAUNCH("segment sums", segment_sum_kernel<<<blocks_of(Rc), BLOCK>>>(
                                           key_sorted, index_sorted, value, head, seg, Rc, rowbits, seg_row + nseg,
                                           seg_col + nseg, seg_val + 3 * nseg));
                nseg += nc;
            }
            seg_range_dev = mem.take<int>(2 * C + 1);
            LAUNCH("cell ranges", range_kernel<<<blocks_of(2 * C + 1), BLOCK>>>(d, seg_col, nseg, seg_range_dev));
            LAUNCH("local columns", localise_kernel<<<blocks_of(nseg), BLOCK>>>(d, seg_col, nseg));
        }
        counts->record_chunks += record_chunks;
        counts->records += R;
        out->nseg = nseg;
        // ---- the rest of the operator
        int* arr_col_local = mem.take<int>(narr);
        float* arr_mom_out = mem.take<float>(5 * narr);
        int* out_col_local = mem.take<int>(nout);
        float* out_val3 = mem.take<float>(3 * nout);
        float* out_mom_out = mem.take<float>(5 * nout);
        float* first_rays_out = mem.zeros<float>(3 * b.nin);
        float* st_area = mem.take<float>(b.nst);
        unsigned char* st_uniform = mem.take<unsigned char>(b.nst);
        float* st_albedo = mem.take<float>(3 * b.nst);
        int* st_leaving_of = mem.take<int>(b.nst);
        float* priv = mem.take<float>(3 * b.nst);
        unsigned char* by_law = mem.zeros<unsigned char>(C);
        float* in_nu = mem.take<float>(b.nin);
        float* gap = mem.take<float>(b.nin);
        float* gap_max = mem.take<float>(C);
        float* gap_mean = mem.take<float>(C);
        float* source = mem.zeros<float>(3 * b.nst);
        unsigned char* emits = mem.zeros<unsigned char>(C);
        if (narr > 0) {
            LAUNCH("arrival records", emit_arrive_kernel<<<blocks_of(narr), BLOCK>>>(d, arr_col_local, arr_mom_out));
        }
        if (nout > 0) {
            LAUNCH("exit records",
                   emit_out_kernel<<<blocks_of(nout), BLOCK>>>(d, out_col_local, out_val3, out_mom_out));
        }
        if (b.ncol > 0) {
            LAUNCH("first rays", first_rays_kernel<<<blocks_of(b.ncol), BLOCK>>>(d, first_rays_out));
        }
        if (b.nst > 0) {
            LAUNCH("arriving states",
                   arrival_kernel<<<blocks_of(b.nst), BLOCK>>>(d, st_area, st_uniform, st_albedo, st_leaving_of));
            LAUNCH("declared measure of the states", leaving_kernel<<<blocks_of(b.nst), BLOCK>>>(d, priv, by_law));
        }
        if (b.nin > 0) {
            LAUNCH("declared measure of the entries", in_entry_kernel<<<blocks_of(b.nin), BLOCK>>>(d, in_nu, gap));
        }
        LAUNCH("measure gap of a cell", gap_reduce_kernel<<<blocks_of(C), BLOCK>>>(d, gap, gap_max, gap_mean));
        if (b.npatch > 0) {
            LAUNCH("emitters' source", source_kernel<<<blocks_of(b.npatch), BLOCK>>>(d, source, emits));
        }

        // ---- the correction
        float* shape = mem.take<float>(6 * b.npiece);
        StencilD* in_stencil = mem.take<StencilD>(4 * b.nin);
        float* in_width = mem.take<float>(4 * b.nin);
        float* in_reach = mem.take<float>(4 * b.nin);
        float* pwidth = mem.take<float>(3 * b.npatch);
        float* preach = mem.take<float>(3 * b.npatch);
        int* pbest = mem.take<int>(6 * b.npatch);
        float* pspace = mem.take<float>(6 * b.npatch);
        float* nbt = mem.take<float>(6L * AXES * b.nst);
        StencilD* l_stencil = mem.take<StencilD>(AXES * b.nst);
        float* l_width = mem.take<float>(AXES * b.nst);
        float* l_reach = mem.take<float>(AXES * b.nst);
        float* nu_l = mem.take<float>(b.nst);
        float* fit = mem.zeros<float>(4 * b.nnb);
        int* fit_count = mem.take<int>(b.nst);
        int* fit_q = mem.take<int>(b.nfit);
        float* fit_c = mem.take<float>(4 * b.nfit);
        int* res_max = mem.zeros<int>(C);
        if (b.npiece > 0) {
            LAUNCH("pieces' shapes", piece_shape_kernel<<<blocks_of(b.npiece), BLOCK>>>(d, shape));
        }
        if (b.nin > 0) {
            LAUNCH("in-entries' stencils",
                   in_stencil_kernel<<<blocks_of(b.nin), BLOCK>>>(d, shape, in_stencil, in_width, in_reach));
        }
        if (b.npatch > 0) {
            LAUNCH("patches' extents", patch_extent_kernel<<<blocks_of(b.npatch), BLOCK>>>(d, pwidth, preach));
            LAUNCH("patches' nearest neighbours", patch_best_kernel<<<blocks_of(b.npatch), BLOCK>>>(d, pbest, pspace));
            LAUNCH("patches' fit coefficients", patch_fit_kernel<<<blocks_of(b.npatch), BLOCK>>>(d, fit));
        }
        if (b.nst > 0) {
            LAUNCH("neighbour table and states' stencils",
                   state_kernel<<<blocks_of(b.nst), BLOCK>>>(d, pbest, pspace, pwidth, preach, nbt, l_stencil, l_width,
                                                             l_reach, nu_l));
            LAUNCH("states' fit lists", state_fit_kernel<<<blocks_of(b.nst), BLOCK>>>(d, fit, fit_count, fit_q, fit_c));
        }
        if (b.ncol > 0) {
            LAUNCH("residual of the first moments",
                   residual_kernel<<<blocks_of(b.ncol), BLOCK>>>(d, in_width, l_width, res_max));
        }

        // ---- the locator
        int* loc_first = mem.zeros<int>(b.ngrid + 1);
        int* loc_piece = mem.take<int>(b.npiece);
        const long nq = static_cast<long>(b.nq);
        int* result = mem.take<int>(nq);
        unsigned char* side = mem.take<unsigned char>(nq);
        if (b.npiece > 0) {
            auto* key = mem.take<unsigned int>(b.npiece);
            auto* key_sorted = mem.take<unsigned int>(b.npiece);
            int* piece = mem.take<int>(b.npiece);
            LAUNCH("locator keys", loc_key_kernel<<<blocks_of(b.npiece), BLOCK>>>(d, key, piece));
            int bits = 1;
            while ((1L << bits) < b.ngrid + 1) {
                ++bits;
            }
            std::size_t bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, key, key_sorted, piece, loc_piece,
                                            static_cast<int>(b.npiece), 0, bits);
            int* temp = mem.take<int>((bytes + 3) / 4);
            stages.start();
            cub::DeviceRadixSort::SortPairs(temp, bytes, key, key_sorted, piece, loc_piece, static_cast<int>(b.npiece),
                                            0, bits);
            stages.stop("sort of the locator's pieces by grid cell");
            LAUNCH("locator's grid starts",
                   loc_first_kernel<<<blocks_of(b.npiece), BLOCK>>>(key_sorted, b.npiece, b.ngrid, loc_first));
        }
        if (nq > 0) {
            LocView view{};
            view.face_lo = d.f_lo;
            view.face_hi = d.f_hi;
            view.face_frame = d.f_frame;
            view.face_nu = d.f_nu;
            view.face_nv = d.f_nv;
            view.face_grid0 = d.f_grid0;
            view.loc_first = loc_first;
            view.loc_piece = loc_piece;
            view.pc_poly_start = d.pc_poly_start;
            view.pc_poly_len = d.pc_poly_len;
            view.poly_vtx_start = d.poly_vtx_start;
            view.poly_vtx_len = d.poly_vtx_len;
            view.vtx = d.vtx;
            view.in_gfirst = d.in_gfirst;
            view.out_gfirst = d.out_gfirst;
            view.K = C > 0 ? b.cell[0].K : 1;
            view.settle = b.settle;
            LAUNCH("locator's find",
                   find_kernel<<<blocks_of(nq), BLOCK>>>(d, view, q_face, q_st, q_w, result, side, nq));
        }
        out->peak_bytes = static_cast<long>(mem.live());

        // ---- down: the layout first (small), then the product in pieces of cells while the host unpacks the one
        // before
        t0 = Clock::now();
        out->bs_range.resize(static_cast<std::size_t>(2 * C + 1));
        for (long i = 0; i < 2 * C + 1; ++i) {
            out->bs_range[static_cast<std::size_t>(i)] = 0;
        }
        if (seg_range_dev != nullptr) {
            fetch(&out->bs_range, seg_range_dev, static_cast<std::size_t>(2 * C + 1));
        }
        fetch(&out->by_law, reinterpret_cast<const char*>(by_law), static_cast<std::size_t>(C));
        fetch(&out->emits, reinterpret_cast<const char*>(emits), static_cast<std::size_t>(C));
        fetch(&out->gap_max, gap_max, static_cast<std::size_t>(C));
        fetch(&out->gap_mean, gap_mean, static_cast<std::size_t>(C));
        {
            Pin<int> bits;
            fetch(&bits, res_max, static_cast<std::size_t>(C));
            out->residual.resize(static_cast<std::size_t>(C));
            for (long i = 0; i < C; ++i) {
                std::memcpy(&out->residual[static_cast<std::size_t>(i)], &bits[static_cast<std::size_t>(i)],
                            sizeof(float));
            }
        }
        if (tau != nullptr) {
            // the host's copies of tau's tables that its unpack reads: the layout of the columns and of B, the indices
            // and weights of the arrivals and exits, B, the first rays and the measures
            fetch(&b.mx_start, d.mx_start, static_cast<std::size_t>(b.nst));
            fetch(&b.mx_len, d.mx_len, static_cast<std::size_t>(b.nst));
            fetch(&b.mz_start, d.mz_start, static_cast<std::size_t>(b.nst));
            fetch(&b.mz_len, d.mz_len, static_cast<std::size_t>(b.nst));
            b.arr_idx.resize(static_cast<std::size_t>(narr));
            b.arr_tau.resize(static_cast<std::size_t>(narr));
            b.out_idx.resize(static_cast<std::size_t>(nout));
            b.mx_l.resize(static_cast<std::size_t>(b.nmx));
            b.mx_b.resize(static_cast<std::size_t>(3 * b.nmx));
            b.mz_l.resize(static_cast<std::size_t>(b.nmz));
            b.mz_b.resize(static_cast<std::size_t>(3 * b.nmz));
            b.first_rays.resize(static_cast<std::size_t>(3 * b.nst));
            b.col_nu.resize(static_cast<std::size_t>(b.ncol));
        }
        size_result(out, b, narr, nout, nseg, nq);
        counts->down_blocks += 20 * nseg + 16 * nout + 4 * narr;
        counts->down_moments += 20 * (narr + nout);
        counts->down_neighbours += 24L * AXES * b.nst;
        counts->down_locator += 4 * (b.ngrid + 1) + 4 * b.npiece + 5 * nq;
        counts->down_correction += (64 + 16 + 16) * b.nin + (80 + 20 + 20 + 4 + 4) * b.nst + 20 * b.nfit;
        counts->down_rest += 12 * b.nin + 4 * b.nin + (4 + 1 + 12 + 4 + 12 + 12) * b.nst + 2 * 4 * C;
        if (tau != nullptr) {
            counts->down_layout += 16 * b.ncol + 16 * b.nst + 4 * narr + 4 * narr + 4 * nout + 4 * b.nmx + 12 * b.nmx +
                                   4 * b.nmz + 12 * b.nmz + 12 * b.nst + 4 * b.ncol;
        }
        times->layout += seconds(t0);

        // the cells' ranges in the lists
        const auto arr_at = [&](long g) {
            return g < b.ncol ? static_cast<long>(b.arr_start[static_cast<std::size_t>(g)]) : narr;
        };
        const auto out_at = [&](long g) {
            return g < b.ncol ? static_cast<long>(b.out_start[static_cast<std::size_t>(g)]) : nout;
        };
        const auto fit_at = [&](long s) {
            return s < b.nst ? static_cast<long>(b.st_fit_off[static_cast<std::size_t>(s)]) : b.nfit;
        };
        const auto mx_at = [&](long s) {
            return s < b.nst ? static_cast<long>(b.mx_start[static_cast<std::size_t>(s)]) : b.nmx;
        };
        const auto mz_at = [&](long s) {
            return s < b.nst ? static_cast<long>(b.mz_start[static_cast<std::size_t>(s)]) : b.nmz;
        };
        std::vector<Range> ranges(static_cast<std::size_t>(C));
        std::vector<long> grid_first(static_cast<std::size_t>(C) + 1, 0);
        {
            long face = 0;
            for (long c = 0; c < C; ++c) {
                long cells = 0;
                for (int f = 0; f < b.cell[static_cast<std::size_t>(c)].nface; ++f, ++face) {
                    cells += static_cast<long>(b.f_nu[static_cast<std::size_t>(face)]) *
                             b.f_nv[static_cast<std::size_t>(face)];
                }
                grid_first[static_cast<std::size_t>(c) + 1] = grid_first[static_cast<std::size_t>(c)] + cells;
            }
        }
        for (long c = 0; c < C; ++c) {
            const CellDev& cd = b.cell[static_cast<std::size_t>(c)];
            Range& r = ranges[static_cast<std::size_t>(c)];
            r.c0 = cd.col0;
            r.c1 = cd.col0 + cd.nin + cd.nl;
            r.a0 = arr_at(r.c0);
            r.a1 = arr_at(r.c1);
            r.o0 = out_at(r.c0);
            r.o1 = out_at(r.c1);
            r.s0 = cd.st0;
            r.s1 = cd.st0 + cd.nl;
            r.i0 = cd.in0;
            r.i1 = cd.in0 + cd.nin;
            r.g0 = out->bs_range[static_cast<std::size_t>(2 * c)];
            r.g1 = out->bs_range[static_cast<std::size_t>(2 * c + 2)];
            r.f0 = fit_at(r.s0);
            r.f1 = fit_at(r.s1);
            r.p0 = cd.pc0;
            r.p1 = cd.pc0 + cd.npiece;
            r.l0 = grid_first[static_cast<std::size_t>(c)];
            r.l1 = grid_first[static_cast<std::size_t>(c) + 1] +
                   1;  // one more: the end of the last grid cell is the next cell's first
            r.q0 = b.q0[static_cast<std::size_t>(c)];
            r.q1 = b.q0[static_cast<std::size_t>(c) + 1];
            r.x0 = mx_at(r.s0);
            r.x1 = mx_at(r.s1);
            r.z0 = mz_at(r.s0);
            r.z1 = mz_at(r.s1);
        }
        // the pieces: runs of cells of about the same weight
        std::vector<int> cut;  // the first cell of each piece, and the end
        {
            std::vector<double> weight(static_cast<std::size_t>(C));
            double total = 0.0;
            for (long c = 0; c < C; ++c) {
                const Range& r = ranges[static_cast<std::size_t>(c)];
                weight[static_cast<std::size_t>(c)] =
                    static_cast<double>((r.g1 - r.g0) * 5 + (r.a1 - r.a0) * 2 + (r.o1 - r.o0) * 2 + (r.s1 - r.s0) * 12 +
                                        (r.i1 - r.i0) * 4 + 1);
                total += weight[static_cast<std::size_t>(c)];
            }
            const int pieces = static_cast<int>(std::min<long>(C, 16));
            double acc = 0.0;
            cut.push_back(0);
            for (long c = 0; c < C; ++c) {
                acc += weight[static_cast<std::size_t>(c)];
                if (static_cast<int>(cut.size()) < pieces && acc >= total * static_cast<double>(cut.size()) / pieces &&
                    c + 1 < C) {
                    cut.push_back(static_cast<int>(c) + 1);
                }
            }
            cut.push_back(static_cast<int>(C));
        }
        const int npieces = static_cast<int>(cut.size()) - 1;
        for (int k = 0; k < npieces; ++k) {
            const Range& first = ranges[static_cast<std::size_t>(cut[static_cast<std::size_t>(k)])];
            const Range& last = ranges[static_cast<std::size_t>(cut[static_cast<std::size_t>(k) + 1] - 1)];
            const auto lo = [&](long Range::* f) { return first.*f; };
            const auto hi = [&](long Range::* f) { return last.*f; };
            const long a0 = lo(&Range::a0), na = hi(&Range::a1) - a0, o0 = lo(&Range::o0), no = hi(&Range::o1) - o0,
                       s0 = lo(&Range::s0), ns = hi(&Range::s1) - s0, i0 = lo(&Range::i0), ni = hi(&Range::i1) - i0,
                       g0 = lo(&Range::g0), ng = hi(&Range::g1) - g0, f0 = lo(&Range::f0), nf = hi(&Range::f1) - f0,
                       p0 = lo(&Range::p0), np = hi(&Range::p1) - p0, l0 = lo(&Range::l0), nl = hi(&Range::l1) - l0,
                       q0 = lo(&Range::q0), nqq = hi(&Range::q1) - q0, c0 = lo(&Range::c0), nc = hi(&Range::c1) - c0,
                       x0 = lo(&Range::x0), nx = hi(&Range::x1) - x0, z0 = lo(&Range::z0), nz = hi(&Range::z1) - z0;
            slice(S, &out->bs_row, seg_row, g0, ng);
            slice(S, &out->bs_col, seg_col, g0, ng);
            slice(S, &out->bs_val, seg_val, g0, ng, 3);
            slice(S, &out->arr_col_local, arr_col_local, a0, na);
            slice(S, &out->arr_mom_out, arr_mom_out, a0, na, 5);
            slice(S, &out->out_col_local, out_col_local, o0, no);
            slice(S, &out->out_val3, out_val3, o0, no, 3);
            slice(S, &out->out_mom_out, out_mom_out, o0, no, 5);
            slice(S, &out->first_rays_out, first_rays_out, i0, ni, 3);
            slice(S, &out->in_nu, in_nu, i0, ni);
            slice(S, &out->in_stencil, in_stencil, i0, ni, 4);
            slice(S, &out->in_width, in_width, i0, ni, 4);
            slice(S, &out->in_reach, in_reach, i0, ni, 4);
            slice(S, &out->st_area, st_area, s0, ns);
            slice(S, &out->st_albedo, st_albedo, s0, ns, 3);
            slice(S, &out->st_leaving_of, st_leaving_of, s0, ns);
            slice(S, &out->st_uniform, st_uniform, s0, ns);
            slice(S, &out->priv_measure, priv, s0, ns, 3);
            slice(S, &out->source, source, s0, ns, 3);
            slice(S, &out->nu_l, nu_l, s0, ns);
            slice(S, &out->l_stencil, l_stencil, s0, ns, AXES);
            slice(S, &out->l_width, l_width, s0, ns, AXES);
            slice(S, &out->l_reach, l_reach, s0, ns, AXES);
            slice(S, &out->nbt, nbt, s0, ns, 6L * AXES);
            slice(S, &out->fit_count, fit_count, s0, ns);
            slice(S, &out->fit_q, fit_q, f0, nf);
            slice(S, &out->fit_c, fit_c, f0, nf, 4);
            slice(S, &out->loc_piece, loc_piece, p0, np);
            slice(S, &out->loc_first, loc_first, l0, nl);
            slice(S, &out->q_result, result, q0, nqq);
            slice(S, &out->q_side, side, q0, nqq);
            if (tau != nullptr) {
                slice(S, &b.arr_idx, d.arr_idx, a0, na);
                slice(S, &b.arr_tau, d.arr_tau, a0, na);
                slice(S, &b.out_idx, d.out_idx, o0, no);
                slice(S, &b.mx_l, d.mx_l, x0, nx);
                slice(S, &b.mx_b, d.mx_b, x0, nx, 3);
                slice(S, &b.mz_l, d.mz_l, z0, nz);
                slice(S, &b.mz_b, d.mz_b, z0, nz, 3);
                slice(S, &b.first_rays, d.first_rays, s0, ns, 3);
                slice(S, &b.col_nu, d.col_nu, c0, nc);
            }
            dw::check(cudaEventRecord(S.events[static_cast<std::size_t>(k)], S.copy), "event");
        }
        for (int k = 0; k < npieces; ++k) {
            t0 = Clock::now();
            dw::check(cudaEventSynchronize(S.events[static_cast<std::size_t>(k)]), "wait for a piece");
            times->download_wait += seconds(t0);
            t0 = Clock::now();
            on_cells(cut[static_cast<std::size_t>(k)], cut[static_cast<std::size_t>(k) + 1]);
            times->unpack += seconds(t0);
        }
        times->device_alloc += mem.alloc_seconds();
    }

    namespace {

        // The blocks a call of this room takes, in bytes, as run_batch takes them (the records' arrays at the most held
        // at once).
        std::vector<std::size_t> planned_blocks(const Room& r, bool host_fed, long max_records) {
            std::vector<std::size_t> sizes;
            const auto add = [&](long count, long element) {
                sizes.push_back(static_cast<std::size_t>(std::max<long>(count * element, 1)));
            };
            const long most = std::min(r.records, max_records);
            add(r.cells, 64);
            for (const long per : {4L, 1L, 1L, 4L, 4L, 12L, 36L, 12L, 12L, 12L, 4L, 4L, 12L}) {  // the patches' lists
                add(r.npatch, per);
            }
            add(r.nnb, 4);
            add(r.npv, 12);
            add(r.nst, 4);  // st_fit_off
            for (const long per : {4L, 4L, 4L}) {
                add(r.nin, per);
            }
            for (int k = 0; k < 4; ++k) {
                add(r.npiece, 4);  // the groups
            }
            for (int k = 0; k < 7; ++k) {
                add(r.npiece, 4);  // the pieces' lists
            }
            add(r.npoly, 4);
            add(r.npoly, 4);
            add(r.nvtx, 8);
            add(r.npn, 4);
            add(r.npn, 4);
            for (const long per : {12L, 12L, 8L, 8L, 36L, 4L, 4L, 4L}) {
                add(r.nface, per);
            }
            add(r.nq, 4);
            add(r.nq, 8);
            add(r.nq, 12);
            if (host_fed) {
                for (int k = 0; k < 4; ++k) {
                    add(r.ncol, 4);
                }
                add(r.narr, 4);
                add(r.nout, 4);
                add(r.narr, 4);
                add(r.nout, 4);
                add(r.narr, 20);
                add(r.nout, 20);
                add(r.ncol, 4);
                add(r.ncol, 20);
                add(r.ncol, 20);
                for (int k = 0; k < 4; ++k) {
                    add(r.nst, 4);
                }
                add(r.nmx, 4);
                add(r.nmz, 4);
                add(r.nmx, 12);
                add(r.nmz, 12);
                add(r.nst, 12);
            } else {
                for (int k = 0; k < 4; ++k) {
                    add(r.ncol, 4);
                }
                add(r.ncol, 4);
                add(r.ncol, 20);
                add(r.ncol, 20);
                add(r.narr, 4);
                add(r.narr, 4);
                add(r.narr, 20);
                add(r.nout, 4);
                add(r.nout, 4);
                add(r.nout, 20);
                for (int k = 0; k < 8; ++k) {
                    add(r.nst, 4);
                }
                add(r.nmx, 4);
                add(r.nmx, 12);
                add(r.nmz, 4);
                add(r.nmz, 12);
                add(r.nst, 12);
            }
            for (const long per : {r.ncol, r.nst, r.nin, r.npiece, r.npatch}) {
                add(per, 4);  // the owners
            }
            add(r.narr, 4);
            add(r.nout, 4);
            add(r.narr, 8);  // pair counts and offsets
            // the records: the arrays of the largest chunk, the segments' arrays of all
            add(most, 8);
            add(most, 8);
            add(most, 4);
            add(most, 4);
            add(most, 12);
            add(most, 4);
            add(most, 4);
            add(r.records, 4);
            add(r.records, 4);
            add(r.records, 12);
            // the rest of the operator, the correction, the locator
            add(r.narr, 4);
            add(r.narr, 20);
            add(r.nout, 4);
            add(r.nout, 12);
            add(r.nout, 20);
            add(r.nin, 12);
            for (const long per : {4L, 1L, 12L, 4L, 12L, 12L}) {
                add(r.nst, per);
            }
            add(r.nin, 4);
            add(r.nin, 4);
            add(r.nst, 12);
            add(r.npiece, 24);
            add(r.nin, 64);
            add(r.nin, 16);
            add(r.nin, 16);
            for (const long per : {12L, 12L, 24L, 24L}) {
                add(r.npatch, per);
            }
            add(r.nst, 120);
            add(r.nst, 80);
            add(r.nst, 20);
            add(r.nst, 20);
            add(r.nst, 4);
            add(r.nnb, 16);
            add(r.nst, 4);
            add(r.nfit, 4);
            add(r.nfit, 16);
            add(r.ngrid + 1, 4);
            add(r.npiece, 4);
            add(r.npiece, 4);
            add(r.npiece, 4);
            add(r.npiece, 4);
            add(r.nq, 4);
            add(r.nq, 1);
            return sizes;
        }

    }  // namespace

    void start_device(DeviceState& state, DeviceTimes* times) {
        state.impl->start(&times->context);
    }

    void reserve_device(DeviceState& state, const Room& room, bool host_fed, long max_records, DeviceTimes* times) {
        DeviceState::Impl& S = *state.impl;
        S.start(&times->context);
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::vector<std::unique_ptr<dw::PoolBlock>> blocks;
            for (const std::size_t bytes : planned_blocks(room, host_fed, max_records)) {
                auto block = std::make_unique<dw::PoolBlock>(nullptr);
                try {
                    block->allocate(bytes);
                } catch (const std::exception& e) {
                    throw std::runtime_error(
                        std::string("operator device: device memory: the room's pool cannot give ") +
                        std::to_string(static_cast<float>(bytes) / 1048576.0f) + " MB (" +
                        std::to_string(blocks.size()) + " blocks taken): " + e.what());
                }
                blocks.push_back(std::move(block));
            }
            dw::check(cudaStreamSynchronize(nullptr), "the stage's room");
        }  // given back to the pool, which keeps them
        dw::check(cudaStreamSynchronize(nullptr), "the stage's room, given back");
        times->device_alloc += std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
    }

    void release_device(DeviceState& state) {
        DeviceState::Impl& S = *state.impl;
        if (S.started) {
            dw::check(cudaDeviceSynchronize(), "release");
            dw::check(cudaMemPoolTrimTo(S.pool, 0), "release the pool");
        }
    }

    DeviceHeld held_device(DeviceState& state) {
        DeviceHeld h;
        DeviceState::Impl& S = *state.impl;
        if (S.started) {
            unsigned long long cur = 0, high = 0;
            cudaMemPoolGetAttribute(S.pool, cudaMemPoolAttrReservedMemCurrent, &cur);
            cudaMemPoolGetAttribute(S.pool, cudaMemPoolAttrReservedMemHigh, &high);
            h.pool_reserved = static_cast<long>(cur);
            h.pool_high = static_cast<long>(high);
        }
        h.pinned = pin_stats().held.load();
        return h;
    }

}  // namespace bolt::detail::op_device
