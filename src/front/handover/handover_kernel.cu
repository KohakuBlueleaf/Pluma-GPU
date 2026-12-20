// The hand-over's kernels (docs/implementation.md 3.2): each a thread an item of one flat list.
#include "../device_steps.cuh"
#include "../empty/table_geometry.cuh"
#include "handover_arrays.hpp"

namespace bolt::device_hand {

    namespace {

        using namespace device_table;
        using device_steps::BLOCK;
        using device_steps::blocks;
        using device_steps::item;
        using device_steps::list_of;

        // The squares an axis coordinate falls in: two when it lies within square_boundary of an inner boundary.
        __device__ __forceinline__ int intervals(Real x, int K, Real boundary, int* held) {
            const Real y = x * K, r = roundf(y);
            if (r > 0 && r < K && magnitude(y - r) <= boundary * K) {
                held[0] = static_cast<int>(r) - 1;
                held[1] = static_cast<int>(r);
                return 2;
            }
            held[0] = interval_of(x, K);
            return 1;
        }

        __global__ void point_kernel(HandArrays a) {
            const int i = item();
            if (i >= a.point_count) {
                return;
            }
            const Pattern& p = a.patterns[list_of(a.point_first, a.pattern_count, i)];
            const int m = a.lattice, at = i - p.points, k = at / (m * m), l = at % (m * m);
            const V2 d = square_to_disc(
                {(k % p.send + (l % m + Real(0.5f)) / m) / p.send, (k / p.send + (l / m + Real(0.5f)) / m) / p.send});
            const Real z = sqrtf(most(0, Real(1) - d.x * d.x - d.y * d.y));
            const V3 w = d.x * p.from.t1 + d.y * p.from.t2 + z * p.from.m;
            const V2 t = disc_to_square({dot(w, p.to.t1), dot(w, p.to.t2)});
            int us[2], vs[2];
            const int nu = intervals(t.x, p.receive, a.square_boundary, us),
                      nv = intervals(t.y, p.receive, a.square_boundary, vs);
            int* row = a.quarters + p.bins + k * p.receive * p.receive;
            for (int j = 0; j < nu * nv; ++j) {
                atomicAdd(row + us[j % nu] + p.receive * vs[j / nu], 4 / (nu * nv));
            }
        }
        __global__ void mark_kernel(HandArrays a, char* flags) {
            const int b = item();
            if (b < a.bin_count) {
                flags[b] = a.quarters[b] > 0;
            }
        }
        // The first held bin of each row.
        __global__ void row_kernel(HandArrays a) {
            const int r = item();
            if (r > a.row_count) {
                return;
            }
            int bin = a.bin_count;
            if (r < a.row_count) {
                int lo = 0, hi = a.pattern_count;
                while (hi - lo > 1) {
                    const int mid = (lo + hi) / 2;
                    (a.patterns[mid].rows <= r ? lo : hi) = mid;
                }
                const Pattern& p = a.patterns[lo];
                bin = p.bins + (r - p.rows) * p.receive * p.receive;
            }
            int lo = 0, hi = a.held_count;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (a.held[mid] < bin) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            a.row_first[r] = lo;
        }

        __device__ __forceinline__ int pattern_of(const HandArrays& a, int piece) {
            const HandPart& part = a.parts[a.in.part[piece]];
            return part.pattern[a.in.face[piece] == part.face_a ? 0 : 1];
        }
        __global__ void count_kernel(HandArrays a, int* entries, int* values) {
            const int p = item();
            if (p >= a.piece_count) {
                return;
            }
            entries[p] = 2 * a.face_squares[a.in.face[p]];
            const int way = pattern_of(a, p);
            values[p] = 0;
            if (way >= 0) {
                const Pattern& w = a.patterns[way];
                values[p] = a.row_first[w.rows + w.send * w.send] - a.row_first[w.rows];
            }
        }
        __global__ void value_kernel(HandArrays a, int count, int* rows, int* cols, Real* vals) {
            const int i = item();
            if (i >= count) {
                return;
            }
            const int p = list_of(a.value_first, a.piece_count, i);
            const Pattern& w = a.patterns[pattern_of(a, p)];
            const int bin = a.held[a.row_first[w.rows] + i - a.value_first[p]], at = bin - w.bins,
                      receivers = w.receive * w.receive;
            rows[i] = a.entry_first[a.in.twin[p]] + at % receivers;
            cols[i] = a.entry_first[p] + w.send * w.send + at / receivers;
            vals[i] = static_cast<Real>(a.quarters[bin]) / static_cast<Real>(4 * a.lattice * a.lattice);
        }

    }  // namespace

    void share_points(const HandArrays& a, cudaStream_t s) {
        point_kernel<<<blocks(a.point_count), BLOCK, 0, s>>>(a);
    }
    void mark_bins(const HandArrays& a, char* flags, cudaStream_t s) {
        mark_kernel<<<blocks(a.bin_count), BLOCK, 0, s>>>(a, flags);
    }
    void find_rows(const HandArrays& a, cudaStream_t s) {
        row_kernel<<<blocks(a.row_count + 1), BLOCK, 0, s>>>(a);
    }
    void count_values(const HandArrays& a, int* entries, int* values, cudaStream_t s) {
        count_kernel<<<blocks(a.piece_count), BLOCK, 0, s>>>(a, entries, values);
    }
    void write_values(const HandArrays& a, int count, int* rows, int* cols, Real* vals, cudaStream_t s) {
        value_kernel<<<blocks(count), BLOCK, 0, s>>>(a, count, rows, cols, vals);
    }

}  // namespace bolt::device_hand
