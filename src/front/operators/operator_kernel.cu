// The kernels of operator_arrays.hpp. The parts' are one thread an exit, the exits of a column side by side, so a
// warp works on a few columns of nearly equal length.
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "operator_arrays.hpp"

namespace bolt::device_operators {

    namespace {

        constexpr int BLOCK = 256;

        int blocks(int n) {
            return (n + BLOCK - 1) / BLOCK;
        }

        __global__ void hand_sums(Receivers a) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= a.values) {
                return;
            }
            const int col = a.cols[k];
            atomicAdd(&a.weight[col], a.vals[k]);
            atomicAdd(&a.sum[col], a.vals[k] * a.direct[a.rows[k]]);
        }

        __global__ void hand_means(Receivers a) {
            const int g = blockIdx.x * blockDim.x + threadIdx.x;
            if (g < a.entries && a.weight[g] > Real(0)) {
                a.spread[g] = a.sum[g] / a.weight[g];
            }
        }

        // needed_share (unified/ray_share.cpp), the same arithmetic.
        __device__ Real needed(ProductBeam beam, Real receiver) {
            if (!(beam.spread > Real(0)) || !(receiver > Real(0)) || !(beam.n_eff > Real(0))) {
                return Real(0);
            }
            const Real a = beam.n_eff * beam.spread * receiver;
            const Real c = receiver;
            if (!(a > Real(1))) {
                return Real(0);
            }
            const Real root = a + c - a * c;
            const Real f = root >= Real(0) ? (c + sqrtf(root)) / (a + c) : c / (a + c);
            return Real(1) - f;
        }

        __global__ void share_places(Shares a) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= a.places) {
                return;
            }
            // The last cell that starts at or before the place.
            int low = 0, high = a.cell_count;
            while (high - low > 1) {
                const int mid = (low + high) / 2;
                if (a.cells[mid].r_first <= i) {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            const ShareCell c = a.cells[low];
            const int local = i - c.r_first;
            Real r = a.constant;
            if (a.needed) {
                r = needed(a.beam[c.beam_first + local], a.spread[a.outs[c.out_first + local / c.slots]]);
            }
            a.r[i] = r;
        }

        __global__ void column_fill(Parts a) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= a.column_count) {
                return;
            }
            const PartColumn c = a.columns[j];
            for (int k = 0; k < c.count; ++k) {
                a.column_of[c.flat_first + k] = j;
            }
        }

        __global__ void exit_shares(Parts a) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            if (x >= a.flat) {
                return;
            }
            const PartColumn c = a.columns[a.column_of[x]];
            const int local = x - c.flat_first;
            const ProductExit& e = a.exits[c.first_exit + local];
            Real r = Real(1);
            if (e.field_law) {
                r = a.r[c.share_at + e.out * c.slots];
                if (c.fine_at >= 0) {
                    const Real f = a.fine[c.fine_at + local];
                    r = f + (Real(1) - f) * r;
                }
            }
            a.share[x] = r;
            a.adds[x] = static_cast<unsigned char>((r > Real(0) ? KEPT : 0) | (r < Real(1) ? MIXED : 0));
        }

        __global__ void exit_leads(Parts a) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            if (x >= a.flat) {
                return;
            }
            const PartColumn c = a.columns[a.column_of[x]];
            const int local = x - c.flat_first;
            const int out = a.exits[c.first_exit + local].out;
            unsigned char first = a.adds[x];
            for (int k = 0; k < local && first; ++k) {
                if (a.exits[c.first_exit + k].out == out) {
                    first &= static_cast<unsigned char>(~a.adds[c.flat_first + k]);
                }
            }
            a.kept_lead[x] = (first & KEPT) ? 1 : 0;
            a.mixed_lead[x] = (first & MIXED) ? 1 : 0;
        }

        __global__ void column_starts(Parts a) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j > a.column_count) {
                return;
            }
            const int at = j < a.column_count ? a.columns[j].flat_first : a.flat;
            a.kept_first[j] = a.kept_scan[at];
            a.mixed_first[j] = a.mixed_scan[at];
        }

        // A leading exit writes its row: its place among its column's rows is the count of leads of smaller
        // out-entry; its value the column's exits of its out-entry, added in their order.
        __global__ void block_values(Parts a) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            if (x >= a.flat || (!a.kept_lead[x] && !a.mixed_lead[x])) {
                return;
            }
            const int j = a.column_of[x];
            const PartColumn c = a.columns[j];
            const int out = a.exits[c.first_exit + x - c.flat_first].out;
            int kept_rank = 0, mixed_rank = 0;
            V3 kept{0, 0, 0}, mixed{0, 0, 0};
            for (int k = 0; k < c.count; ++k) {
                const ProductExit& e = a.exits[c.first_exit + k];
                const int y = c.flat_first + k;
                if (e.out < out) {
                    kept_rank += a.kept_lead[y];
                    mixed_rank += a.mixed_lead[y];
                } else if (e.out == out) {
                    const Real r = a.share[y];
                    const V3 w = e.weight;
                    if (a.adds[y] & KEPT) {
                        kept.x += r * w.x;
                        kept.y += r * w.y;
                        kept.z += r * w.z;
                    }
                    if (a.adds[y] & MIXED) {
                        const Real s = Real(1) - r;
                        mixed.x += s * w.x;
                        mixed.y += s * w.y;
                        mixed.z += s * w.z;
                    }
                }
            }
            if (a.kept_lead[x]) {
                a.kept_rows[a.kept_first[j] + kept_rank] = out;
                a.kept_vals[a.kept_first[j] + kept_rank] = kept;
            }
            if (a.mixed_lead[x]) {
                a.mixed_rows[a.mixed_first[j] + mixed_rank] = out;
                a.mixed_vals[a.mixed_first[j] + mixed_rank] = mixed;
            }
        }

        __global__ void column_first(Columns a) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j > a.entries) {
                return;
            }
            int lo = 0, hi = a.values;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (a.cols[mid] < j) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            a.first[j] = lo;
        }

        // A thread a column, its values added in their order onto what is given: the host's sums to the bit (the
        // rule divides by what is left of 1, where a last bit counts). volatile: no fused multiply-add.
        __global__ void column_reduce(Columns a) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= a.entries) {
                return;
            }
            Real reach = a.reach[j], column = a.column[j], kept = a.kept[j];
            for (int k = a.first[j]; k < a.first[j + 1]; ++k) {
                const Real v = a.vals[k], f = a.fine[a.rows[k]];
                volatile Real on = v * f;
                reach += on;
                column += v;
                kept = static_cast<Real>(kept + v * (1.0f - f));
            }
            a.reach[j] = reach;
            a.column[j] = column;
            a.kept[j] = kept;
        }

        __global__ void moment_reduce(Columns a) {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= a.entries || !a.wanted[j]) {
                return;
            }
            const Real d = a.denominator[j];
            Real sum[4] = {0, 0, 0, 0};
            for (int k = a.first[j]; k < a.first[j + 1]; ++k) {
                const Real f = a.fine[a.rows[k]];
                for (int i = 0; i < 4; ++i) {
                    volatile Real part = a.moments[4 * static_cast<std::size_t>(k) + i] * f / d;
                    sum[i] += part;
                }
            }
            for (int i = 0; i < 4; ++i) {
                a.line_moments[4 * static_cast<std::size_t>(j) + i] = sum[i];
            }
        }

    }  // namespace

    void column_sums(const Columns& a, void* stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        column_first<<<blocks(a.entries + 1), BLOCK, 0, s>>>(a);
        if (a.entries > 0) {
            column_reduce<<<blocks(a.entries), BLOCK, 0, s>>>(a);
        }
    }

    void line_moments(const Columns& a, void* stream) {
        if (a.entries > 0) {
            moment_reduce<<<blocks(a.entries), BLOCK, 0, static_cast<cudaStream_t>(stream)>>>(a);
        }
    }

    void receivers(const Receivers& a, void* stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        if (a.values > 0) {
            hand_sums<<<blocks(a.values), BLOCK, 0, s>>>(a);
        }
        if (a.entries > 0) {
            hand_means<<<blocks(a.entries), BLOCK, 0, s>>>(a);
        }
    }

    void shares(const Shares& a, void* stream) {
        if (a.places > 0) {
            share_places<<<blocks(a.places), BLOCK, 0, static_cast<cudaStream_t>(stream)>>>(a);
        }
    }

    std::size_t scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), count);
        return bytes;
    }

    // (kept_lead and mixed_lead hold flat + 1 places, the last one's value of no account.)
    void part_counts(const Parts& a, void* scratch, std::size_t bytes, void* stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        if (a.column_count > 0) {
            column_fill<<<blocks(a.column_count), BLOCK, 0, s>>>(a);
        }
        if (a.flat > 0) {
            exit_shares<<<blocks(a.flat), BLOCK, 0, s>>>(a);
            exit_leads<<<blocks(a.flat), BLOCK, 0, s>>>(a);
        }
        cub::DeviceScan::ExclusiveSum(scratch, bytes, a.kept_lead, a.kept_scan, a.flat + 1, s);
        cub::DeviceScan::ExclusiveSum(scratch, bytes, a.mixed_lead, a.mixed_scan, a.flat + 1, s);
        column_starts<<<blocks(a.column_count + 1), BLOCK, 0, s>>>(a);
    }

    void part_values(const Parts& a, void* stream) {
        if (a.flat > 0) {
            block_values<<<blocks(a.flat), BLOCK, 0, static_cast<cudaStream_t>(stream)>>>(a);
        }
    }

}  // namespace bolt::device_operators
