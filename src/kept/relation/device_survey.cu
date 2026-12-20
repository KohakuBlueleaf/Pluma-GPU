#include "device_survey.hpp"
#include "resident.hpp"
#include "bolt/unified/ray_share.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <bit>
#include <cfloat>
#include <stdexcept>

namespace bolt::resident {
    namespace {
        using Key = unsigned long long;
        constexpr int threads = 256;
        void checked(cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(error));
        }

        // The count is device-owned. Unused slots sort after all real keys, even
        // when the number of pieces is an exact power of two.
        struct Scratch {
            Key *keys, *sorted;
            int *ids, *order;
            Real* position;
            void* temp;
            size_t bytes, total;
            int bits;
            Scratch(void* base, int capacity, int pieces, bool departure) {
                bits = 32 + int(std::bit_width(unsigned(pieces)));
                size_t offset = 0;
                auto take = [&](size_t n) -> void* {
                    void* p = base ? static_cast<char*>(base) + offset : nullptr;
                    offset += (n + 255) & ~size_t(255);
                    return p;
                };
                keys = static_cast<Key*>(take(capacity * sizeof(Key)));
                sorted = static_cast<Key*>(take(capacity * sizeof(Key)));
                ids = static_cast<int*>(take(capacity * sizeof(int)));
                order = static_cast<int*>(take(capacity * sizeof(int)));
                position = static_cast<Real*>(take(departure ? pieces * sizeof(Real) : 0));
                bytes = 0;
                checked(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted, ids, order, capacity, 0, bits));
                temp = take(bytes);
                total = offset;
            }
            void sort(int n, cudaStream_t stream) {
                checked(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, sorted, ids, order, n, 0, bits, stream));
            }
        };

        struct Stat {
            Real neff, spread, noise;
            __device__ bool carries() const { return neff > 0 && spread > SIGNIFICANT_SDS * noise; }
            __device__ Real significant() const { return carries() ? spread : 0; }
        };
        __device__ Stat statistic(Real chi, int cells, Real sum, Real square) {
            if (!(sum > 0 && square > 0) || cells < 1)
                return {};
            Real n = sum * sum / square;
            return {n, chi - Real(cells - 1) / n, sqrtf(2.f * Real(cells - 1)) / n};
        }
        template <int N> __device__ Stat stat(const Real (&bins)[N], const Real* measure, Real sum, Real square) {
            if (!(sum > 0))
                return {};
            Real chi = 0;
            int cells = 0;
            for (int i = 0; i < N; ++i)
                if (measure[i] > 0) {
                    Real d = bins[i] / sum - measure[i];
                    chi += d * d / measure[i];
                    ++cells;
                }
            return statistic(chi, cells, sum, square);
        }
        __device__ Real share(Real n, Real spread, Real receiver) {
            const Real a = n * spread * receiver;
            if (!(a > 1))
                return 0;
            const Real root = a + receiver - a * receiver;
            return 1.f - (root >= 0 ? (receiver + sqrtf(root)) / (a + receiver) : receiver / (a + receiver));
        }
        __device__ int quarter(Vec2 st, Vec2 median) {
            return int(st.x >= median.x) + 2 * int(st.y >= median.y);
        }
        __device__ Real axis(Vec2 p, int k) {
            return k ? p.y : p.x;
        }

        // Adaptive pieces are rare. Clip a fan of triangles instead of imposing a
        // vertex limit on an entry polygon. Four half planes add at most four vertices.
        __device__ __noinline__ Real box_area(const answer_kernel::View& v, int piece, Vec2 lo, Vec2 hi) {
            Real area = 0;
            for (int p = v.entry_poly_first[piece]; p < v.entry_poly_first[piece + 1]; ++p) {
                const int first = v.poly_vertex_first[p];
                for (int j = first + 2; j < v.poly_vertex_first[p + 1]; ++j) {
                    Vec2 a[8] = {v.vertices[first], v.vertices[j - 1], v.vertices[j]}, b[8];
                    int n = 3;
                    for (int plane = 0; plane < 4 && n; ++plane) {
                        const int k = plane / 2;
                        const bool upper = plane & 1;
                        const Real edge = axis(upper ? hi : lo, k);
                        Vec2 prev = a[n - 1];
                        Real d0 = axis(prev, k) - edge;
                        int m = 0;
                        for (int i = 0; i < n; ++i) {
                            const Vec2 cur = a[i];
                            const Real d1 = axis(cur, k) - edge;
                            if ((d0 < 0 && d1 > 0) || (d0 > 0 && d1 < 0)) {
                                const Real u = d0 / (d0 - d1);
                                b[m++] = {prev.x + u * (cur.x - prev.x), prev.y + u * (cur.y - prev.y)};
                            }
                            if (upper ? d1 <= 0 : d1 >= 0)
                                b[m++] = cur;
                            prev = cur;
                            d0 = d1;
                        }
                        n = m;
                        for (int i = 0; i < n; ++i)
                            a[i] = b[i];
                    }
                    for (int i = 2; i < n; ++i)
                        area += 0.5f * fabsf((a[i - 1].x - a[0].x) * (a[i].y - a[0].y) -
                                             (a[i - 1].y - a[0].y) * (a[i].x - a[0].x));
                }
            }
            return area;
        }
        struct Bounds {
            Vec2 lo, hi;
            Real area;
            __device__ Bounds(const answer_kernel::View& v, int piece) {
                lo = {FLT_MAX, FLT_MAX};
                hi = {-FLT_MAX, -FLT_MAX};
                for (int i = v.poly_vertex_first[v.entry_poly_first[piece]];
                     i < v.poly_vertex_first[v.entry_poly_first[piece + 1]]; ++i) {
                    const Vec2 a = v.vertices[i];
                    lo = {fminf(a.x, lo.x), fminf(a.y, lo.y)};
                    hi = {fmaxf(a.x, hi.x), fmaxf(a.y, hi.y)};
                }
                area = box_area(v, piece, lo, hi);
            }
            __device__ Real cut(const answer_kernel::View& v, int piece, int k, int i, int side) const {
                Real l = axis(lo, k), h = axis(hi, k);
                if (i == 0)
                    return l;
                if (i == side)
                    return h;
                const Real target = area * (Real(i) / side);
                for (;;) {
                    const Real mid = 0.5f * (l + h);
                    if (!(l < mid && mid < h))
                        return mid;
                    Vec2 end = hi;
                    (k ? end.y : end.x) = mid;
                    (box_area(v, piece, lo, end) < target ? l : h) = mid;
                }
            }
        };
        struct Samples {
            const Event* events;
            const PrivateExit* exits;
            const int* order;
            __device__ Vec2 point(int j) const { return events ? events[order[j]].st : exits[order[j]].st; }
            __device__ Real weight(int j, int ch) const {
                if (!events)
                    return exits[order[j]].weight;
                const auto w = events[order[j]].weight;
                return ch == 0 ? w.x : ch == 1 ? w.y : w.z;
            }
        };
        // Once per adaptive bundle. Each segment owns [first,end) scratch slots.
        // side^2 <= sample_count / CHI_SQUARE_MIN_EXPECTED, so bins and the two
        // arrays of interior cuts together fit in one slot per sample.
        __device__ __noinline__ Real adaptive(const answer_kernel::View& v, int piece, Samples samples, int first,
                                              int end, int ch, int side, Real sum, Real square, Real* scratch) {
            const Bounds b(v, piece);
            if (!(b.area > 0 && sum > 0))
                return 0;
            Real *xs = scratch + first, *ys = xs + side + 1, *bins = ys + side + 1;
            for (int k = 0; k <= side; ++k) {
                xs[k] = b.cut(v, piece, 0, k, side);
                ys[k] = b.cut(v, piece, 1, k, side);
            }
            for (int i = 0; i < side * side; ++i)
                bins[i] = 0;
            for (int i = first; i < end; ++i) {
                const Vec2 st = samples.point(i);
                int x = 0, y = 0;
                while (x + 1 < side && st.x >= xs[x + 1])
                    ++x;
                while (y + 1 < side && st.y >= ys[y + 1])
                    ++y;
                bins[x + side * y] += samples.weight(i, ch);
            }
            Real chi = 0;
            int cells = 0;
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                    const Real m = box_area(v, piece, {xs[x], ys[y]}, {xs[x + 1], ys[y + 1]}) / b.area;
                    if (m > 0) {
                        const Real d = bins[x + side * y] / sum - m;
                        chi += d * d / m;
                        ++cells;
                    }
                }
            return statistic(chi, cells, sum, square).significant();
        }
        struct Input {
            const Meta* meta;
            const Event* events;
            const int* origin;
            const ShareCell* cells;
            const PrivateExit* exits;
            const int* count;
            int capacity;
        };
        __global__ void keys(Input in, Scratch s) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.capacity)
                return;
            s.ids[i] = i;
            Key k = ~Key(0);
            if (i < *in.count) {
                if (in.events) {
                    const auto e = in.events[i];
                    k = (Key(in.meta[e.cell].pieces + e.piece) << 32) | unsigned(in.origin[i]);
                } else {
                    const auto e = in.exits[i];
                    const int piece = in.meta[e.cell].answer.out_ref_piece[e.out];
                    k = (Key(in.cells[e.cell].piece_base + piece) << 32) | unsigned(e.out);
                }
            }
            s.keys[i] = k;
        }
        // Each event bundle is (piece,origin). Private samples pool position by
        // piece before computing the directional contribution for each OUT.
        template <bool Private> __global__ void positions(Input in, Scratch s, Real* result) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int n = min(*in.count, in.capacity);
            if (i >= n)
                return;
            const Key key = s.sorted[i];
            const int flat = int(key >> 32);
            if (i && (Private ? int(s.sorted[i - 1] >> 32) == flat : s.sorted[i - 1] == key))
                return;
            const int id = s.order[i];
            const int cell = Private ? in.exits[id].cell : in.events[id].cell;
            const int pc = Private ? flat - in.cells[cell].piece_base : in.events[id].piece;
            const SurveyGrid& grid = in.cells[cell].grid[pc];
            if (!Private && !(grid.receiver > 0))
                return;
            Samples samples{in.events, in.exits, s.order};
            int end = i;
            Real total = 0, sq = 0;
            do {
                const auto w = Private ? Colour{} : in.events[s.order[end]].weight;
                const Real x = Private ? samples.weight(end, 0) : (w.x + w.y + w.z) / 3.f;
                total += x;
                sq += x * x;
                ++end;
            } while (end < n && (Private ? int(s.sorted[end] >> 32) == flat : s.sorted[end] == key));
            if (!(sq > 0))
                return;
            const int side = int(sqrtf(fminf(Real(end - i), total * total / sq) / CHI_SQUARE_MIN_EXPECTED));
            Real best = 0;
            for (int ch = 0; ch < (Private ? 1 : 3); ++ch) {
                Real bins[4]{}, sum = 0, square = 0;
                for (int j = i; j < end; ++j) {
                    const Real w = samples.weight(j, ch);
                    sum += w;
                    square += w * w;
                    bins[quarter(samples.point(j), grid.median)] += w;
                }
                if (!(square > 0))
                    continue;
                const Real pooled = side >= 3 ? adaptive(in.meta[cell].answer, pc, samples, i, end, ch, side, sum,
                                                         square, reinterpret_cast<Real*>(s.keys))
                                              : stat(bins, grid.measure, sum, square).significant();
                if (Private) {
                    s.position[flat] = pooled;
                    return;
                }
                const Stat own = stat(bins, grid.quarter, sum, square);
                best = fmaxf(best, share(own.neff, fmaxf(pooled, own.significant()), grid.receiver));
            }
            if (best > 0)
                atomicMax(reinterpret_cast<unsigned*>(result + flat), __float_as_uint(best));
        }
        __global__ void private_out(Input in, Scratch s, Real* result) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x, n = min(*in.count, in.capacity);
            if (i >= n || (i && s.sorted[i - 1] == s.sorted[i]))
                return;
            const PrivateExit first = in.exits[s.order[i]];
            const auto& cell = in.cells[first.cell];
            const Real receiver = cell.receiver[first.out];
            if (!(receiver > 0))
                return;
            const auto& v = in.meta[first.cell].answer;
            const int pc = v.out_ref_piece[first.out], square = first.out - v.out_group_first[pc];
            const auto& grid = cell.grid[pc];
            Real bins[16]{}, measure[16], folded[4]{}, q[4]{}, sum = 0, sq = 0;
            for (int j = i; j < n && s.sorted[j] == s.sorted[i]; ++j) {
                const auto x = in.exits[s.order[j]];
                const auto& frame = v.faces[x.face].frame;
                const Vec2 uv = answer_kernel::disc_to_square({dot(x.direction, frame.t1), dot(x.direction, frame.t2)});
                const int du = uv.x * v.K - square % v.K >= 0.5f, dv = uv.y * v.K - square / v.K >= 0.5f;
                bins[quarter(x.st, grid.median) + 4 * du + 8 * dv] += x.weight;
                sum += x.weight;
                sq += x.weight * x.weight;
            }
            for (int k = 0; k < 16; ++k) {
                measure[k] = 0.25f * grid.quarter[k % 4];
                q[k % 4] += measure[k];
                folded[k % 4] += bins[k];
            }
            const Stat entry = stat(bins, measure, sum, sq), quarters = stat(folded, q, sum, sq);
            const Real dir = entry.carries() ? fmaxf(0.f, entry.spread - quarters.spread) : 0.f;
            const Real spread = fmaxf(s.position[cell.piece_base + pc] + dir, entry.significant());
            result[cell.out_base + first.out] = share(entry.neff, spread, receiver);
        }
        template <bool Private> void run(Input in, int pieces, Real* shares, void* workspace, cudaStream_t stream) {
            if (!in.capacity || !pieces)
                return;
            Scratch s(workspace, in.capacity, pieces, Private);
            const int blocks = (in.capacity + threads - 1) / threads;
            keys<<<blocks, threads, 0, stream>>>(in, s);
            s.sort(in.capacity, stream);
            positions<Private><<<blocks, threads, 0, stream>>>(in, s, shares);
            if constexpr (Private)
                private_out<<<blocks, threads, 0, stream>>>(in, s, shares);
            checked(cudaGetLastError());
        }
    }  // namespace
    size_t private_workspace_bytes(int capacity, int pieces, int) {
        return capacity ? Scratch(nullptr, capacity, pieces, true).total : 0;
    }
    void reduce_private(PrivateBatch b, cudaStream_t stream) {
        run<true>({b.meta, nullptr, nullptr, b.cells, b.exits, b.count, b.capacity}, b.piece_count, b.r_o, b.workspace,
                  stream);
    }
    size_t survey_workspace_bytes(int capacity, int pieces) {
        return capacity ? Scratch(nullptr, capacity, pieces, false).total : 0;
    }
    void reduce_events(DeviceSurvey survey, const Meta* cells, const Event* events, const int* origins,
                       const int* count, int capacity, void* workspace, cudaStream_t stream) {
        checked(cudaMemsetAsync(survey.shares, 0, survey.pieces * sizeof(Real), stream));
        run<false>({cells, events, origins, survey.grids, nullptr, count, capacity}, survey.pieces, survey.shares,
                   workspace, stream);
    }
}  // namespace bolt::resident
