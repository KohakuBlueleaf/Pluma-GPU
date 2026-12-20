#include "bolt/backend/solve/transport.hpp"
#ifdef BOLT_CUDA_SOLVE
#include "bolt/backend/solve/setup_gpu.hpp"
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <type_traits>

namespace bolt {

    namespace {

        // Borrow the handover followed by the empty-space table without three
        // temporary concatenations. The original row and column orders are unchanged.
        template <class T> struct Joined {
            const std::vector<T>& a;
            const std::vector<T>& b;
            std::size_t size() const { return a.size() + b.size(); }
            T operator[](std::size_t k) const { return k < a.size() ? a[k] : b[k - a.size()]; }
        };

        template <class I, class V> SparseRows csr(int rows, const I& r, const I& c, const V& v) {
            SparseRows a;
            a.start.assign(static_cast<std::size_t>(rows) + 1, 0);
            constexpr bool borrowed = std::is_same_v<I, Joined<int>>;
            const bool split = borrowed && r.size() > 1000000;
            if (!split) {
                a.cols.resize(r.size());
                a.vals.resize(r.size());
            }
            // The triplets in ranges, each range's triplets of a row after the earlier ranges' (a
            // row's values in the triplets' order, as one pass in order would put them): in parallel
            // where the triplets are many.
            const std::size_t n = r.size();
            const int ranges = split ? std::clamp(omp_get_max_threads() - 2, 2, 12) : (n > 1000000 ? 16 : 1);
            std::vector<std::vector<int>> count(static_cast<std::size_t>(ranges));
            const auto range = [&](int p) {
                return n * static_cast<std::size_t>(p) / static_cast<std::size_t>(ranges);
            };
#pragma omp parallel for schedule(static, 1) if (ranges > 1)
            for (int p = 0; p < ranges + (split ? 2 : 0); ++p) {
                // Zero-fill the two output arrays alongside independent counts.
                if (p == ranges) {
                    a.cols.resize(n);
                    continue;
                }
                if (p == ranges + 1) {
                    a.vals.resize(n);
                    continue;
                }
                std::vector<int>& k = count[static_cast<std::size_t>(p)];
                k.assign(static_cast<std::size_t>(rows), 0);
                for (std::size_t t = range(p); t < range(p + 1); ++t) {
                    k[static_cast<std::size_t>(r[t])] += 1;
                }
            }
            if (split) {
                // Sum contiguous counter spans before the single row prefix.
                // Each row owns its range cursors, preserving source order.
#pragma omp parallel for schedule(static)
                for (int first = 0; first < rows; first += 1024) {
                    const int end = std::min(first + 1024, rows);
                    for (const auto& k : count) {
#pragma omp simd
                        for (int i = first; i < end; ++i)
                            a.start[i + 1] += k[i];
                    }
                }
                for (int i = 0; i < rows; ++i)
                    a.start[i + 1] += a.start[i];
#pragma omp parallel for schedule(static)
                for (int first = 0; first < rows; first += 1024) {
                    int cursor[1024];
                    const int length = std::min(1024, rows - first);
                    std::copy_n(a.start.data() + first, length, cursor);
                    for (auto& k : count) {
#pragma omp simd
                        for (int j = 0; j < length; ++j) {
                            const int size = k[first + j];
                            k[first + j] = cursor[j];
                            cursor[j] += size;
                        }
                    }
                }
            } else
                for (int i = 0; i < rows; ++i) {
                    int at = a.start[static_cast<std::size_t>(i)];
                    for (int p = 0; p < ranges; ++p) {
                        int& k = count[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)];
                        const int here = k;
                        k = at;  // now the range's cursor in the row
                        at += here;
                    }
                    a.start[static_cast<std::size_t>(i) + 1] = at;
                }
#pragma omp parallel for schedule(static, 1) if (ranges > 1)
            for (int p = 0; p < ranges; ++p) {
                std::vector<int>& fill = count[static_cast<std::size_t>(p)];
                for (std::size_t t = range(p); t < range(p + 1); ++t) {
                    const std::size_t at = static_cast<std::size_t>(fill[static_cast<std::size_t>(r[t])]++);
                    a.cols[at] = c[t];
                    a.vals[at] = v[t];
                }
            }
            return a;
        }

    }  // namespace

    Transport make_transport(const AssembledScene& scene, const StorageMode& mode, bool borrow) {
        const int n = scene.numbering.entry_count;
        const Triplets& h = scene.handover;
        const Triplets& g = scene.table.G;
        std::vector<int> rows, cols;
        std::vector<Real> vals;
        Transport t;
        t.sink.assign(static_cast<std::size_t>(n), 0.0);
        t.lost.assign(static_cast<std::size_t>(n), 0.0);
        t.lines.assign(static_cast<std::size_t>(n), 0.0);
        std::vector<Real> column(static_cast<std::size_t>(n), 0.0);
        bool gpu_built = false;
#ifdef BOLT_CUDA_SOLVE
        if constexpr (std::is_same_v<Real, float>) {
            const char* gs = std::getenv("BOLT_SOLVE_GPU_SETUP");
            if (gs && std::strcmp(gs, "1") == 0 && mode.format == BlockFormat::SPARSE && n > 0) {
                const std::size_t total = h.vals.size() + g.vals.size();
                t.H.start.resize(static_cast<std::size_t>(n) + 1);
                t.H.cols.resize(total);
                t.H.vals.resize(total);
                gpu_built = cuda::build_transport_csr_gpu(
                    n, h.rows.data(), h.cols.data(), h.vals.data(), h.vals.size(), g.rows.data(), g.cols.data(),
                    g.vals.data(), g.vals.size(), t.H.start.data(), t.H.cols.data(), t.H.vals.data(), column.data());
            }
        }
#endif
        borrow = borrow && mode.format == BlockFormat::SPARSE;
        if (!gpu_built) {
            if (borrow) {
                t.H = csr(n, Joined<int>{h.rows, g.rows}, Joined<int>{h.cols, g.cols}, Joined<Real>{h.vals, g.vals});
            } else {
                rows = h.rows;
                cols = h.cols;
                vals = h.vals;
                rows.insert(rows.end(), g.rows.begin(), g.rows.end());
                cols.insert(cols.end(), g.cols.begin(), g.cols.end());
                vals.insert(vals.end(), g.vals.begin(), g.vals.end());
                t.H = csr(n, rows, cols, vals);
            }
            const auto accumulate = [&](const std::vector<int>& keys, const std::vector<Real>& weights) {
                for (std::size_t k = 0; k < weights.size(); ++k) {
                    column[static_cast<std::size_t>(keys[k])] += weights[k];
                }
            };
            if (borrow) {
                accumulate(h.cols, h.vals);
                accumulate(g.cols, g.vals);
            } else {
                accumulate(cols, vals);
            }
        }
        for (int e = 0; e < n; ++e) {
            if (scene.faces.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(e);
            t.sink[i] = scene.table.sink.empty() ? Real(0) : scene.table.sink[i];
            t.lines[i] = scene.table.lines.empty() ? Real(0) : scene.table.lines[i];
            t.lost[i] = 1.0 - column[i] - t.sink[i] - t.lines[i];
        }
        t.mode = mode;
        if (mode.format == BlockFormat::SPARSE) {
            return t;
        }
        // The groups of H: every piece of the scene, its out-entries a column group and
        // its in-entries a row group, numbered compactly a piece after another.
        const Interface& faces = scene.faces;
        const int pieces = static_cast<int>(faces.pieces.size());
        CellEntries groups;
        groups.pieces.resize(static_cast<std::size_t>(pieces));
        std::vector<int> column_of(static_cast<std::size_t>(n), -1), row_of(static_cast<std::size_t>(n), -1);
        for (int p = 0; p < pieces; ++p) {
            const int squares = faces.squares_of(faces.pieces[static_cast<std::size_t>(p)].cell);
            groups.in_group.push_back({groups.in_count(), squares});
            groups.out_group.push_back({groups.out_count(), squares});
            for (int q = 0; q < squares; ++q) {
                const int out = faces.entry(p, SIDE_OUT, q), in = faces.entry(p, SIDE_IN, q);
                column_of[static_cast<std::size_t>(out)] = groups.in_count();
                row_of[static_cast<std::size_t>(in)] = groups.out_count();
                groups.in_ref.push_back({p, q});
                groups.out_ref.push_back({p, q});
                t.column_entry.push_back(out);
                t.row_entry.push_back(in);
            }
        }
        Block block;
        block.from = {SetKind::IN, 0};
        block.to = {SetKind::OUT, 0};
        SparseBlock table;
        table.rows.reserve(vals.size());
        table.cols.reserve(vals.size());
        table.vals.reserve(vals.size());
        for (std::size_t k = 0; k < vals.size(); ++k) {
            table.rows.push_back(row_of[static_cast<std::size_t>(rows[k])]);
            table.cols.push_back(column_of[static_cast<std::size_t>(cols[k])]);
            table.vals.push_back(Colour{vals[k], vals[k], vals[k]});
        }
        block.payload = std::move(table);
        t.stored = convert_block(block, groups, mode);
        return t;
    }

    void apply_transport(const Transport& transport, const std::vector<Colour>& x, std::vector<Colour>& y) {
        y.assign(x.size(), Colour{});
        if (transport.mode.format != BlockFormat::SPARSE) {
            // The converted block on the compact numbering: gather, apply, scatter.
            std::vector<Colour> xc(transport.column_entry.size()), yc(transport.row_entry.size());
            for (std::size_t j = 0; j < xc.size(); ++j) {
                xc[j] = x[static_cast<std::size_t>(transport.column_entry[j])];
            }
            apply_block(transport.stored, xc, yc);
            for (std::size_t i = 0; i < yc.size(); ++i) {
                y[static_cast<std::size_t>(transport.row_entry[i])] = yc[i];
            }
            return;
        }
        const SparseRows& h = transport.H;
        const int rows = h.rows();
        // In parallel only where the product is large enough to pay for the threads.
#pragma omp parallel for schedule(static) if (h.vals.size() > 500000)
        for (int i = 0; i < rows; ++i) {
            Colour s{};
            for (int k = h.start[static_cast<std::size_t>(i)]; k < h.start[static_cast<std::size_t>(i) + 1]; ++k) {
                s = s + h.vals[static_cast<std::size_t>(k)] *
                            x[static_cast<std::size_t>(h.cols[static_cast<std::size_t>(k)])];
            }
            y[static_cast<std::size_t>(i)] = s;
        }
    }

    BlockCost transport_cost(const Transport& transport) {
        if (transport.mode.format != BlockFormat::SPARSE) {
            return cost_of(transport.stored);
        }
        BlockCost c;
        c.stored = c.multiply_adds = static_cast<long>(transport.H.vals.size());
        return c;
    }

    SparseRows transposed(const SparseRows& a, int columns) {
        std::vector<int> r, c;
        std::vector<Real> v;
        for (int i = 0; i < a.rows(); ++i) {
            for (int k = a.start[static_cast<std::size_t>(i)]; k < a.start[static_cast<std::size_t>(i) + 1]; ++k) {
                r.push_back(a.cols[static_cast<std::size_t>(k)]);
                c.push_back(i);
                v.push_back(a.vals[static_cast<std::size_t>(k)]);
            }
        }
        return csr(columns, r, c, v);
    }

}  // namespace bolt
