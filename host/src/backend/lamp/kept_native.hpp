#pragma once
#include "kept_columns.hpp"
#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/core/colour.hpp"
#ifdef BOLT_KEPT_RESIDENT
#include "src/kept/relation/kept_native_pub.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bolt::kept_native {

    struct Config {
        bool enabled = false;
        bool one_ray = false;
        bool gpu_pub = false;
        int stride = 1;
        int max_steps = 0;
        Real prune_tau = 0;
    };

    inline Config config() {
        Config c;
        if (const char* v = std::getenv("BOLT_KEPT_NATIVE_GPU_PUB"); v && std::strcmp(v, "1") == 0)
            c.gpu_pub = true;
        const char* en = std::getenv("BOLT_KEPT_NATIVE");
        if (!en || std::strcmp(en, "1") != 0)
            return c;
        c.enabled = true;
        if (const char* v = std::getenv("BOLT_KEPT_NATIVE_ONE_RAY"); v && std::strcmp(v, "1") == 0)
            c.one_ray = true;
        if (const char* v = std::getenv("BOLT_KEPT_NATIVE_STRIDE"); v && v[0] != '\0')
            c.stride = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("BOLT_KEPT_NATIVE_STEPS"); v && v[0] != '\0')
            c.max_steps = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("BOLT_KEPT_NATIVE_PRUNE"); v && v[0] != '\0') {
            double val = std::atof(v);
            c.prune_tau = val > 0.0 ? static_cast<Real>(val) : Real(0);
        }
        return c;
    }

    // Subsample IN-origins within each (cell, piece) by `stride`.
    // Returns `src[w]`: -1 if origin w is traced, or index of the nearest traced
    // neighbour on the same (cell, piece) whose column will be copied after trace.
    template <class Origins>
    std::vector<int> select_origins(const Origins& origins, const AssembledScene& scene, std::vector<char>& complete,
                                    int stride) {
        std::vector<int> src(origins.size(), -1);
        if (stride <= 1)
            return src;
        int prev_cell = -1, prev_piece = -1, last_traced = -1, pos = 0;
        for (std::size_t w = 0; w < origins.size(); ++w) {
            const auto& o = origins[w];
            if (o.set >= 0)
                continue;  // Always trace private origins.
            const int piece = scene.cell_entries[o.cell].in_ref[o.local].piece;
            if (o.cell != prev_cell || piece != prev_piece) {
                prev_cell = o.cell;
                prev_piece = piece;
                pos = 0;
                last_traced = static_cast<int>(w);
            }
            if (pos % stride == 0) {
                last_traced = static_cast<int>(w);
            } else {
                src[w] = last_traced;
                complete[w] = 1;
            }
            ++pos;
        }
        return src;
    }

    inline void fill_subsampled(const std::vector<int>& src, lamp_detail::Columns& out) {
        if (src.empty())
            return;
#pragma omp parallel for schedule(static)
        for (long w = 0; w < static_cast<long>(src.size()); ++w) {
            const int s = src[static_cast<std::size_t>(w)];
            if (s < 0)
                continue;
            const auto u = static_cast<std::size_t>(w);
            const auto v = static_cast<std::size_t>(s);
            out.rows[u] = out.rows[v];
            out.crossings[u] = out.crossings[v];
            out.incidents[u] = out.incidents[v];
            out.straight[u] = out.straight[v];
            out.straight_out[u] = out.straight_out[v];
            out.kept[u] = out.kept[v];
            out.absorbed[u] = out.absorbed[v];
            out.cut[u] = out.cut[v];
            out.unresolved[u] = out.unresolved[v];
            out.sink[u] = out.sink[v];
            out.lost[u] = out.lost[v];
            out.laid[u] = out.laid[v];
            out.dropped[u] = out.dropped[v];
        }
    }

    // Prune small deposits (max channel < tau) per origin and renormalize
    // surviving entries per channel to conserve total deposited flux.
    inline void prune_rows(lamp_detail::Columns& out, Real tau) {
        if (!(tau > Real(0)))
            return;
#pragma omp parallel for schedule(dynamic, 256)
        for (long w = 0; w < static_cast<long>(out.rows.size()); ++w) {
            auto& row = out.rows[static_cast<std::size_t>(w)];
            if (row.size() <= 1)
                continue;
            Colour before{}, kept_sum{};
            std::size_t keep = 0;
            for (const auto& [target, val] : row) {
                before = before + val;
                const Real m = std::max({std::fabs(val.x), std::fabs(val.y), std::fabs(val.z)});
                if (m >= tau) {
                    kept_sum = kept_sum + val;
                    ++keep;
                }
            }
            if (keep == 0 || keep == row.size())
                continue;
            const Colour scale{
                kept_sum.x > Real(0) ? before.x / kept_sum.x : Real(1),
                kept_sum.y > Real(0) ? before.y / kept_sum.y : Real(1),
                kept_sum.z > Real(0) ? before.z / kept_sum.z : Real(1),
            };
            std::size_t dst = 0;
            for (std::size_t i = 0; i < row.size(); ++i) {
                const auto& val = row[i].second;
                const Real m = std::max({std::fabs(val.x), std::fabs(val.y), std::fabs(val.z)});
                if (m >= tau) {
                    row[dst++] = {row[i].first, val * scale};
                }
            }
            row.resize(dst);
        }
    }

#ifdef BOLT_KEPT_RESIDENT
    // Isolated GPU-accelerated EntryRelation publisher (replaces CPU sharded CSR->CSC
    // transpose with CUB stable radix sort on device; keeps G output behind one function
    // so device-resident CSR handoff can plug in directly).
    template <class Origins, class Gather>
    EntryRelation publish_gpu(const AssembledScene& scene, const Origins& origins, lamp_detail::Columns& c,
                              const std::vector<char>& by_lines, const RelationMaking& made, KeptLedger* ledger,
                              bool flight, const std::vector<std::vector<Real>>& leaving, Gather gather) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        EntryRelation r;
        const auto& num = scene.numbering;
        const int n = num.unknown_count;
        r.entries = num.entry_count;
        r.unknowns = n;
        r.made = made;
        r.by_lines = by_lines;
        r.tagged = flight;
        std::vector<int> origin(n, -1);
        for (int w = 0; w < int(origins.size()); ++w)
            origin[origins[w].global] = w;
        r.row_start.assign(n + 1, 0);
        r.cross_start.assign(n + 1, 0);
        std::vector<int> inc_row_start(n + 1, 0);
        r.kept.resize(n);
        r.lost.resize(n);
        if (ledger) {
            *ledger = {};
            ledger->lines = made.lines;
            ledger->answers = made.answers;
            for (auto* p : {&ledger->emitted, &ledger->dropped, &ledger->absorbed, &ledger->cut, &ledger->unresolved,
                            &ledger->sink, &ledger->lost, &ledger->laid_in, &ledger->landed, &ledger->kept})
                p->resize(n);
        }
        auto merge = [&](auto& row) {
            for (std::size_t i = 1; i < row.size(); ++i)
                if (row[i - 1].first >= row[i].first) {
                    gather(row);
                    break;
                }
        };
#pragma omp parallel for schedule(dynamic, 1024)
        for (int g = 0; g < n; ++g) {
            const int w = origin[g];
            if (w < 0)
                continue;
            merge(c.rows[w]);
            merge(c.crossings[w]);
            merge(c.incidents[w]);
            merge(c.straight[w]);
            merge(c.straight_out[w]);
            r.row_start[g + 1] = int(c.rows[w].size());
            r.cross_start[g + 1] = int(c.crossings[w].size());
            int inc_cnt = 0;
            for (const auto& e : c.incidents[w])
                if (e.first >= num.entry_count)
                    ++inc_cnt;
            inc_row_start[g + 1] = inc_cnt;
            Colour landed{}, returned{};
            for (const auto& [target, value] : c.rows[w]) {
                if (target < num.entry_count && scene.faces.entry_side(target) == SIDE_IN)
                    returned = returned + value;
                else
                    landed = landed + value;
            }
            r.kept[g] = c.kept[w];
            r.lost[g] = c.kept[w] - (landed + returned);
            if (ledger) {
                ledger->emitted[g] = c.kept[w] + c.dropped[w];
                ledger->dropped[g] = c.dropped[w];
                ledger->absorbed[g] = c.absorbed[w];
                ledger->cut[g] = c.cut[w];
                ledger->unresolved[g] = c.unresolved[w];
                ledger->sink[g] = c.sink[w];
                ledger->lost[g] = c.lost[w];
                ledger->laid_in[g] = c.laid[w];
                ledger->landed[g] = landed;
                ledger->kept[g] = c.kept[w];
            }
        }
        std::partial_sum(r.row_start.begin(), r.row_start.end(), r.row_start.begin());
        std::partial_sum(r.cross_start.begin(), r.cross_start.end(), r.cross_start.begin());
        std::partial_sum(inc_row_start.begin(), inc_row_start.end(), inc_row_start.begin());
        const std::size_t nnz = static_cast<std::size_t>(r.row_start.back());
        const std::size_t inc_nnz = static_cast<std::size_t>(inc_row_start.back());
        r.row_out.resize(nnz);
        r.row_weight.resize(nnz);
        r.col_start.resize(n + 1);
        r.col_in.resize(nnz);
        r.col_weight.resize(nnz);
        r.cross_entry.resize(static_cast<std::size_t>(r.cross_start.back()));
        r.cross_weight.resize(static_cast<std::size_t>(r.cross_start.back()));
        std::vector<int> inc_row_col(inc_nnz);
        std::vector<Colour> inc_row_val(inc_nnz);
#pragma omp parallel for schedule(dynamic, 1024)
        for (int g = 0; g < n; ++g) {
            const int w = origin[g];
            if (w < 0)
                continue;
            int i = r.row_start[g];
            for (const auto& [target, value] : c.rows[w]) {
                r.row_out[i] = target;
                r.row_weight[i++] = value;
            }
            i = r.cross_start[g];
            for (const auto& [target, value] : c.crossings[w]) {
                r.cross_entry[i] = target;
                r.cross_weight[i++] = value;
            }
            i = inc_row_start[g];
            for (const auto& [target, value] : c.incidents[w]) {
                if (target >= num.entry_count) {
                    inc_row_col[i] = target;
                    inc_row_val[i++] = value;
                }
            }
        }
        const auto t_pack = Clock::now();
        if constexpr (std::is_same_v<Real, float>) {
            if (!transpose_rgb_csr_to_csc_gpu(
                    n, n, r.row_start.data(), r.row_out.data(), reinterpret_cast<const float*>(r.row_weight.data()),
                    nnz, r.col_start.data(), r.col_in.data(), reinterpret_cast<float*>(r.col_weight.data())))
                throw std::runtime_error("kept: GPU row transpose failed");
            r.inc_start.resize(n + 1);
            if (inc_nnz > 0) {
                r.inc_in.resize(inc_nnz);
                r.inc_weight.resize(inc_nnz);
                if (!transpose_rgb_csr_to_csc_gpu(n, n, inc_row_start.data(), inc_row_col.data(),
                                                  reinterpret_cast<const float*>(inc_row_val.data()), inc_nnz,
                                                  r.inc_start.data(), r.inc_in.data(),
                                                  reinterpret_cast<float*>(r.inc_weight.data())))
                    throw std::runtime_error("kept: GPU incident transpose failed");
            }
        }
        const auto t_gpu = Clock::now();
        for (std::size_t w = 0; w < origins.size(); ++w) {
            for (auto [g, v] : c.straight[w])
                r.straight_inc.push_back({origins[w].global, g, v});
            for (auto [g, v] : c.straight_out[w])
                r.straight_out.push_back({origins[w].global, g, v});
        }
        for (std::size_t cell = 0; cell < leaving.size(); ++cell)
            if (!leaving[cell].empty()) {
                if (r.exit_scale.empty())
                    r.exit_scale.assign(num.entry_count, 1);
                for (std::size_t o = 0; o < leaving[cell].size(); ++o)
                    r.exit_scale[num.out_global[cell][o]] = 1 - leaving[cell][o];
            }
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
        std::printf("KEPT_NATIVE_PUB nnz=%zu inc=%zu pack_ms=%.3f gpu_transpose_ms=%.3f total_ms=%.3f\n", nnz, inc_nnz,
                    ms(t_pack - t0), ms(t_gpu - t_pack), ms(Clock::now() - t0));
        return r;
    }
#endif

}  // namespace bolt::kept_native
