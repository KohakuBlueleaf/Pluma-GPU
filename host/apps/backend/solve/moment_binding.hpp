#pragma once
#include <climits>
#include <exception>
#include <numeric>
#include <utility>
#include <omp.h>
#include "../../../src/frontend/formula/formula_correction.hpp"
#include "bolt/core/slope_limit.hpp"
#include "bolt/backend/solve/field_moments.hpp"

namespace bolt::detail {
    // The front end keeps the correction's lists flat (an array and the lists' starts): a list as a range to loop over.
    template <class T> struct FlatList {
        const T* first;
        const T* last;
        const T* begin() const { return first; }
        const T* end() const { return last; }
        size_t size() const { return size_t(last - first); }
    };
    template <class T> FlatList<T> flat_list(const std::vector<T>& all, const std::vector<int>& start, int i) {
        return {all.data() + start[i], all.data() + start[i + 1]};
    }

    struct MomentBinding {
        using Plan = cuda::MomentPlan;
        // Stable counting sort preserves the cell tables' accumulation order.
        template <class T>
        static void group(int rows, const std::vector<int>& destinations, std::vector<int>& start,
                          std::vector<T>& values) {
            start.resize(rows + 1);
            for (int i : destinations)
                ++start.at(i + 1);
            for (int i = 1; i <= rows; ++i)
                start[i] += start[i - 1];
            auto cursor = start;
            std::vector<T> sorted(values.size());
            for (size_t i = 0; i < values.size(); ++i)
                sorted[cursor[destinations[i]]++] = values[i];
            values.swap(sorted);
        }


        struct Span {
            const Correction* table;
            int cell, first;
            bool split;
            int base = 0, rows = 0;
            size_t fits = 0, terms = 0, responses = 0;
        };

        static void elements(Plan& p, const EntryNumbering& num, const Span& span) {
            const auto& t = *span.table;
            const int base = span.base, z = base + t.nin_, c = span.cell, first = span.first;
            int element = base;
            size_t fit_index = span.fits;
            std::vector<std::array<Real, 2>> offsets;
            auto add = [&](int field, int offset, Real nu, Real hat, const auto& stencil, const auto& reach,
                           int patch) {
                Plan::Element e{};
                e.field = field;
                e.measure = nu;
                e.factor = nu > 0 && hat > 0 ? nu / hat : 0;
                const bool fitted = patch >= 0 && t.l_fitted_[patch];
                for (size_t j = 0; j < stencil.size(); ++j) {
                    auto s = stencil[j];
                    bool lo = s.lo >= 0 && s.d_lo > 0, hi = s.hi >= 0 && s.d_hi > 0;
                    if (fitted && j < 2)
                        lo = hi = false;
                    float gap = (lo ? s.d_lo : 0) + (hi ? s.d_hi : 0);
                    e.axis[j] = {lo ? offset + s.lo : -1, hi ? offset + s.hi : -1, gap > 0 ? 1.f / gap : 0.f,
                                 float(reach[j])};
                }
                if (fitted) {
                    e.begin = fit_index;
                    offsets.clear();
                    for (auto& [q, k] : flat_list(t.fit_, t.fit_start_, patch))
                        offsets.push_back({k[2], k[3]});
                    for (auto& [q, k] : flat_list(t.fit_, t.fit_start_, patch)) {
                        Plan::Fit fit{z + q, float(k[0]), float(k[1]), one_sided({k[2], k[3]}, offsets)};
                        p.fit[fit_index] = fit;
                        ++fit_index;
                    }
                    e.end = fit_index;
                }
                p.elements[element++] = e;
            };
            for (int i = 0; i < t.nin_; ++i)
                add(num.in_global.at(c).at(i), base, t.nu_in_[i], t.nu_in_hat_[i], t.in_stencil_[i], t.in_reach_[i],
                    -1);
            for (int i = 0; i < t.nl_; ++i)
                add(first + i, z, t.nu_l_[i], t.nu_l_hat_[i], t.l_stencil_[i], t.l_reach_[i], i);
        }

        template <bool Grouped>
        static void records(Plan& p, const EntryNumbering& num, const Span& span, int* cursor = nullptr,
                            int* response_cursor = nullptr) {
            const auto& t = *span.table;
            const int base = span.base, z = base + t.nin_, c = span.cell, first = span.first, rows = span.rows;
            const bool split = span.split;
            size_t term_index = span.terms, response_index = span.responses;
            auto moments = [&](const auto& table, int offset, int row) {
                for (const auto& v : table) {
                    int dest = row < 0 ? num.out_global.at(c).at(v.row) : row + v.row;

                    Plan::Term term{offset + v.col, {}};
                    for (int a = 0; a < (offset == base && t.nin_ ? 4 : 5); ++a)
                        term.m[a] = v.m[a];
                    if constexpr (Grouped)
                        p.terms[cursor[dest]++] = term;
                    else {
                        p.destinations[term_index] = dest;
                        p.terms[term_index++] = term;
                    }
                }
            };
            // G replaces E_x only in cells chosen for line transport.
            if (!split)
                moments(t.ex_, base, -1);
            moments(t.ez_, z, -1);
            moments(t.sx_, base, rows);
            moments(t.sz_, z, rows + t.na_);
            for (int a = 0; a < t.na_; ++a)
                for (int k = 0; k < 2; ++k)
                    for (auto& [l, b] : (k ? flat_list(t.bz_, t.bz_start_, a) : flat_list(t.bx_, t.bx_start_, a))) {
                        Plan::Response v{rows + a + k * t.na_, float(b.x), float(b.y), float(b.z)};
                        if constexpr (Grouped)
                            p.responses[response_cursor[first + l]++] = v;
                        else {
                            p.response_destinations[response_index] = first + l;
                            p.responses[response_index++] = v;
                        }
                    }
        }

        // A cell owns its OUT and private destinations, and a separate pair of arrival ranges.
        // Only one writer advances any row cursor. The original within-cell order is stable.
        static void counts(Plan& p, const EntryNumbering& num, const Span& s) {
            const auto& t = *s.table;
            auto count = [&](const auto& table, int row) {
                for (const auto& v : table) {
                    int dest = row < 0 ? num.out_global.at(s.cell).at(v.row) : row + v.row;
                    ++p.start[dest + 1];
                }
            };
            if (!s.split)
                count(t.ex_, -1);
            count(t.ez_, -1);
            count(t.sx_, s.rows);
            count(t.sz_, s.rows + t.na_);
            for (int a = 0; a < t.na_; ++a)
                for (int k = 0; k < 2; ++k)
                    for (const auto& v : (k ? flat_list(t.bz_, t.bz_start_, a) : flat_list(t.bx_, t.bx_start_, a)))
                        ++p.response_start[s.first + v.row + 1];
        }

        template <class F> static void distribute(int jobs, int threads, F execute) {
            std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int i = 0; i < jobs; ++i) {
                try {
                    execute(i);
                } catch (...) {
#pragma omp critical(moment_error)
                    {
                        if (!error)
                            error = std::current_exception();
                    }
                }
            }
            if (error)
                std::rethrow_exception(error);
        }

        template <bool Grouped>
        static Plan parallel(const auto& cells, const EntryNumbering& num, const std::vector<char>& selected) {
            using Clock = std::chrono::steady_clock;
            const auto begin = Clock::now();
            Plan p;
            p.unknowns = num.unknown_count;
            std::vector<Span> spans;
            for (size_t c = 0; c < cells.size(); ++c) {
                const auto& items = cells[c].callbacks.items;
                auto it = items.find("arrival");
                if (it == items.end() || !it->second.moments)
                    continue;
                const auto* t = it->second.moments();
                if (t)
                    spans.push_back({t, int(c), t->nl_ ? num.private_first.at(c).at(0) : 0, bool(selected.at(c))});
            }
            const auto retrieved = Clock::now();
            // Leave half of the solve team to Kept during the concurrent build.
            const int threads = std::max(1, omp_get_max_threads() / (Grouped ? 1 : 2));
            const int jobs = int(spans.size());
            distribute(jobs, threads, [&](int i) {
                auto& s = spans[i];
                const auto& t = *s.table;
                for (int l = 0; l < t.nl_; ++l)
                    if (t.l_fitted_[l])
                        s.fits += flat_list(t.fit_, t.fit_start_, l).size();
                s.terms = (s.split ? 0 : t.ex_.size()) + t.ez_.size() + t.sx_.size() + t.sz_.size();
                for (int a = 0; a < t.na_; ++a)
                    s.responses += flat_list(t.bx_, t.bx_start_, a).size() + flat_list(t.bz_, t.bz_start_, a).size();
            });
            size_t ne = 0, nf = 0, nt = 0, nr = 0, rows = num.unknown_count;
            for (auto& s : spans) {
                const auto& t = *s.table;
                s.base = int(ne);
                s.rows = int(rows);
                ne += size_t(t.nin_) + t.nl_;
                rows += 2ull * t.na_;
                s.fits = std::exchange(nf, nf + s.fits);
                s.terms = std::exchange(nt, nt + s.terms);
                s.responses = std::exchange(nr, nr + s.responses);
                if (std::max({ne, nf, nt, nr, rows}) >= INT_MAX)
                    throw std::length_error("moment plan index overflow");
            }
            p.rows = int(rows);
            const auto sized = Clock::now();
            distribute(6, threads, [&](int j) {
                switch (j) {
                    case 0:
                        p.responses.resize(nr);
                        break;
                    case 1:
                        p.elements.resize(ne);
                        break;
                    case 2:
                        p.fit.resize(nf);
                        break;
                    case 3:
                        p.terms.resize(nt);
                        break;
                    case 4:
                        if constexpr (Grouped)
                            p.response_start.resize(p.unknowns + 1);
                        else
                            p.response_destinations.resize(nr);
                        break;
                    case 5:
                        if constexpr (Grouped)
                            p.start.resize(rows + 1);
                        else
                            p.destinations.resize(nt);
                        break;
                }
            });
            const auto allocated = Clock::now();
            distribute(jobs, threads, [&](int i) { elements(p, num, spans[i]); });
            const auto fitted = Clock::now();
            std::vector<int> cursor, response_cursor;
            if constexpr (Grouped) {
                distribute(jobs, threads, [&](int i) { counts(p, num, spans[i]); });
                std::partial_sum(p.start.begin(), p.start.end(), p.start.begin());
                std::partial_sum(p.response_start.begin(), p.response_start.end(), p.response_start.begin());
                cursor = p.start;
                response_cursor = p.response_start;
            }
            const auto indexed = Clock::now();
            distribute(jobs, threads,
                       [&](int i) { records<Grouped>(p, num, spans[i], cursor.data(), response_cursor.data()); });
            const auto done = Clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::printf(
                "FIELD_MOMENTS pack_ms=%.3f elements=%zu terms=%zu responses=%zu fits=%zu rows=%d threads=%d "
                "callbacks_ms=%.3f count_ms=%.3f allocation_ms=%.3f fits_ms=%.3f index_ms=%.3f records_ms=%.3f\n",
                ms(begin, done), ne, nt, nr, nf, p.rows, threads, ms(begin, retrieved), ms(retrieved, sized),
                ms(sized, allocated), ms(allocated, fitted), ms(fitted, indexed), ms(indexed, done));
            return p;
        }

        static Plan build(const auto& cells, const EntryNumbering& num, const std::vector<char>& selected,
                          bool device = false) {
            const auto begin = std::chrono::steady_clock::now();
            Plan p;
            p.elements.reserve(num.unknown_count);
            int rows = num.unknown_count;
            if (!device)
                p.scale.resize(num.unknown_count, 1);
            std::vector<int> dst, response;
            for (size_t c = 0; c < cells.size(); ++c) {
                const auto& items = cells[c].callbacks.items;
                auto it = items.find("arrival");
                if (it == items.end() || !it->second.moments)
                    continue;
                const auto* ptr = it->second.moments();
                if (!ptr)
                    continue;
                const auto& t = *ptr;
                const int base = p.elements.size(), z = base + t.nin_;
                const int first = t.nl_ ? num.private_first.at(c).at(0) : 0;
                const bool split = selected.at(c);
                auto add = [&](int field, int offset, Real nu, Real hat, const auto& stencil, const auto& reach,
                               int patch) {
                    Plan::Element e{};
                    e.field = field;
                    e.measure = nu;
                    e.factor = nu > 0 && hat > 0 ? nu / hat : 0;
                    const bool fitted = patch >= 0 && t.l_fitted_[patch];
                    for (size_t j = 0; j < stencil.size(); ++j) {
                        auto s = stencil[j];
                        bool lo = s.lo >= 0 && s.d_lo > 0, hi = s.hi >= 0 && s.d_hi > 0;
                        if (fitted && j < 2)
                            lo = hi = false;
                        float gap = (lo ? s.d_lo : 0) + (hi ? s.d_hi : 0);
                        e.axis[j] = {lo ? offset + s.lo : -1, hi ? offset + s.hi : -1, gap > 0 ? 1.f / gap : 0.f,
                                     float(reach[j])};
                    }
                    if (fitted) {
                        e.begin = p.fit.size();
                        std::vector<std::array<Real, 2>> offsets;
                        for (auto& [q, k] : flat_list(t.fit_, t.fit_start_, patch))
                            offsets.push_back({k[2], k[3]});
                        for (auto& [q, k] : flat_list(t.fit_, t.fit_start_, patch))
                            p.fit.push_back({z + q, float(k[0]), float(k[1]), one_sided({k[2], k[3]}, offsets)});
                        e.end = p.fit.size();
                    }
                    p.elements.push_back(e);
                };
                for (int i = 0; i < t.nin_; ++i)
                    add(num.in_global.at(c).at(i), base, t.nu_in_[i], t.nu_in_hat_[i], t.in_stencil_[i], t.in_reach_[i],
                        -1);
                for (int i = 0; i < t.nl_; ++i)
                    add(first + i, z, t.nu_l_[i], t.nu_l_hat_[i], t.l_stencil_[i], t.l_reach_[i], i);
                auto moments = [&](const auto& table, int offset, int row) {
                    for (const auto& v : table) {
                        int dest = row < 0 ? num.out_global.at(c).at(v.row) : row + v.row;
                        dst.push_back(dest);
                        Plan::Term term{offset + v.col, {}};
                        for (int a = 0; a < (offset == base && t.nin_ ? 4 : 5); ++a)
                            term.m[a] = v.m[a];
                        p.terms.push_back(term);
                    }
                };
                // G replaces E_x only in cells chosen for line transport.
                if (!split)
                    moments(t.ex_, base, -1);
                moments(t.ez_, z, -1);
                moments(t.sx_, base, rows);
                moments(t.sz_, z, rows + t.na_);
                for (int a = 0; a < t.na_; ++a)
                    for (int k = 0; k < 2; ++k)
                        for (auto& [l, b] : (k ? flat_list(t.bz_, t.bz_start_, a) : flat_list(t.bx_, t.bx_start_, a))) {
                            response.push_back(first + l);
                            p.responses.push_back({rows + a + k * t.na_, float(b.x), float(b.y), float(b.z)});
                        }
                rows += 2 * t.na_;
            }
            p.rows = rows;
            p.unknowns = num.unknown_count;
            if (device) {
                p.destinations.swap(dst);
                p.response_destinations.swap(response);
            } else {
                group(rows, dst, p.start, p.terms);
                group(num.unknown_count, response, p.response_start, p.responses);
            }
            std::printf("FIELD_MOMENTS pack_ms=%.3f elements=%zu terms=%zu responses=%zu\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(),
                        p.elements.size(), p.terms.size(), p.responses.size());
            return p;
        }
    };
}  // namespace bolt::detail
