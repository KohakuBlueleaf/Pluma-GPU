#pragma once

#include <algorithm>
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt::response {
    using Field = std::vector<Colour>;

    // D u = u + H u. P adds inputs with identical downstream response F;
    // R injects each sum at a representative. F R P = F on D's range.
    // No representative is ever published as an estimate of a directional field.
    struct Basis {
        std::vector<int> representative, group;
        int singleton(int e) {
            representative.push_back(e);
            return static_cast<int>(representative.size()) - 1;
        }

        // The relation is already stored by source, in the exact order appended
        // after the block terms. Compare it in place only for candidate matches.
        static bool same_relation(const EntryRelation& g, int e, int other) {
            int i = g.row_start.at(e), j = g.row_start.at(other);
            const int end = g.row_start.at(e + 1);
            if (end - i != g.row_start.at(other + 1) - j)
                return false;
            for (; i < end; ++i, ++j) {
                const auto a = g.row_weight.at(i), b = g.row_weight.at(j);
                if (g.row_out.at(i) != g.row_out.at(j) || a.x != b.x || a.y != b.y || a.z != b.z)
                    return false;
            }
            return true;
        }

        // A nonempty G row of unique length on its piece is already
        // distinct, regardless of its block terms. No need to store them.
        static std::vector<char> distinct_lengths(const EntryRelation& g, const Interface& faces,
                                                  const std::vector<int>& in, std::vector<std::vector<int>>& by_piece) {
            std::vector<char> distinct(in.size());
            const auto length = [&](int e) { return g.row_start.at(e + 1) - g.row_start.at(e); };
            for (std::size_t j = 0; j < in.size(); ++j) {
                const int e = in[j], size = length(e);
                if (!size)
                    continue;
                auto& local = by_piece.at(faces.entry_piece(e));
                distinct[j] = true;
                for (int other : local) {
                    if (length(in[other]) == size) {
                        distinct[other] = distinct[j] = false;
                        break;
                    }
                }
                if (distinct[j])
                    local.push_back(static_cast<int>(j));
            }
            for (int e : in)
                by_piece[faces.entry_piece(e)].clear();
            return distinct;
        }

        Basis(const Operators& ops, const AssembledScene& scene, const EntryRelation* relation, bool fast = false)
            : group(scene.numbering.unknown_count, -1) {
            const auto& n = scene.numbering;
            const EntryRelation* rows = fast ? relation : nullptr;
            using Column = std::vector<std::tuple<int, int, Real, Real, Real>>;
            std::vector<std::vector<int>> by_piece(scene.faces.pieces.size());
            for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                const auto& in = n.in_global.at(c);
                if (in.empty())
                    continue;
                bool proven = bool(ops.parts[c]);
                std::vector<Column> columns(in.size());
                std::vector<char> distinct;
                if (rows && proven) {
                    distinct = distinct_lengths(*rows, scene.faces, in, by_piece);
                }
                if (proven)
                    for (const auto& block : ops.parts[c]->blocks) {
                        if (block.from.kind != SetKind::IN || block.to.kind == SetKind::PRODUCT)
                            continue;
                        if (block.to.kind == SetKind::OUT && block.arrival == Arrival::KEPT && relation &&
                            relation->chosen(c))
                            continue;
                        if (block.format() != BlockFormat::SPARSE) {
                            proven = false;
                            break;
                        }
                        const auto& m = std::get<SparseBlock>(block.payload);
                        for (std::size_t j = 0; j < m.vals.size(); ++j) {
                            const int row = block.to.kind == SetKind::OUT
                                                ? n.out_global.at(c).at(m.rows[j])
                                                : n.private_first.at(c).at(block.to.index) + m.rows[j];
                            if (!distinct.empty() && distinct.at(m.cols[j]))
                                continue;
                            const auto w = m.vals[j];
                            columns.at(m.cols[j]).emplace_back(0, row, w.x, w.y, w.z);
                        }
                    }
                for (std::size_t j = 0; j < in.size(); ++j) {
                    const int e = in[j];
                    if (!proven || (!distinct.empty() && distinct[j])) {
                        group[e] = singleton(e);
                        continue;
                    }
                    if (relation && !fast) {
                        for (int k = relation->row_start.at(e); k < relation->row_start.at(e + 1); ++k) {
                            const auto w = relation->row_weight.at(k);
                            columns[j].emplace_back(1, relation->row_out.at(k), w.x, w.y, w.z);
                        }
                    }
                    // Empty columns are still recovered in the final fine transport.
                    if (columns[j].empty() && (!rows || rows->row_start.at(e) == rows->row_start.at(e + 1)))
                        continue;
                    auto& local = by_piece.at(scene.faces.entry_piece(e));
                    for (int other : local) {
                        if (columns[other] == columns[j] && (!rows || same_relation(*rows, e, in[other]))) {
                            group[e] = group[in[other]];
                            break;
                        }
                    }
                    if (group[e] < 0) {
                        group[e] = singleton(e);
                        local.push_back(static_cast<int>(j));
                    }
                }
                for (int e : in)
                    by_piece[scene.faces.entry_piece(e)].clear();
            }
            for (int e = n.entry_count; e < n.unknown_count; ++e)
                group[e] = singleton(e);
            // A custom relation may take an OUT as an input.
            if (relation)
                for (int e : relation->col_in)
                    if (group.at(e) < 0)
                        group[e] = singleton(e);
        }
    };

    struct Feedback {
        struct Term {
            int row, col;
            Real weight;
        };
        std::vector<Term> terms;
        const Basis& basis;
        static bool less(const Term& a, const Term& b) { return std::tie(a.row, a.col) < std::tie(b.row, b.col); }

#if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 11 && _GLIBCXX_RELEASE <= 15 && !defined(_GLIBCXX_PARALLEL)
        // Preserve libstdc++ std::sort's *unstable* equal-key permutation.
        // Substituting a stable radix sort changes the rounding of duplicate sums.
        // Take exactly the library's partitions with its original depth budget.
        // Insertion sort never swaps equal keys or moves across a partition.
        using Iter = std::vector<Term>::iterator;
        static void sort_part(Iter first, Iter last, int depth) {
            auto cmp = __gnu_cxx::__ops::__iter_comp_iter(less);
            if (last - first < 65536 || depth == 0) {
                std::__introsort_loop(first, last, depth, cmp);
                std::__final_insertion_sort(first, last, cmp);
                return;
            }
            const auto cut = std::__unguarded_partition_pivot(first, last, cmp);
#pragma omp task firstprivate(first, cut, depth)
            sort_part(first, cut, depth - 1);
            sort_part(cut, last, depth - 1);
#pragma omp taskwait
        }
#endif

        static void order(std::vector<Term>& data, bool fast) {
#if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 11 && _GLIBCXX_RELEASE <= 15 && !defined(_GLIBCXX_PARALLEL)
            if (fast && data.size() >= 131072 && omp_get_max_threads() > 1) {
#pragma omp parallel
                {
#pragma omp single
                    sort_part(data.begin(), data.end(), 2 * std::__lg(data.size()));
                }
                return;
            }
#endif
            std::sort(data.begin(), data.end(), less);
        }

        Feedback(const Basis& p, const SparseRows& h, bool fast = false) : basis(p) {
            if (fast)
                terms.reserve(h.vals.size());
            for (int i = 0; i < h.rows(); ++i) {
                const int row = p.group.at(i);
                if (row < 0)
                    continue;
                for (int j = h.start[i]; j < h.start[i + 1]; ++j)
                    terms.push_back({row, h.cols[j], h.vals[j]});
            }
            order(terms, fast);
            std::size_t used = 0;
            for (auto term : terms) {
                if (used && terms[used - 1].row == term.row && terms[used - 1].col == term.col)
                    terms[used - 1].weight += term.weight;
                else
                    terms[used++] = term;
            }
            terms.resize(used);
        }
        Field project(const Field& u) const {
            Field x(basis.representative.size());
            for (std::size_t i = 0; i < u.size(); ++i) {
                const int j = basis.group[i];
                if (j >= 0)
                    x[j] = x[j] + u[i];
            }
            for (const auto& t : terms)
                x[t.row] = x[t.row] + t.weight * u[t.col];
            return x;
        }
    };

    inline Real relative(const Field& a, const Field& b) {
        Real worst = 0;
        for (int ch = 0; ch < 3; ++ch) {
            Real total = 0, diff = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                total += std::abs(a[i][ch]);
                diff += std::abs(a[i][ch] - b[i][ch]);
            }
            if (!std::isfinite(total) || !std::isfinite(diff))
                throw std::runtime_error("nonfinite response");
            // For zero target and nonzero candidate the change equals the
            // entire old channel. Do not use an absolute radiometric tolerance.
            worst = std::max(worst, total > 0 ? diff / total : Real(diff != 0));
        }
        return worst;
    }

    // x = P D (b + F R x). Deferred corrections are already in b; do not
    // insert a new limiter or a second vacuum correction in this iteration.
    inline Field iterate(const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                         const Transport& h, const SolveOptions& options, const Field& b, FieldSolution& fs, Real stop,
                         const Feedback* made = nullptr) {
        if (h.mode.format != BlockFormat::SPARSE)
            throw std::invalid_argument("compressed solve needs sparse H");
        // The basis and its feedback as given (made from these operators and this H), else made here.
        std::unique_ptr<Basis> own_basis;
        std::unique_ptr<Feedback> own_feedback;
        if (!made) {
            own_basis = std::make_unique<Basis>(ops, scene, relation);
            own_feedback = std::make_unique<Feedback>(*own_basis, h.H);
        }
        const Feedback& feedback = made ? *made : *own_feedback;
        const Basis& p = feedback.basis;
        fs.ph_terms = static_cast<OpCount>(feedback.terms.size());
        fs.representatives = static_cast<OpCount>(p.representative.size());
        fs.projection_inputs = std::count_if(p.group.begin(), p.group.end(), [](int j) { return j >= 0; });
        auto project = [&](const Field& field) {
            ++fs.projections;
            return feedback.project(field);
        };
        auto x = project(options.initial && options.initial->size() == b.size() ? *options.initial : b);
        auto scatter = [&](const Field& fine) {
            auto u = apply(ops, scene, fine, FORMAT_ALL, relation);
            ++fs.t_applications;
            for (std::size_t i = 0; i < u.size(); ++i)
                u[i] = u[i] + b[i];
            return u;
        };
        Field lift(b.size());
        for (int it = 1; it <= options.max_rounds; ++it) {
            for (std::size_t j = 0; j < x.size(); ++j)
                lift[p.representative[j]] = x[j];
            auto u = scatter(lift);
            auto next = project(u);
            const Real delta = relative(next, x);
            x.swap(next);
            if (delta > stop && it < options.max_rounds)
                continue;
            // Certify against the actual full operator and the current right hand side.
            Field fine;
            apply_transport(h, u, fine);
            for (std::size_t j = 0; j < u.size(); ++j)
                fine[j] = fine[j] + u[j];
            const Real residual = relative(scatter(fine), u);
            if (residual > stop)
                continue;
            fs.rounds = it;
            fs.last_change = residual;
            std::printf("RESPONSE fine=%zu reduced=%zu H=%zu PH=%zu rounds=%d residual=%.12g\n", b.size(), x.size(),
                        h.H.vals.size(), feedback.terms.size(), it, double(residual));
            return u;
        }
        throw std::runtime_error("compressed solve: full residual did not converge");
    }
}  // namespace bolt::response
