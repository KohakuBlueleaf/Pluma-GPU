#include "bolt/core/solve_fast.hpp"
#include "bolt/core/fast.hpp"
#include "bolt/backend/solve/solve.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/solve/coarse.hpp"
#include "bolt/backend/solve/dark.hpp"
#include "bolt/backend/solve/gpu_bridge.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "async_setup.hpp"
#include "operator_checks.hpp"
#include "response.hpp"
#ifdef BOLT_CUDA_SOLVE
#include "src/solve/post/hand_post.hpp"
#endif

namespace bolt {

    struct SolveCache {
        // What it was made from.
        const Operators* ops = nullptr;
        const AssembledScene* scene = nullptr;
        const EntryRelation* relation = nullptr;
        StorageMode mode;
        int unknowns = -1;
        std::size_t handover_values = 0, table_values = 0;
        bool made = false;
        // The structure's: H in the mode, its cost, the counts of the blocks.
        std::unique_ptr<const Transport> transport;
        BlockCost h_cost;
        OpCount blocks_stored = 0, blocks_multiply_adds = 0;
        // The coarse block of a request (coarse_block), its unknowns, and the level's rows.
        int coarse_request = COARSE_NONE - 1, coarse_block = COARSE_NONE, coarse_unknowns = 0;
        std::unique_ptr<const CoarseLevel> coarse_rows;
        // The factored levels, by the dark set they were factored for (most recent last).
        struct Factored {
            std::vector<char> dark;
            std::unique_ptr<const CoarseLevel> level;
        };
        std::vector<Factored> levels;
        // The compressed iteration's basis and its feedback.
        std::unique_ptr<const response::Basis> basis;
        std::unique_ptr<const response::Feedback> feedback;
        // A right-hand side S + F laid_in made by a solve: its S and laid_in, and whether F was
        // applied on the GPU.
        std::vector<Colour> rhs_S, rhs_laid_in, rhs;
        bool rhs_on_gpu = false;
        // Before lamp and correction deltas. Later flight rounds depend on those deltas.
        std::vector<Colour> first_frontier, first_send;
        // What the GPU holds of these operators (empty until a GPU call fills it).
        std::shared_ptr<gpu::Context> gpu = gpu::make_context();

        void clear_for(const Operators& o, const AssembledScene& sc, const EntryRelation* r) {
            *this = SolveCache{};
            ops = &o;
            scene = &sc;
            relation = r;
            mode = o.mode;
            unknowns = sc.numbering.unknown_count;
            handover_values = sc.handover.vals.size();
            table_values = sc.table.G.vals.size();
        }
        bool of(const Operators& o, const AssembledScene& sc, const EntryRelation* r) const {
            return made && ops == &o && scene == &sc && relation == r && mode.format == o.mode.format &&
                   mode.tolerance == o.mode.tolerance && unknowns == sc.numbering.unknown_count &&
                   handover_values == sc.handover.vals.size() && table_values == sc.table.G.vals.size();
        }
    };

    std::shared_ptr<SolveCache> make_solve_cache() {
        return std::make_shared<SolveCache>();
    }

    namespace {

        bool same_colours(const std::vector<Colour>& a, const std::vector<Colour>& b) {
            return a.size() == b.size() &&
                   (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Colour)) == 0);
        }

        using Clock = std::chrono::steady_clock;
        double ms_between(Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        }

        // BOLT_SOLVE_CACHE_CHECK=1: every solve given a cache is made again without one and the two
        // compared bit for bit (printed; a difference throws).
        bool cache_check() {
            const char* v = std::getenv("BOLT_SOLVE_CACHE_CHECK");
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        }

        template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
        }

        // Compare on the same B, G and H. Separate multithreaded frames can
        // differ in their inputs before the solve even starts.
        void check_compression(const Operators& ops, const AssembledScene& scene, const EntryRelation* relation,
                               const SparseRows& h, const response::Feedback& fast) {
            const response::Basis basis(ops, scene, relation);
            const response::Feedback ref(basis, h);
            const auto same_term = [](const auto& a, const auto& b) {
                return a.row == b.row && a.col == b.col && std::memcmp(&a.weight, &b.weight, sizeof(Real)) == 0;
            };
            if (basis.group != fast.basis.group || basis.representative != fast.basis.representative ||
                !std::equal(ref.terms.begin(), ref.terms.end(), fast.terms.begin(), fast.terms.end(), same_term)) {
                throw std::runtime_error("solve: compressed basis or feedback differs from reference");
            }
            std::printf("COMPRESSED_CHECK same bits\n");
        }

        bool same_flight(const FieldSolution& a, const FieldSolution& b) {
            return same_bits(a.after_first, b.after_first) && same_bits(a.first_z, b.first_z) &&
                   same_bits(a.first_rel, b.first_rel) && same_bits(a.first_in, b.first_in) &&
                   same_bits(a.first_out, b.first_out) && same_bits(a.first_relation_input, b.first_relation_input) &&
                   same_bits(a.flight_local, b.flight_local);
        }

        void compare_solutions(const FieldSolution& a, const FieldSolution& b, bool repeat = false) {
            std::string differs;
            const auto note = [&](bool same, const char* what) {
                if (!same) {
                    differs += std::string(differs.empty() ? "" : ", ") + what;
                }
            };
            note(same_flight(a, b), "first-flight fields");
            note(same_bits(a.u, b.u), "u");
            note(same_bits(a.xu, b.xu), "xu");
            note(same_bits(a.in_field, b.in_field), "in_field");
            note(same_bits(a.dark, b.dark), "dark");
            if (repeat) {
                note(same_bits(a.incident, b.incident), "incident");
            }
            note(same_bits(a.relation_landed, b.relation_landed), "relation_landed");
            note(same_bits(a.relation_incident, b.relation_incident), "relation_incident");
            note(std::memcmp(&a.ledger, &b.ledger, sizeof(FieldLedger)) == 0, "ledger");
            note(a.block_ff == b.block_ff && a.block_fr == b.block_fr && a.block_rf == b.block_rf &&
                     a.block_rr == b.block_rr,
                 "blocks");
            note(a.rounds == b.rounds && a.last_change == b.last_change && a.t_applications == b.t_applications &&
                     a.corrections == b.corrections && a.projections == b.projections,
                 "rounds");
            note(a.dark_edges == b.dark_edges && a.dark_entries == b.dark_entries && a.dark_private == b.dark_private,
                 "dark counts");
            note(a.coarse_unknowns == b.coarse_unknowns && a.coarse_build_count == b.coarse_build_count &&
                     a.coarse_correction_count == b.coarse_correction_count &&
                     a.coarse_row_values == b.coarse_row_values && a.apply_passes == b.apply_passes &&
                     a.callback_rhs_calls == b.callback_rhs_calls && a.ph_terms == b.ph_terms &&
                     a.representatives == b.representatives && a.projection_inputs == b.projection_inputs,
                 "counts");
            bool products = a.products.size() == b.products.size();
            for (std::size_t c = 0; products && c < a.products.size(); ++c) {
                products = a.products[c].size() == b.products[c].size();
                for (auto i = a.products[c].begin(), j = b.products[c].begin(); products && i != a.products[c].end();
                     ++i, ++j) {
                    products = i->first == j->first && same_bits(i->second, j->second);
                }
            }
            note(products, "products");
            std::printf("%s %s%s\n", repeat ? "SOLVE_REPEAT_CHECK" : "SOLVE_CACHE_CHECK",
                        differs.empty() ? "same bits" : "DIFFERS in ", differs.c_str());
            if (!differs.empty()) {
                if (repeat) {
                    throw std::runtime_error("solve: the repeated solution differs from the first in " + differs);
                }
                throw std::runtime_error("solve: the cached solve differs from the uncached one in " + differs);
            }
        }

        std::string cell_name(std::size_t u) {
            return "cell " + std::to_string(u);
        }

        // The sum of a vector over the unknowns.
        Colour sum_of(const std::vector<Colour>& v) {
            Colour s{};
            for (const Colour& c : v) {
                s = s + c;
            }
            return s;
        }

        // The cell's vectors one callback is given, by what it declared it takes.
        struct Gathered {
            std::vector<Colour> out_field, in_field;
            std::vector<char> dark_in;
        };

        bool independent_callbacks(const std::vector<UnifiedCell>& cells, CallbackWhen when) {
            bool any = false;
            for (const UnifiedCell& cell : cells) {
                for (const auto& [name, item] : cell.callbacks.items) {
                    if (item.when == when) {
                        if (!item.independent) {
                            return false;
                        }
                        any = true;
                    }
                }
            }
            return any;
        }

        void run_callbacks(CallbackWhen when, const std::vector<UnifiedCell>& cells, const Operators& ops,
                           const EntryNumbering& num, const std::vector<Colour>& u, const std::vector<Colour>& in_field,
                           const std::vector<Colour>& rhs, const std::vector<Colour>& landed,
                           const std::vector<char>& dark, FieldSolution& out) {
            // One vector of zeros for every callback that takes a vector nobody made (read only).
            std::vector<Colour> zeros;
            bool wants_zeros = false;
            for (const UnifiedCell& cell : cells) {
                for (const auto& [name, item] : cell.callbacks.items) {
                    if (item.when != when) {
                        continue;
                    }
                    for (const CallbackTakes t : item.takes) {
                        wants_zeros = wants_zeros || (t == CallbackTakes::RELATION_LANDED && landed.empty()) ||
                                      (t == CallbackTakes::INCIDENT && out.incident.empty()) ||
                                      (t == CallbackTakes::RELATION_INCIDENT && out.relation_incident.empty());
                    }
                }
            }
            if (wants_zeros) {
                zeros.assign(u.size(), Colour{});
            }
            const auto run_cell = [&](std::size_t c) {
                for (const auto& [name, item] : cells[c].callbacks.items) {
                    if (item.when != when) {
                        continue;
                    }
                    Gathered g;
                    CellVectors v;
                    v.products = &out.products[c];
                    const std::size_t sets = ops.parts[c] ? ops.parts[c]->sets.size() : 0;
                    for (const CallbackTakes t : item.takes) {
                        if (when == CallbackWhen::BEFORE_SOLVE && t != CallbackTakes::RIGHT_HAND_SIDES &&
                            t != CallbackTakes::DARK) {
                            throw std::invalid_argument("solve: callback '" + name + "' of " + cell_name(c) +
                                                        " runs before the solve and takes a vector that "
                                                        "exists only after it");
                        }
                        const auto set_spans = [&](const std::vector<Colour>& from) {
                            std::vector<std::span<const Colour>> spans;
                            for (std::size_t k = 0; k < sets; ++k) {
                                spans.emplace_back(from.data() + num.private_first[c][k],
                                                   static_cast<std::size_t>(ops.parts[c]->sets[k].count));
                            }
                            return spans;
                        };
                        switch (t) {
                            case CallbackTakes::OUT_FIELD:
                                for (const int e : num.out_global[c]) {
                                    g.out_field.push_back(u[static_cast<std::size_t>(e)]);
                                }
                                v.out_field = g.out_field;
                                break;
                            case CallbackTakes::IN_FIELD:
                                g.in_field.reserve(num.in_global[c].size());
                                for (const int e : num.in_global[c]) {
                                    g.in_field.push_back(in_field[static_cast<std::size_t>(e)]);
                                }
                                v.in_field = g.in_field;
                                break;
                            case CallbackTakes::PRIVATE_SOLUTIONS:
                                v.private_solutions = set_spans(u);
                                break;
                            case CallbackTakes::RIGHT_HAND_SIDES:
                                v.right_hand_sides = set_spans(rhs);
                                break;
                            case CallbackTakes::DARK:
                                for (const int e : num.in_global[c]) {
                                    g.dark_in.push_back(dark[static_cast<std::size_t>(e)]);
                                }
                                v.dark_in = g.dark_in;
                                for (std::size_t k = 0; k < sets; ++k) {
                                    v.dark_private.emplace_back(dark.data() + num.private_first[c][k],
                                                                static_cast<std::size_t>(ops.parts[c]->sets[k].count));
                                }
                                break;
                            case CallbackTakes::RELATION_LANDED:
                                // Where the relation has no value on a private unknown nothing
                                // landed: zeros.
                                v.relation_landed = set_spans(landed.empty() ? zeros : landed);
                                break;
                            case CallbackTakes::INCIDENT:
                                // Where the lamp wrote no incident light nothing arrived: zeros.
                                v.incident = set_spans(out.incident.empty() ? zeros : out.incident);
                                if (!out.after_first.empty() && c < out.flight_local.size() && out.flight_local[c]) {
                                    v.after_first = set_spans(out.after_first);
                                    v.first_z = set_spans(out.first_z);
                                    v.first_rel = set_spans(out.first_rel);
                                    v.first_in.reserve(num.in_global[c].size());
                                    for (int i : num.in_global[c])
                                        v.first_in.push_back(out.first_in[i]);
                                }
                                break;
                            case CallbackTakes::RELATION_INCIDENT:
                                v.relation_incident =
                                    set_spans(out.relation_incident.empty() ? zeros : out.relation_incident);
                                break;
                        }
                    }
                    item.run(v);
                    for (const std::string& product : item.products) {
                        if (!out.products[c].count(product)) {
                            throw std::runtime_error("solve: callback '" + name + "' of " + cell_name(c) +
                                                     " did not make its "
                                                     "product '" +
                                                     product + "'");
                        }
                    }
                }
            };
            // A single ordered item keeps the entire phase serial, including the first
            // exception. In particular, later callbacks must not run after that failure.
            // (the post of the resident solver, BOLT_HAND_POST, lets the before-items of independent cells run together too)
#ifdef BOLT_CUDA_SOLVE
            const bool together_before = when == CallbackWhen::BEFORE_SOLVE && hand::requested() &&
                                         std::getenv("BOLT_SUPPORT_SERIAL") == nullptr;
#else
            const bool together_before = false;
#endif
            if ((when != CallbackWhen::AFTER_SOLVE && !together_before) || !independent_callbacks(cells, when)) {
                for (std::size_t c = 0; c < cells.size(); ++c) {
                    run_cell(c);
                }
                return;
            }
            // Independent cells write disjoint products. Report failures in cell order
            // after all workers have left the OpenMP region.
            const long cell_count = static_cast<long>(cells.size());
            std::vector<std::exception_ptr> failure(cells.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long ci = 0; ci < cell_count; ++ci) {
                const std::size_t c = static_cast<std::size_t>(ci);
                try {
                    run_cell(c);
                } catch (...) {
                    failure[c] = std::current_exception();
                }
            }
            for (const std::exception_ptr& f : failure) {
                if (f) {
                    std::rethrow_exception(f);
                }
            }
        }

        // Rows that must be zero: S on the in-entries, laid_in off them.
        void expect_places(const std::vector<Colour>& v, const EntryNumbering& num, bool on_in_entries,
                           const char* name) {
            if (v.size() != static_cast<std::size_t>(num.unknown_count)) {
                throw std::invalid_argument(std::string("solve: ") + name + " has " + std::to_string(v.size()) +
                                            " places, the scene " + std::to_string(num.unknown_count) + " unknowns");
            }
            for (std::size_t cell = 0; cell < num.in_global.size(); ++cell) {
                const std::vector<int>& wrong = on_in_entries ? num.out_global[cell] : num.in_global[cell];
                for (const int g : wrong) {
                    const Colour& c = v[static_cast<std::size_t>(g)];
                    if (c.x != 0.0 || c.y != 0.0 || c.z != 0.0) {
                        throw std::invalid_argument(std::string("solve: ") + name + " has a value on " +
                                                    (on_in_entries ? "an out-entry" : "an in-entry") + " of " +
                                                    cell_name(cell));
                    }
                }
            }
        }

    }  // namespace

    void check_repeated_solution(const FieldSolution& first, const FieldSolution& repeated) {
        compare_solutions(first, repeated, true);
    }

    void restore_read_support(const std::vector<UnifiedCell>& cells, const Operators& ops, const EntryNumbering& num,
                              FieldSolution& solution) {
        if (solution.products.size() != cells.size() ||
            solution.dark.size() != static_cast<std::size_t>(num.unknown_count))
            throw std::invalid_argument("read replay: inconsistent products or dark mask");
        for (const auto& cell : cells) {
            for (const auto& [name, item] : cell.callbacks.items) {
                if (item.when == CallbackWhen::BEFORE_SOLVE &&
                    (item.takes.size() != 1 || item.takes[0] != CallbackTakes::DARK || !item.products.empty())) {
                    throw std::invalid_argument("read replay: cannot restore callback " + name);
                }
            }
        }
        run_callbacks(CallbackWhen::BEFORE_SOLVE, cells, ops, num, {}, {}, {}, {}, solution.dark, solution);
    }

    FieldSolution solve(const std::vector<UnifiedCell>& cells, const Operators& ops, const AssembledScene& scene,
                        const std::vector<Colour>& S, const std::vector<Colour>& laid_in_given,
                        const SolveOptions& options_in, const EntryRelation* relation) {
        const auto t_begin = std::chrono::steady_clock::now();
        SolveOptions options = options_in;
        if (const char* mr = std::getenv("BOLT_SOLVE_MAX_ROUNDS"); mr && mr[0] != '\0') {
            const int v = std::atoi(mr);
            if (v >= 1)
                options.max_rounds = std::min(options.max_rounds, v);
        }
        const EntryNumbering& num = scene.numbering;
        const std::size_t N = static_cast<std::size_t>(num.unknown_count);
        if (options.max_rounds < 1) {
            throw std::invalid_argument("solve: max_rounds must be given (at least 1)");
        }
        if (relation && (relation->entries != num.entry_count || relation->unknowns != num.unknown_count ||
                         relation->by_lines.size() != cells.size())) {
            throw std::invalid_argument("solve: the relation is not of this scene");
        }
        if (cells.size() != ops.parts.size()) {
            throw std::invalid_argument("solve: the cells of the operators");
        }
        if (options.compressed && ops.mode.format != BlockFormat::SPARSE) {
            throw std::invalid_argument("compressed solve needs sparse H");
        }
        expect_places(S, num, false, "S");
        const std::vector<Colour> laid_in = laid_in_given.empty() ? std::vector<Colour>(N) : laid_in_given;
        expect_places(laid_in, num, true, "laid_in");
        // laid_in on in-entries only: nothing on private unknowns either.
        for (int g = num.entry_count; g < num.unknown_count; ++g) {
            const Colour& c = laid_in[static_cast<std::size_t>(g)];
            if (c.x != 0.0 || c.y != 0.0 || c.z != 0.0) {
                throw std::invalid_argument("solve: laid_in has a value on a private unknown");
            }
        }

#ifdef BOLT_CUDA_SOLVE
        // A supplied field of a resident solver: the post alone, from the solver's own arrays (hand/hand_post.hpp);
        // BOLT_HAND_CHECK=1 also makes the host's post below and prints the difference of every product.
        if (options.supplied_field && options.resident && hand::requested()) {
            if (auto made = hand::post(cells, ops, scene, S, laid_in_given, options, relation,
                                       hand::Services{run_callbacks, independent_callbacks})) {
                if (hand::check_requested()) {
                    if (relation) {
                        hand::ensure_host_relation(*relation);
                    }
                    SolveOptions host = options;
                    host.resident = nullptr;
                    host.cache = make_solve_cache();
                    // (the reference runs the cells' before-items one after the other, as the host path does)
                    setenv("BOLT_SUPPORT_SERIAL", "1", 1);
                    const FieldSolution reference = solve(cells, ops, scene, S, laid_in_given, host, relation);
                    unsetenv("BOLT_SUPPORT_SERIAL");
                    hand::compare(*made, reference, "post");
                    hand::compare_differences(scene, ops, relation, *made, reference);
                }
                return std::move(*made);
            }
            if (relation) {
                hand::ensure_host_relation(*relation);
            }
        }
#endif
        FieldSolution fs;
        fs.products.assign(cells.size(), {});
        // What the solves of the frame share (a cache of this call alone when none is given).
        std::shared_ptr<SolveCache> cache_held = options.cache ? options.cache : make_solve_cache();
        SolveCache& cache = *cache_held;
        double ms_transport = 0, ms_rhs = 0, ms_dark = 0, ms_coarse_wait = 0, ms_factor = 0;
        double ms_checks = 0, ms_coarse_size = 0, ms_support_wait = 0;
        // The before-solve callbacks' own time, on the thread that runs them.
        double ms_support = 0;
        const auto t_checks_end = Clock::now();
        ms_checks = ms_between(t_begin, t_checks_end);
        const bool fresh = !cache.of(ops, scene, relation);
        const auto t_structure = Clock::now();
        if (fresh) {
            if (const char* bs = std::getenv("BOLT_SOLVE_BLOCK_STATS"); bs && std::strcmp(bs, "1") == 0) {
                long cnt[4]{0, 0, 0, 0};
                std::size_t bytes[4]{0, 0, 0, 0};
                for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                    if (!ops.parts[c])
                        continue;
                    const bool chosen = relation && relation->chosen(c);
                    for (const Block& block : ops.parts[c]->blocks) {
                        if (block.from.kind == SetKind::PRODUCT || block.to.kind == SetKind::PRODUCT)
                            continue;
                        if (chosen && block.arrival == Arrival::KEPT && block.from.kind == SetKind::IN &&
                            block.to.kind == SetKind::OUT)
                            continue;
                        const int fmt = static_cast<int>(block.format());
                        ++cnt[fmt];
                        if (const auto* s = std::get_if<SparseBlock>(&block.payload)) {
                            bytes[fmt] += (s->rows.size() + s->cols.size() + s->group_begin.size()) * sizeof(int) +
                                          s->vals.size() * sizeof(Colour);
                        } else if (const auto* d = std::get_if<DenseBlock>(&block.payload)) {
                            for (const auto& g : d->groups) {
                                bytes[fmt] +=
                                    (g.rows.size() + g.cols.size()) * sizeof(int) + g.values.size() * sizeof(Colour);
                            }
                        } else if (const auto* lr = std::get_if<LowRankBlock>(&block.payload)) {
                            for (const auto& g : lr->groups) {
                                bytes[fmt] += (g.rows.size() + g.cols.size()) * sizeof(int) +
                                              (g.left.size() + g.right.size()) * sizeof(Colour);
                            }
                            for (const auto& g : lr->dense) {
                                bytes[fmt] +=
                                    (g.rows.size() + g.cols.size()) * sizeof(int) + g.values.size() * sizeof(Colour);
                            }
                        }
                    }
                }
                std::printf("SOLVE_BLOCK_STATS mode=%d sparse=%ld/%zu low_rank=%ld/%zu dense=%ld/%zu apply=%ld/%zu\n",
                            static_cast<int>(ops.mode.format), cnt[0], bytes[0], cnt[1], bytes[1], cnt[2], bytes[2],
                            cnt[3], bytes[3]);
            }
            // Dark and coarse workers can read these arrays before the GPU bridge
            // sees them. Check each new structure before starting any readers.
            for (std::size_t c = 0; c < ops.parts.size(); ++c) {
                if (!ops.parts[c])
                    continue;
                for (const Block& block : ops.parts[c]->blocks) {
                    if (const auto* m = std::get_if<SparseBlock>(&block.payload)) {
                        detail::check_sparse_triplets(*m, c);
                    }
                }
            }
            if (relation) {
                detail::check_relation_offsets(relation->unknowns, relation->row_start, relation->row_out,
                                               relation->row_weight, "rows");
                detail::check_relation_offsets(relation->unknowns, relation->col_start, relation->col_in,
                                               relation->col_weight, "columns");
            }
            cache.clear_for(ops, scene, relation);
        }
        std::future<std::unique_ptr<const CoarseLevel>> rows_made;
        double ms_basis = 0, ms_feedback = 0, ms_basis_wait = 0;
        bool check_basis = false;
        // Fixed-budget fine iteration replaces both acceleration schemes. Keep
        // checked, dumped and exact runs on their original numerical path.
        int fine_rounds = 0;
        if (gpu::enabled() && !solve_fast("BOLT_GPU_SOLVE_EXACT") && !gpu::check_against_cpu() &&
            !std::getenv("BOLT_GPU_DUMP")) {
            const char* value = options.initial ? std::getenv("BOLT_GPU_CORRECTION_ROUNDS") : nullptr;
            if (!value)
                value = std::getenv("BOLT_GPU_FINE_ROUNDS");
            if (value && *value) {
                const char* end = value + std::strlen(value);
                const auto parsed = std::from_chars(value, end, fine_rounds);
                if (parsed.ec != std::errc{} || parsed.ptr != end || fine_rounds < 0 ||
                    fine_rounds > options.max_rounds)
                    throw std::invalid_argument("GPU fine round budget outside [0, max_rounds]");
            }
        }
        gpu::CompressedStats compressed_stats;
        std::future<void> basis_made;
        const auto setup = [&] {
            std::shared_future<void> ready;
            if (fresh) {
                // For sparse storage both costs are known from the triplet count.
                // Give H a stable address before launching readers. They can build
                // coarse buckets or the basis now, and join before accessing H.
                if (gpu::inside_enabled() && ops.mode.format == BlockFormat::SPARSE) {
                    auto target = std::make_unique<Transport>();
                    auto* ptr = target.get();
                    cache.transport = std::move(target);
                    ready = detail::async_setup([&scene, &ops, ptr] {
                                *ptr = make_transport(scene, ops.mode, true);
                            }).share();
                    cache.h_cost.stored = cache.h_cost.multiply_adds =
                        static_cast<long>(scene.handover.vals.size() + scene.table.G.vals.size());
                } else {
                    cache.transport = std::make_unique<const Transport>(make_transport(scene, ops.mode));
                    cache.h_cost = transport_cost(*cache.transport);
                }
                cache.blocks_stored = static_cast<OpCount>(stored_count(ops, relation));
                cache.blocks_multiply_adds = static_cast<OpCount>(apply_count(ops, relation));
                if (!ready.valid()) {
                    cache.made = true;
                    ms_transport = ms_between(t_structure, Clock::now());
                }
            }
            const Transport& transport = *cache.transport;

            // The coarse level's size and its rows (the structure's: made while the right-hand side and
            // the dark set are made, when not held).
            const BlockCost h_cost = cache.h_cost;
            fs.blocks_stored = cache.blocks_stored;
            fs.blocks_multiply_adds = cache.blocks_multiply_adds;
            fs.transport_stored = static_cast<OpCount>(h_cost.stored);
            fs.transport_multiply_adds = static_cast<OpCount>(h_cost.multiply_adds);
            const OpCount values = fs.blocks_multiply_adds + fs.transport_multiply_adds + static_cast<OpCount>(N);
            fs.t_count = values;
            fs.relation_count = relation ? static_cast<OpCount>(relation->multiply_adds()) : 0;
            const bool no_coarse =
                std::getenv("BOLT_SOLVE_NO_COARSE") && std::strcmp(std::getenv("BOLT_SOLVE_NO_COARSE"), "1") == 0;
            const int request = (fine_rounds || options.compressed || no_coarse) ? COARSE_NONE : options.coarse_block;
            if (cache.coarse_request != request) {
                const auto t = Clock::now();
                int coarse_unknowns = 0;
                int block = request;
                if (block == COARSE_BY_COUNTS) {
                    block = coarse_block_size(scene, static_cast<Real>(values), &coarse_unknowns);
                } else if (block >= 0) {
                    coarse_blocks(scene, block, &coarse_unknowns);
                }
                cache.coarse_request = request;
                cache.coarse_block = block;
                cache.coarse_unknowns = coarse_unknowns;
                cache.coarse_rows.reset();
                cache.levels.clear();
                ms_coarse_size = ms_between(t, Clock::now());
            }
            const int block = cache.coarse_block;
            const bool wants_coarse = block != COARSE_NONE && cache.coarse_unknowns > 0;
            if (wants_coarse && !cache.coarse_rows) {
                rows_made = detail::async_setup([&ops, &scene, &transport, block, relation, ready]() {
                    return std::unique_ptr<const CoarseLevel>(
                        std::make_unique<CoarseLevel>(ops, scene, transport, block, relation, nullptr, false, ready));
                });
            }
            if (!fine_rounds && options.compressed && !cache.feedback &&
                (ready.valid() || transport.mode.format == BlockFormat::SPARSE)) {
                const char* mode = solve_setting("BOLT_COMPRESSED_FAST");
                if (!mode)
                    mode = fast_setting("BOLT_COMPRESSED_FAST");
                const bool fast = mode && std::strcmp(mode, "1") == 0;
                check_basis = fast && (gpu::check_against_cpu() || cache_check());
                basis_made = detail::async_setup([&, relation, fast, ready]() {
                    const auto start = Clock::now();
                    auto p = std::make_unique<const response::Basis>(ops, scene, relation, fast);
                    const auto made = Clock::now();
                    if (ready.valid())
                        ready.get();
                    const auto feedback_start = Clock::now();
                    cache.feedback = std::make_unique<const response::Feedback>(*p, transport.H, fast);
                    cache.basis = std::move(p);
                    ms_basis = ms_between(start, made);
                    ms_feedback = ms_between(feedback_start, Clock::now());
                });
            }
            if (ready.valid()) {
                ready.get();
                if (gpu::check_against_cpu()) {
                    const auto ref = make_transport(scene, ops.mode);
                    const auto& got = *cache.transport;
                    if (got.H.start != ref.H.start || got.H.cols != ref.H.cols || !same_bits(got.H.vals, ref.H.vals) ||
                        !same_bits(got.lost, ref.lost) || !same_bits(got.sink, ref.sink) ||
                        !same_bits(got.lines, ref.lines))
                        throw std::runtime_error("GPU_CHECK borrowed transport differs");
                }
                cache.made = true;
                ms_transport = std::max<double>(0.0, ms_between(t_structure, Clock::now()) - ms_coarse_size);
            }
        };

        const bool no_dark =
            std::getenv("BOLT_SOLVE_NO_DARK") && std::strcmp(std::getenv("BOLT_SOLVE_NO_DARK"), "1") == 0;
        const bool dark_given = no_dark || (options.dark != nullptr && options.dark->size() == N);
        const char* mask = std::getenv("BOLT_GPU_DARK_MASK");
        const bool device_mask = fine_rounds && mask && std::strcmp(mask, "1") == 0 && N &&
                                 ops.mode.format == BlockFormat::SPARSE && gpu::inside_enabled();
        std::future<std::shared_ptr<const DarkGraph>> dark_graph_made;
        const auto start_graph = [&] {
            if (!dark_given && !device_mask) {
                dark_graph_made =
                    detail::async_setup([&ops, &scene, relation] { return dark_graph(ops, scene, relation); });
            }
        };
        if (fresh && gpu::stream_upload_enabled() && ops.mode.format == BlockFormat::SPARSE && N >= 2) {
            // The structure was checked above. H, coarse/basis and the dark graph
            // need no GPU state. Only the caller touches cache.gpu and CUDA.
            auto structure = detail::async_setup(setup);
            start_graph();
            gpu::stream_operators(*cache.gpu, ops, scene, relation, [&]() -> const Transport& {
                structure.get();
                return *cache.transport;
            });
            if (structure.valid())
                structure.get();  // non-sparse block refused
            // Charge just the exposed upload to RHS, preserving additivity. The
            // GPU_SOLVE operators timer includes the overlap with H and sizing.
            ms_rhs = std::max<double>(0.0, ms_between(t_structure, Clock::now()) - ms_transport - ms_coarse_size);
        } else {
            setup();
            start_graph();
        }
        const Transport& transport = *cache.transport;
        const int block = cache.coarse_block;
        const bool wants_coarse = block != COARSE_NONE && cache.coarse_unknowns > 0;

        // The right-hand side b = S + F laid_in, including the relation's IN targets (the one a solve
        // made from these S and laid_in, when held).
        const auto t_rhs = Clock::now();
        std::vector<Colour> b;
        bool rhs_on_gpu = false;
        if (!cache.rhs.empty() && cache.rhs_on_gpu == gpu::enabled() && same_colours(cache.rhs_S, S) &&
            same_colours(cache.rhs_laid_in, laid_in)) {
            b = cache.rhs;
            rhs_on_gpu = cache.rhs_on_gpu;
        } else {
            b = S;
            std::vector<Colour> deposit;
            rhs_on_gpu =
                gpu::enabled() && gpu::apply(*cache.gpu, ops, scene, relation, transport, laid_in, true, deposit);
            if (!rhs_on_gpu) {
                deposit = apply(ops, scene, laid_in, FORMAT_ALL, relation);
            }
            for (std::size_t k = 0; k < N; ++k) {
                b[k] = b[k] + deposit[k];
            }
            if (cache.rhs.empty()) {
                cache.rhs_S = S;
                cache.rhs_laid_in = laid_in;
                cache.rhs = b;
                cache.rhs_on_gpu = rhs_on_gpu;
            }
        }
        ms_rhs += ms_between(t_rhs, Clock::now());
        // The unknowns nothing can ever put light on, made once from the operators' structure and the
        // sources (a pass over the non-zeros): the cells that take them are given them, the read keeps them.
        {
            if (no_dark) {
                fs.dark.assign(N, 0);
            } else if (dark_given) {
                fs.dark = *options.dark;
                for (std::size_t k = 0; k < N; ++k) {
                    (k < static_cast<std::size_t>(num.entry_count) ? fs.dark_entries : fs.dark_private) +=
                        fs.dark[k] != 0 ? 1 : 0;
                }
            } else if (device_mask) {
                const auto t = Clock::now();
                if (!rhs_on_gpu)
                    throw std::runtime_error("device reachability requires resident operators");
                gpu::dark_mask(*cache.gpu, b, laid_in, num.entry_count, fs);
                ms_dark = ms_between(t, Clock::now());
            } else {
                const auto t = Clock::now();
                const std::shared_ptr<const DarkGraph> graph = dark_graph_made.get();
                DarkSet dark = dark_unknowns(*graph, ops, scene, b, laid_in, relation);
                ms_dark = ms_between(t, Clock::now());
                fs.dark = std::move(dark.dark);
                fs.dark_edges = static_cast<OpCount>(dark.edges);
                fs.dark_entries = dark.dark_entries;
                fs.dark_private = dark.dark_private;
            }
        }
        // Keep ordered callbacks on the caller before the loop. In particular an APPLY block
        // may read state they set. Only independent callbacks can overlap a GPU solve.
        const bool overlap = rhs_on_gpu && independent_callbacks(cells, CallbackWhen::BEFORE_SOLVE);
        FieldSolution before;
        const auto make_support = [&](FieldSolution& output) {
            const auto t = Clock::now();
            run_callbacks(CallbackWhen::BEFORE_SOLVE, cells, ops, num, {}, {}, b, {}, fs.dark, output);
            ms_support = ms_between(t, Clock::now());
        };
        std::future<void> support_made;
        if (overlap) {
            before.products.assign(cells.size(), {});
            support_made = detail::async_setup([&] { make_support(before); });
        } else {
            make_support(fs);
        }
        const auto join_support = [&]() {
            if (support_made.valid()) {
                const auto t = Clock::now();
                support_made.get();
                ms_support_wait += ms_between(t, Clock::now());
                for (std::size_t c = 0; c < cells.size(); ++c) {
                    fs.products[c].merge(before.products[c]);
                }
            }
        };

        // The coarse level: its rows, factored for this solve's dark set (the level held for it when
        // there is one).
        // Group straight rows once while support and coarse rows are in flight.
        const bool device_flight = rhs_on_gpu && gpu::resident_post() && N && options.emit && options.after_first &&
                                   relation && relation->tagged &&
                                   (!options.first_in_delta || options.first_in_delta->size() == N) &&
                                   (!options.first_out_delta || options.first_out_delta->size() == N);
        if (device_flight)
            gpu::prepare_flight(*cache.gpu, num, *relation);
        const CoarseLevel* coarse = nullptr;
        if (wants_coarse) {
            if (rows_made.valid()) {
                const auto t = Clock::now();
                cache.coarse_rows = rows_made.get();
                ms_coarse_wait = ms_between(t, Clock::now());
            }
            for (const SolveCache::Factored& f : cache.levels) {
                if (f.dark == fs.dark) {
                    coarse = f.level.get();
                }
            }
            if (!coarse) {
                const auto t = Clock::now();
                if (cache.levels.size() >= 4) {
                    cache.levels.erase(cache.levels.begin());
                }
                cache.levels.push_back({fs.dark, std::make_unique<const CoarseLevel>(*cache.coarse_rows, &fs.dark)});
                coarse = cache.levels.back().level.get();
                ms_factor = ms_between(t, Clock::now());
            }
            fs.coarse_block = block;
            fs.coarse_unknowns = coarse->unknowns();
            fs.coarse_build_count = coarse->build_count();
            fs.coarse_correction_count = coarse->correction_count();
            fs.coarse_row_values = static_cast<OpCount>(coarse->row_values());
            fs.apply_passes += coarse->apply_passes();
        }
        if (basis_made.valid()) {
            const auto t = Clock::now();
            basis_made.get();
            ms_basis_wait = ms_between(t, Clock::now());
            ms_coarse_wait += ms_basis_wait;  // Preserve the original aggregate.
            if (check_basis) {
                check_compression(ops, scene, relation, transport.H, *cache.feedback);
            }
        }

        // The iterate holds the relation's IN deposits alongside OUT and private values.
        // On IN, x = u + H u feeds those deposits to the receiver in the next round.
        std::vector<Colour> u, x(N);
        Real stop = numerics().solve_stop;
        if (const char* tol = std::getenv("BOLT_SOLVE_TOL"); tol && tol[0] != '\0') {
            const Real v = static_cast<Real>(std::atof(tol));
            if (v > 0)
                stop = v;
        }
        const auto t_loop = std::chrono::steady_clock::now();
        // The CPU loop (the reference): fills u and the round counts of fs.
        // The right-hand side of the CPU loop: b, or in the check one made on the CPU alone.
        const std::vector<Colour>* loop_b = &b;
        auto cpu_loop = [&]() {
            if (options.compressed) {
                u = response::iterate(ops, scene, relation, transport, options, *loop_b, fs, stop,
                                      cache.feedback.get());
            } else {
                u = options.initial != nullptr && options.initial->size() == N ? *options.initial : *loop_b;
                std::vector<Colour> hu, next, d(N);
                for (int it = 1;; ++it) {
                    apply_transport(transport, u, hu);
                    for (std::size_t k = 0; k < N; ++k) {
                        x[k] = u[k] + hu[k];
                    }
                    next = apply(ops, scene, x, FORMAT_ALL, relation);
                    ++fs.t_applications;
                    for (std::size_t k = 0; k < N; ++k) {
                        next[k] = next[k] + (*loop_b)[k];
                    }
                    Real worst = 0.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        Real change = 0.0, total = 0.0;
                        for (std::size_t k = 0; k < N; ++k) {
                            const Real v = next[k][ch];
                            if (!std::isfinite(v) || !std::isfinite(u[k][ch])) {
                                throw std::runtime_error("solve: nonfinite iterate at round " + std::to_string(it) +
                                                         ", unknown " + std::to_string(k) + ", channel " +
                                                         std::to_string(ch));
                            }
                            change += std::fabs(v - u[k][ch]);
                            total += std::fabs(v);
                        }
                        if (!std::isfinite(change) || !std::isfinite(total)) {
                            throw std::runtime_error("solve: nonfinite convergence norm at round " +
                                                     std::to_string(it));
                        }
                        worst = std::max(worst, total > 0.0 ? change / total : Real(0));
                    }
                    for (std::size_t k = 0; k < N; ++k) {
                        d[k] = next[k] - u[k];
                    }
                    u.swap(next);
                    fs.rounds = it;
                    fs.last_change = worst;
                    if (worst <= stop) {
                        break;
                    }
                    if (it >= options.max_rounds) {
                        throw std::runtime_error("solve: not converged in " + std::to_string(it) +
                                                 " rounds (the last round changed the solution by " +
                                                 std::to_string(worst) + ")");
                    }
                    if (coarse) {
                        coarse->correct(d, u);
                        ++fs.corrections;
                        fs.apply_passes += coarse->has_apply() ? 1 : 0;
                        fs.coarse_h_calls += coarse->has_apply() ? 1 : 0;
                    }
                }
            }
        };
        bool on_gpu = false;
        if (options.supplied_field) {
            if (options.supplied_field->size() != N || (!rhs_on_gpu && !std::getenv("BOLT_FIELD_PROBE")))
                throw std::invalid_argument("invalid field materialization");
            u = *options.supplied_field;
            on_gpu = rhs_on_gpu;
        } else if (gpu::enabled()) {
            on_gpu = !fine_rounds && options.compressed
                         ? cache.feedback && gpu::compressed(*cache.gpu, ops, scene, relation, transport,
                                                             *cache.feedback, options, b, stop, fs, u, compressed_stats)
                         : gpu::standard(*cache.gpu, ops, scene, relation, transport, coarse, options, b, stop, fs, u,
                                         fine_rounds);
            if (fine_rounds && !on_gpu)
                throw std::runtime_error("fixed fine iteration requires device operators");
            if (on_gpu && gpu::check_against_cpu()) {
                const std::vector<Colour> u_gpu = u;
                // The CPU's own right-hand side (F laid_in on the CPU), not the GPU's.
                std::vector<Colour> b_cpu = S;
                {
                    const std::vector<Colour> deposit = apply(ops, scene, laid_in, FORMAT_ALL, relation);
                    for (std::size_t k = 0; k < N; ++k) {
                        b_cpu[k] = b_cpu[k] + deposit[k];
                    }
                }
                gpu::report_difference("b", b, b_cpu);
                loop_b = &b_cpu;
                const FieldSolution keep_counts = fs;
                const auto t_cpu = std::chrono::steady_clock::now();
                cpu_loop();
                std::printf("GPU_CHECK cpu loop_ms=%.1f rounds=%d\n",
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu).count(),
                            fs.rounds);
                gpu::report_difference(options.compressed ? "compressed u" : "standard u", u_gpu, u);
                u = u_gpu;
                loop_b = &b;
                fs.rounds = keep_counts.rounds;
                fs.last_change = keep_counts.last_change;
                fs.t_applications = keep_counts.t_applications;
                fs.corrections = keep_counts.corrections;
                fs.projections = keep_counts.projections;
            }
        }
        if (!on_gpu && !options.supplied_field) {
            cpu_loop();
        }
        const auto t_loop_end = Clock::now();
        const double ms_loop =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_loop).count();
        const bool inside = on_gpu && gpu::inside_enabled();
        bool wants_landed = false, wants_incident = false;
        for (const UnifiedCell& cell : cells) {
            for (const auto& [name, item] : cell.callbacks.items) {
                for (const CallbackTakes t : item.takes) {
                    wants_landed = wants_landed || t == CallbackTakes::RELATION_LANDED;
                    wants_incident = wants_incident || t == CallbackTakes::RELATION_INCIDENT;
                }
            }
        }
        const bool resident = inside && gpu::resident_post();
        const bool queued = resident && wants_landed && relation && relation->unknowns > relation->entries;
        fs.u = u;
        if (inside) {
            gpu::ordered(*cache.gpu, gpu::Product::Transport, u, fs.xu);
            if (queued)
                gpu::begin_landing(*cache.gpu);
            if (gpu::check_against_cpu()) {
                std::vector<Colour> ref;
                apply_transport(transport, u, ref);
                if (!same_bits(fs.xu, ref))
                    throw std::runtime_error("GPU_CHECK post transport differs");
            }
        } else {
            apply_transport(transport, u, fs.xu);
        }
        fs.in_field.resize(N);
#pragma omp parallel for schedule(static) if (inside && N > 65536)
        for (std::size_t k = 0; k < N; ++k) {
            fs.in_field[k] = fs.xu[k] + laid_in[k];
        }
        // A relation line on IN is an internal transfer, not a second lamp source.
        // Publish only OUT and private values in fs.u (docs/field_in.md).
        if (relation) {
            for (const auto& entries : num.in_global) {
                for (const int e : entries) {
                    const std::size_t g = static_cast<std::size_t>(e);
                    fs.in_field[g] = fs.in_field[g] + u[g];
                    fs.ledger.relation_in = fs.ledger.relation_in + u[g];
                    fs.u[g] = Colour{};
                }
            }
        }

        const auto t_ledger = Clock::now();
        // The ledger: what was put in and where it went.
        std::future<void> ledger_made;
        {
            FieldLedger& l = fs.ledger;
            std::vector<Colour> xtot(N);
#pragma omp parallel for schedule(static)
            for (std::size_t k = 0; k < N; ++k) {
                xtot[k] = k < static_cast<std::size_t>(num.entry_count) ? fs.in_field[k] : u[k];
            }
            // The cells' own output (the chosen cells' KEPT blocks skipped): what each cell
            // sends on itself; G's output is booked as it is made (the unmixed light
            // that left a chosen cell by lines, less what never landed).
            std::vector<Colour> y;
            if (!(on_gpu && gpu::apply(*cache.gpu, ops, scene, relation, transport, xtot, false, y))) {
                y = apply_blocks(ops, scene, xtot, FORMAT_ALL, relation);
            }
            // Keep CUDA on the caller. The scalar ledger owns only ledger and block
            // fields, and retains the original summation order while post runs.
            auto book = [&, xtot = std::move(xtot), y = std::move(y)] {
                l.correction = options.correction;
                l.S = sum_of(S);
                l.laid_in = sum_of(laid_in);
                for (std::size_t c = 0; c < cells.size(); ++c) {
                    if (!ops.parts[c]) {
                        continue;
                    }
                    Colour input{}, output{};
                    for (const int e : num.in_global[c]) {
                        input = input + xtot[static_cast<std::size_t>(e)];
                    }
                    for (const int e : num.out_global[c]) {
                        output = output + y[static_cast<std::size_t>(e)];
                    }
                    for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                        for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                            const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                            input = input + xtot[g];
                            output = output + y[g];
                        }
                    }
                    Colour by_lines{};
                    if (relation && relation->chosen(c)) {
                        // The unmixed light of the cell's in-entries: it left by lines.
                        for (const int e : num.in_global[c]) {
                            by_lines = by_lines +
                                       relation->kept[static_cast<std::size_t>(e)] * xtot[static_cast<std::size_t>(e)];
                        }
                        // The share of a private unknown's exit that goes on as lines (H).
                        for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                            for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                                const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                                by_lines = by_lines + relation->kept[g] * xtot[g];
                            }
                        }
                    }
                    const Colour gone = input - output - by_lines;
                    if (ops.losses[c]) {
                        const FieldLosses& L = *ops.losses[c];
                        // For a cell whose unmixed light goes by a relation made by lines, the
                        // `kept` share of the relation and the builder's own losses are two
                        // estimates of one thing (different lines): the cell's own sum
                        // (input less output less what left by lines) is booked as `taken`, and
                        // their difference is the gap (the noise between the two).
                        const bool own_sum = relation && relation->chosen(c);
                        Colour booked{};
                        for (std::size_t i = 0; i < num.in_global[c].size(); ++i) {
                            const Colour w = xtot[static_cast<std::size_t>(num.in_global[c][i])];
                            if (!own_sum) {
                                l.absorbed = l.absorbed + L.absorbed[i] * w;
                                l.cut = l.cut + L.cut[i] * w;
                                l.lost_in_cell = l.lost_in_cell + L.lost[i] * w;
                                if (i < L.unresolved.size()) {
                                    l.unresolved = l.unresolved + L.unresolved[i] * w;
                                }
                            }
                            booked = booked + (L.absorbed[i] + L.cut[i] + L.lost[i] +
                                               (i < L.unresolved.size() ? L.unresolved[i] : Colour{})) *
                                                  w;
                        }
                        if (own_sum) {
                            l.taken = l.taken + gone;
                        }
                        l.builder_gap = l.builder_gap + (gone - booked);
                    } else {
                        l.taken = l.taken + gone;
                    }
                }
                for (int e = 0; e < num.entry_count; ++e) {
                    if (scene.faces.entry_side(e) != SIDE_OUT) {
                        continue;
                    }
                    const std::size_t i = static_cast<std::size_t>(e);
                    l.sink = l.sink + transport.sink[i] * u[i];
                    l.lost_in_transport = l.lost_in_transport + transport.lost[i] * u[i];
                    l.to_lines = l.to_lines + transport.lines[i] * u[i];
                }
                // The four blocks' fluxes at the solution (a channel mean each).
                {
                    const auto mean = [](const Colour& c) { return (c.x + c.y + c.z) / 3.0; };
                    Real ff = 0.0, fr = 0.0, landed = 0.0, crossings = 0.0;
                    for (int e = 0; e < num.entry_count; ++e) {
                        if (scene.faces.entry_side(e) == SIDE_OUT) {
                            ff += mean(y[static_cast<std::size_t>(e)]);
                        }
                    }
                    if (relation) {
                        for (int g = 0; g < num.unknown_count; ++g) {
                            const Colour k = relation->kept[static_cast<std::size_t>(g)];
                            const Colour lost = relation->lost[static_cast<std::size_t>(g)];
                            // The lines' losses, booked in this pass (one accumulator, the same order).
                            l.lost_by_lines = l.lost_by_lines + lost * xtot[static_cast<std::size_t>(g)];
                            fr += mean(k * xtot[static_cast<std::size_t>(g)]);
                            landed += mean((k - lost) * xtot[static_cast<std::size_t>(g)]);
                            if (!relation->cross_start.empty()) {
                                for (int j = relation->cross_start[static_cast<std::size_t>(g)];
                                     j < relation->cross_start[static_cast<std::size_t>(g) + 1]; ++j) {
                                    crossings += mean(relation->cross_weight[static_cast<std::size_t>(j)] *
                                                      xtot[static_cast<std::size_t>(g)]);
                                }
                            }
                        }
                    }
                    fs.block_ff = ff;
                    fs.block_fr = fr;
                    // Rays in -> field: the lamp end's S, its light laid on the in-entries of cells with
                    // no ray part, and what the relation landed.
                    Real laid = 0.0;
                    for (const Colour& v : laid_in) {
                        laid += mean(v);
                    }
                    fs.block_rf = mean(l.S) + laid + landed;
                    fs.block_rr = crossings;
                }
                // S and laid_in hold the correction's light; the residual is taken against the sources WITHOUT it,
                // so that a correction that makes or takes energy (its moments do not add to zero over all
                // its targets, the sink included) shows as the residual, not as put-in light.
                l.residual = l.S + l.laid_in - l.correction - l.absorbed - l.cut - l.lost_in_cell - l.unresolved -
                             l.taken - l.sink - l.lost_in_transport - l.to_lines - l.lost_by_lines;
            };
            if (inside)
                ledger_made = detail::async_setup(std::move(book));
            else
                book();
        }

        const auto t_landed = Clock::now();
        std::future<OpCount> incident_made;
        // What the relation landed on the private unknowns from the solved light, made once for the
        // callbacks that take it (a pass over G's values on private unknowns, no pass of the loop).
        if (options.incident) {
            // The lamp's incident light, as the lamp side made it: no correction in it.
            fs.incident = *options.incident;
        }
        if ((wants_landed || wants_incident) && relation && relation->unknowns > relation->entries) {
            // The sources of the relation's rows at the solution: the in-field on the in-entries (G) and
            // the private solution on the private unknowns (H).
#pragma omp parallel for schedule(static)
            for (std::size_t k = 0; k < N; ++k) {
                x[k] = u[k] + fs.xu[k];
            }
            if (wants_landed) {
                if (inside) {
                    if (queued)
                        gpu::read_landing(*cache.gpu, fs.relation_landed);
                    else
                        gpu::ordered(*cache.gpu, gpu::Product::PrivateG, x, fs.relation_landed);
                    fs.relation_landed_count =
                        relation->col_start[relation->unknowns] - relation->col_start[relation->entries];
                    if (gpu::check_against_cpu()) {
                        std::vector<Colour> ref(N);
                        apply_relation_private(*relation, x, ref);
                        if (!same_bits(fs.relation_landed, ref))
                            throw std::runtime_error("GPU_CHECK post private G differs");
                        std::printf("GPU_POST H and private G same bits\n");
                    }
                } else {
                    fs.relation_landed.assign(N, Colour{});
                    fs.relation_landed_count =
                        static_cast<OpCount>(apply_relation_private(*relation, x, fs.relation_landed));
                }
            }
            if (wants_incident && !relation->inc_start.empty()) {
                // The private RHS already includes G(laid_in) after response. Its
                // incident twin has no RHS counterpart: evaluate it on the full
                // incoming field, including external IN, only after the landing.
                auto incident = [&]() {
                    for (const auto& group : num.in_global)
                        for (int j : group)
                            x[j] = fs.in_field[j];
                    fs.relation_incident.assign(N, Colour{});
                    return static_cast<OpCount>(apply_relation_incident(*relation, x, fs.relation_incident));
                };
                if (resident)
                    incident_made = detail::async_setup(incident);
                else
                    fs.relation_landed_count += incident();
            }
        }
        const auto t_uncorrected = Clock::now();
        // The right-hand side the callbacks are handed: this solve's own, or in a corrected solve the
        // one of the sources without the correction (SolveOptions::uncorrected_S).
        std::vector<Colour> b_uncorrected;
        const std::vector<Colour>* b_held = nullptr;
        if (options.uncorrected_S != nullptr && options.uncorrected_S->size() == N) {
            // The right-hand side a solve made from the same sources by the same path, when held.
            const bool held = options.uncorrected_laid_in != nullptr && options.uncorrected_laid_in->size() == N &&
                              !cache.rhs.empty() && cache.rhs_on_gpu == on_gpu &&
                              same_colours(cache.rhs_S, *options.uncorrected_S) &&
                              same_colours(cache.rhs_laid_in, *options.uncorrected_laid_in);
            if (held) {
                // By reference: nothing changes the cache before the callbacks run.
                b_held = &cache.rhs;
                ++fs.callback_rhs_calls;
            } else {
                b_uncorrected = *options.uncorrected_S;
            }
            if (!held && options.uncorrected_laid_in != nullptr && options.uncorrected_laid_in->size() == N) {
                std::vector<Colour> deposit;
                if (!(on_gpu && gpu::apply(*cache.gpu, ops, scene, relation, transport, *options.uncorrected_laid_in,
                                           true, deposit))) {
                    deposit = apply(ops, scene, *options.uncorrected_laid_in, FORMAT_ALL, relation);
                }
                ++fs.callback_rhs_calls;
                for (std::size_t k = 0; k < N; ++k) {
                    b_uncorrected[k] = b_uncorrected[k] + deposit[k];
                }
            }
        }
        const std::vector<Colour>& b_callbacks =
            b_held != nullptr ? *b_held : (b_uncorrected.empty() ? b : b_uncorrected);
        const auto t_join = Clock::now();
        if (!inside)
            join_support();
        const auto t_flight = Clock::now();
        int flight_rounds = 0;
        bool reused_send = false;
        // The flight depends only on the source lanes and transport, never on u or b.
        // The reference always uses the host and bypasses the initial product cache.
        auto observe = [&](FieldSolution& result, const Transport& flight_transport, bool fast) {
            // Observation products only. No new source is fed to the solver.
            // Zero-response transfer: carried through exits but stopped BEFORE the first scattering response.
            if (options.emit && options.after_first && relation && relation->tagged) {
                const auto& e = *options.emit;
                const bool device = fast && device_flight;
                const bool reuse = device && gpu::reuse_flight_inputs(*cache.gpu, options);
                std::vector<Colour> frontier, next(device ? 0 : N), flight(N), out0(N), arrived(N);
                if (!reuse)
                    frontier = e;
                result.flight_local = options.flight_local ? *options.flight_local : std::vector<char>(cells.size(), 0);
                // An external IN is part of a cell's arrival and drives its straight exits.
                // It is not a second incidence of the solved relation (see x = u + xu above).
                if (!reuse && options.first_boundary) {
                    for (const auto& group : num.in_global)
                        for (int j : group) {
                            flight[j] = frontier[j] = (*options.first_boundary)[j];
                        }
                }
                std::vector<Colour> relation_input;
                if (!device)
                    relation_input = e;
                bool done = false;
                std::vector<Colour> send;
                for (int iteration = 0; iteration < options.max_rounds; iteration++) {
                    if (reuse) {
                        reused_send = true;
                        done = gpu::flight(*cache.gpu, options, frontier, send, flight_rounds, flight, relation_input,
                                           out0, arrived);
                        break;
                    }
                    if (fast)
                        ++flight_rounds;
                    if (device && gpu::flight_chain()) {
                        // The cooperative kernel forms all B exits, including the seed pass.
                        send.resize(N);
                    } else if (fast && !device && iteration == 0 && !cache.first_send.empty() &&
                               same_colours(cache.first_frontier, frontier)) {
                        send = cache.first_send;
                        reused_send = true;
                    } else {
                        // Scaled exits multiply AFTER the block sum on the CPU. The
                        // flattened B pre-scales terms, so keep that initial pass on
                        // the host. Later frontiers contain only IN, no private light.
                        if (fast && (iteration > 0 || relation->exit_scale.empty())) {
                            gpu::ordered(*cache.gpu, gpu::Product::Exits, frontier, send);
                        } else {
                            send = apply_blocks(ops, scene, frontier, FORMAT_ALL, relation);
                            std::fill(send.begin() + num.entry_count, send.end(), Colour{});
                        }
                        if (fast && !device && iteration == 0 && cache.first_send.empty()) {
                            cache.first_frontier = frontier;
                            cache.first_send = send;
                        }
                    }
                    if (iteration == 0 && options.lamp_exit) {
                        for (const auto& group : num.out_global)
                            for (int j : group)
                                send[j] = send[j] + (*options.lamp_exit)[j];
                    }
                    if (!device && iteration == 0 && options.first_out_delta) {
                        for (const auto& group : num.out_global)
                            for (int j : group)
                                send[j] = send[j] + (*options.first_out_delta)[j];
                    }
                    if (device) {
                        done = gpu::flight(*cache.gpu, options, frontier, send, flight_rounds, flight, relation_input,
                                           out0, arrived);
                        break;
                    }
                    for (const auto& t : relation->straight_out) {
                        send[t.out] = send[t.out] + t.weight * frontier[t.in];
                    }
                    // Directional post-response landing excludes external IN, already in the RHS.
                    for (const auto& group : num.out_global)
                        for (int j : group)
                            out0[j] = out0[j] + send[j];
                    if (fast) {
                        gpu::ordered(*cache.gpu, gpu::Product::Transport, send, next);
                        // The first iteration clears all emission lanes. Subsequent
                        // frontiers already have zero OUT and private values.
                        if (!iteration)
                            std::fill(frontier.begin(), frontier.end(), Colour{});
                        int active = 0;
#pragma omp parallel for schedule(static) reduction(| : active) if (N > 65536)
                        for (std::size_t c = 0; c < num.in_global.size(); ++c) {
                            for (int j : num.in_global[c]) {
                                relation_input[j] = relation_input[j] + next[j];
                                const Colour a = !iteration && options.first_in_delta
                                                     ? next[j] + (*options.first_in_delta)[j]
                                                     : next[j];
                                flight[j] = flight[j] + a;
                                frontier[j] = a;
                                active |= a.x != 0 || a.y != 0 || a.z != 0;
                            }
                        }
                        done = active == 0;
                        if (done)
                            break;
                        continue;
                    }
                    apply_transport(flight_transport, send, next);
                    for (const auto& group : num.in_global)
                        for (int j : group)
                            relation_input[j] = relation_input[j] + next[j];
                    if (iteration == 0 && options.first_in_delta) {
                        for (const auto& group : num.in_global)
                            for (int j : group)
                                next[j] = next[j] + (*options.first_in_delta)[j];
                    }
                    std::fill(frontier.begin(), frontier.end(), Colour{});
                    done = true;
                    for (const auto& group : num.in_global)
                        for (int j : group) {
                            const Colour a = next[j];
                            flight[j] = flight[j] + a;
                            frontier[j] = a;
                            if (a.x != 0 || a.y != 0 || a.z != 0)
                                done = false;
                        }
                    if (done)
                        break;
                }
                if (done) {
                    // Pre-response rows instead include external IN and its first-flight correction.
                    if (!device) {
                        auto incidence = e;
                        for (const auto& group : num.in_global)
                            for (int j : group)
                                incidence[j] = flight[j];
                        for (const auto& t : relation->straight_inc) {
                            arrived[t.out] = arrived[t.out] + t.weight * incidence[t.in];
                        }
                    }
                    result.first_relation_input = std::move(relation_input);
                    result.first_in = std::move(flight);
                    result.first_out = std::move(out0);
                    result.first_z = e;
                    result.first_rel = std::move(arrived);
                    result.after_first = *options.after_first;
                }
            }
        };
        observe(fs, transport, inside);
        if (on_gpu && gpu::check_against_cpu()) {
            FieldSolution reference;
            // Rebuild H as in a plain CPU solve, bypassing the shared solve cache.
            observe(reference, make_transport(scene, ops.mode), false);
            if (!same_flight(fs, reference)) {
                throw std::runtime_error("GPU_CHECK first-flight fields differ from CPU");
            }
            std::printf("GPU_CHECK flight n=%zu cells=%zu same bits\n", fs.first_in.size(), fs.flight_local.size());
        }
        const auto t_flight_end = Clock::now();
        if (inside)
            join_support();
        if (incident_made.valid()) {
            const auto wait = Clock::now();
            fs.relation_landed_count += incident_made.get();
            std::printf("GPU_POST incident_wait_ms=%.2f\n", ms_between(wait, Clock::now()));
        }
        if (ledger_made.valid()) {
            const auto wait = Clock::now();
            ledger_made.get();
            std::printf("GPU_POST flight_rounds=%d reused_send=%d ledger_wait_ms=%.2f\n", flight_rounds,
                        int(reused_send), ms_between(wait, Clock::now()));
        }
        const auto t_after = Clock::now();
        run_callbacks(CallbackWhen::AFTER_SOLVE, cells, ops, num, fs.u, fs.in_field, b_callbacks, fs.relation_landed,
                      fs.dark, fs);
        {
            const auto now = std::chrono::steady_clock::now();
            const double total = std::chrono::duration<double, std::milli>(now - t_begin).count();
            const double setup = std::chrono::duration<double, std::milli>(t_loop - t_begin).count();
            std::printf("SOLVE_TIMES %s%s setup_ms=%.1f loop_ms=%.1f post_ms=%.1f total_ms=%.1f rounds=%d\n",
                        options.compressed ? "compressed" : "standard", on_gpu ? " gpu" : " cpu", setup, ms_loop,
                        total - setup - ms_loop, total, fs.rounds);
            char compressed_phases[256] = {};
            if (options.compressed) {
                std::snprintf(compressed_phases, sizeof(compressed_phases),
                              "; compressed: basis_ms=%.1f feedback_ms=%.1f basis_wait_ms=%.1f basis_pack_ms=%.1f "
                              "basis_upload_ms=%.1f ordered_rechecks=%d",
                              ms_basis, ms_feedback, ms_basis_wait, compressed_stats.pack_ms,
                              compressed_stats.upload_ms, compressed_stats.ordered_rechecks);
            }
            std::printf("SOLVE_PHASES setup: transport_ms=%.1f rhs_ms=%.1f dark_ms=%.1f coarse_wait_ms=%.1f "
                        "factor_ms=%.1f; post: in_field_ms=%.1f ledger_ms=%.1f landed_ms=%.1f uncorrected_ms=%.1f "
                        "flight_ms=%.1f callbacks_ms=%.1f; more: checks_ms=%.1f coarse_size_ms=%.1f support_ms=%.1f "
                        "support_wait_ms=%.1f setup_other_ms=%.1f%s\n",
                        ms_transport, ms_rhs, ms_dark, ms_coarse_wait, ms_factor, ms_between(t_loop_end, t_ledger),
                        ms_between(t_ledger, t_landed), ms_between(t_landed, t_uncorrected),
                        ms_between(t_uncorrected, t_join), ms_between(t_flight, t_flight_end), ms_between(t_after, now),
                        ms_checks, ms_coarse_size, ms_support, ms_support_wait,
                        std::max<double>(0.0, setup - (ms_checks + ms_transport + ms_coarse_size + ms_rhs + ms_dark +
                                                       ms_coarse_wait + ms_factor + (overlap ? 0.0 : ms_support))),
                        compressed_phases);
        }
        if (options.cache && cache_check()) {
            SolveOptions alone = options;
            alone.cache = nullptr;
            compare_solutions(fs, solve(cells, ops, scene, S, laid_in_given, alone, relation));
        }
        return fs;
    }

}  // namespace bolt
