#include "deposit.hpp"
#include "../stage_options.hpp"
#include "bolt/backend/frame/correction.hpp"
#include "solve_cost.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    FieldSolution corrected_solution(const std::vector<UnifiedCell>& cells, const Operators& ops,
                                     const AssembledScene& scene, const std::vector<Colour>& S,
                                     const std::vector<Colour>& laid_in, const SolveOptions& options,
                                     const EntryRelation* relation, FieldSolution first, int order, StageCost* cost,
                                     OutSlopes* accepted_slopes, SolveStageTimes* times,
                                     [[maybe_unused]] DepositPlan* plan, CorrectionProbe* probe) {
        SolveStageTimes unused;
        auto& timing = times ? *times : unused;
        const bool check = stage_options::enabled("BOLT_STAGE_CHECK");
        const bool fast = stage_options::fast();
        if (accepted_slopes)
            accepted_slopes->clear();
        const auto t0 = std::chrono::steady_clock::now();
        const EntryNumbering& num = scene.numbering;
        FieldSolution solution = std::move(first);
        // The structurally dark unknowns are the first solve's (the correction's sources are numerical
        // and would light everything they reach), except where the correction itself lays light: an
        // unknown it lays light on is lit (its light is not dropped).
        const std::vector<char> dark = solution.dark;
        OpCount rounds = 0;
        cost->matrices.clear();
        long values = 0;
        // What the corrections lay in all, summed over the targets (a channel mean; printed). The
        // correction moves light between targets, so the sum is zero WHERE the table's first moments of
        // all the targets of a column add to zero; the moments of the sink, of the lost share and of
        // the lines the landing rule continues are laid nowhere, so where a column has those the sum is
        // minus their part: light the correction made or took, booked as FieldLedger::correction.
        Real laid_sum = 0.0, laid_abs = 0.0;
        int accepted = 0;
        Real rejected_min = 0;
        CompensatedSum omitted_abs[3], first_signed[3], first_abs[3];
        for (int k = 0; k < order; ++k) {
            auto mark = timing.now();
            std::vector<Colour> source = S;
            std::vector<Colour> laid = laid_in;
            const bool split_source = !solution.first_in.empty();
            std::vector<Colour> d_in(split_source ? S.size() : 0), d_out(d_in.size());
            BoundaryCorrection boundary;
            OutSlopes trial_slopes;
            Colour vacuum{};
#ifdef BOLT_CUDA_DEPOSIT
            bool device_trial = false;
#endif
            values = 0;
            // The empty space's table at second order (section 4): from the solved out-flux the flux
            // its first moments move between the in-entries, laid on them as an extra source. The
            // empty space's cell has no entries of its own and a callback sees only a cell's own
            // vectors, so this is the table's (the assembled scene's), not a cell's product.
            if (!scene.table.M.empty() && solution.u.size() >= static_cast<std::size_t>(scene.faces.entry_count())) {
                const std::size_t ne = static_cast<std::size_t>(scene.faces.entry_count());
                static_assert(sizeof(Colour) == sizeof(EntryFlux::value_type));
                EntryFlux flux(plan && !check ? 0 : ne);
                for (std::size_t e = 0; e < flux.size(); ++e) {
                    flux[e] = {solution.u[e].x, solution.u[e].y, solution.u[e].z};
                }
                EntryFlux remaining;
                if (split_source) {
                    remaining.resize(ne);
                    for (size_t e = 0; e < ne; e++)
                        for (int ch = 0; ch < 3; ch++)
                            remaining[e][ch] = solution.u[e][ch] - solution.first_out[e][ch];
                }
                SecondOrderBatch batch;
                batch.parallel = fast;
                if (fast && scene.correction_neighbours.size() == scene.faces.pieces.size())
                    batch.neighbours = &scene.correction_neighbours;
                if (split_source && fast)
                    batch.residual = &remaining;
                auto* profile = fast || timing.active ? &batch : nullptr;
                // Sink and loss enter only the accepted ledger. Keep the exact donor
                // slopes until validation instead of contracting rejected trials.
                EntryFlux c;
#ifdef BOLT_CUDA_DEPOSIT
                if (plan) {
                    device_trial = true;
                    c.resize(ne);
                    if (split_source)
                        batch.deposited.resize(ne);
                    deposit::apply(*plan, solution.u.data(), split_source ? remaining.data() : nullptr, dark.data(),
                                   int(std::min(ne, dark.size())), c.data(), batch.deposited.data(), batch.slopes_ms,
                                   batch.deposit_ms);
                    if (check) {
                        trial_slopes.resize(ne);
                        deposit::download(*plan, trial_slopes.data());
                    }
                } else
#endif
                    c = second_order_correction(scene.faces, scene.table, flux, &dark, fast ? nullptr : &boundary,
                                                accepted_slopes || fast ? &trial_slopes : nullptr, profile);
                if (split_source && !fast) {
                    BoundaryCorrection discard;
                    batch.deposited =
                        second_order_correction(scene.faces, scene.table, remaining, &dark, &discard, nullptr, profile);
                }
                if (check) {
                    timing.charge(timing.sources, mark);
                    boundary = correction_boundary(scene.faces, scene.table, trial_slopes);
                    BoundaryCorrection reference;
                    OutSlopes slopes;
                    const auto full =
                        second_order_correction(scene.faces, scene.table, flux, &dark, &reference, &slopes);
                    const auto equal = [](const auto& a, const auto& b) {
                        return a.size() == b.size() &&
                               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
                    };
                    if (!equal(c, full) || !equal(slopes, trial_slopes) || !equal(boundary.sink, reference.sink) ||
                        !equal(boundary.lost, reference.lost) ||
                        (split_source &&
                         !equal(batch.deposited, second_order_correction(scene.faces, scene.table, remaining, &dark))))
                        throw std::runtime_error("STAGE_CHECK second-order correction mismatch");
                    std::printf("STAGE_CHECK trial=%d entries=%zu split=%d same bits\n", k + 1, ne, int(split_source));
                    timing.charge(timing.check, mark);
                }
                timing.geometry += batch.geometry_ms;
                timing.slopes += batch.slopes_ms;
                timing.boundary += batch.boundary_ms;
                timing.deposit += batch.deposit_ms;
                timing.sources -= batch.geometry_ms + batch.slopes_ms + batch.boundary_ms + batch.deposit_ms;
                if (split_source) {
                    const auto& residual = batch.deposited;
                    for (size_t e = 0; e < ne; e++)
                        d_in[e] = {c[e][0] - residual[e][0], c[e][1] - residual[e][1], c[e][2] - residual[e][2]};
                }
                for (std::size_t e = 0; e < ne; ++e) {
                    const Colour delta{c[e][0], c[e][1], c[e][2]};
                    laid[e] = laid[e] + delta;
                    vacuum = vacuum + delta;
                }
                values += static_cast<long>(scene.table.M.size());
            }
            timing.charge(timing.sources, mark);
            for (std::size_t c = 0; c < cells.size() && c < solution.products.size(); ++c) {
                const auto& products = solution.products[c];
                const auto rays = products.find("omitted_first_rays");
                if (relation && relation->chosen(c) && rays != products.end()) {
                    for (const Colour& delta : rays->second) {
                        for (int ch = 0; ch < 3; ++ch) {
                            if (!std::isfinite(delta[ch])) {
                                throw std::invalid_argument("nonfinite omitted first-ray moment");
                            }
                            first_signed[ch] += delta[ch];
                            first_abs[ch] += std::abs(delta[ch]);
                        }
                    }
                }
                const auto priv = products.find(product::CORRECTION_PRIVATE);
                if (priv != products.end() && c < num.private_first.size() && !num.private_first[c].empty()) {
                    // The product is by the cell's first private set: never past the unknowns.
                    for (std::size_t l = 0; l < priv->second.size() &&
                                            static_cast<std::size_t>(num.private_first[c][0]) + l < source.size();
                         ++l) {
                        source[static_cast<std::size_t>(num.private_first[c][0]) + l] =
                            source[static_cast<std::size_t>(num.private_first[c][0]) + l] + priv->second[l];
                    }
                    values += static_cast<long>(priv->second.size());
                }
                const auto out = products.find(product::CORRECTION_OUT);
                if (out != products.end() && !out->second.empty()) {
                    const auto part = products.find(product::CORRECTION_OUT_PRIVATE);
                    const auto other = products.find(product::CORRECTION_OUT_OTHER);
                    const bool split = relation && relation->chosen(c);
                    const auto n = out->second.size();
                    if (c >= num.out_global.size() || n != num.out_global[c].size() ||
                        (split && (part == products.end() || other == products.end() || part->second.size() != n ||
                                   other->second.size() != n))) {
                        throw std::invalid_argument("correction_out: inconsistent or missing exit components in cell " +
                                                    std::to_string(c));
                    }
                    const bool flight = split_source && c < solution.flight_local.size() && solution.flight_local[c];
                    const auto extra = flight ? products.find("flight_exit_delta") : products.end();
                    for (std::size_t o = 0; o < n; ++o) {
                        const std::size_t g = static_cast<std::size_t>(num.out_global[c][o]);
                        // G already replaced KEPT. H carries the complementary
                        // private exit share on lines, not in the field.
                        Colour delta = out->second[o];
                        if (split) {
                            const Real retained = relation->scale_of(static_cast<int>(g));
                            const Colour priv_exit = part->second[o], unaffected = other->second[o];
                            const Colour kept = delta - unaffected - priv_exit;
                            // G and H do not themselves carry the missing first moments.
                            // Sum absolute omissions separately, before cancellation.
                            for (int ch = 0; ch < 3; ++ch) {
                                const Real missing = std::abs(kept[ch]) + std::abs((1 - retained) * priv_exit[ch]);
                                if (!std::isfinite(missing)) {
                                    throw std::invalid_argument("nonfinite split moment in cell " + std::to_string(c));
                                }
                                omitted_abs[ch] += missing;
                            }
                            delta = unaffected + retained * priv_exit;
                        }
                        if (extra != products.end() && extra->second.size() == n)
                            d_out[g] = relation->scale_of(int(g)) * extra->second[o];
                        source[g] = source[g] + delta;
                    }
                    values += static_cast<long>(out->second.size());
                }
            }
            timing.charge(timing.products, mark);
            if (values == 0) {
                break;  // no cell gives a correction: the field is what it was
            }
            std::vector<char> dark_k = dark;
            const auto mean_of = [](const Colour& c) { return (c.x + c.y + c.z) / 3.0; };
            for (std::size_t g = 0; g < source.size() && g < dark_k.size(); ++g) {
                const Real extra = mean_of(source[g] - S[g]) + (g < laid.size() ? mean_of(laid[g] - laid_in[g]) : 0.0);
                laid_sum += extra;
                laid_abs += std::abs(extra);
                if (source[g].x != S[g].x || source[g].y != S[g].y || source[g].z != S[g].z ||
                    (g < laid.size() &&
                     (laid[g].x != laid_in[g].x || laid[g].y != laid_in[g].y || laid[g].z != laid_in[g].z))) {
                    dark_k[g] = 0;
                }
            }
            // The corrected solve starts from the solution it corrects.
            const auto& start = solution.u;
            SolveOptions with_dark = options;
            with_dark.dark = &dark_k;
            with_dark.initial = &start;
            // What this correction laid, a channel each (the ledger books it as its own line).
            Colour laid_colour{};
            for (std::size_t g = 0; g < source.size(); ++g) {
                laid_colour = laid_colour + (source[g] - S[g]);
                if (g < laid.size()) {
                    laid_colour = laid_colour + (laid[g] - laid_in[g]);
                }
            }
            with_dark.correction = laid_colour;
            // The callbacks read the right-hand side of the sources without the correction.
            if (split_source) {
                with_dark.first_out_delta = &d_out;
                with_dark.first_in_delta = &d_in;
            } else {
                // A truncated first-flight series cannot become valid by dropping its correction.
                with_dark.emit = nullptr;
            }
            with_dark.uncorrected_S = &S;
            with_dark.uncorrected_laid_in = &laid_in;
            timing.charge(timing.ledger, mark);
            FieldSolution candidate = solve(cells, ops, scene, source, laid, with_dark, relation);
            if (probe && k == 0)
                *probe = {candidate.u, candidate.xu, candidate.in_field, source, laid};
            timing.charge(timing.solve, mark);
            ++timing.calls;
            // Charge the work before deciding whether to retain the result.
            append_solve_work(*cost, candidate, num.unknown_count);
            rounds += candidate.rounds;
            // Slopes were limited against the old donor flux. The corrected
            // fixed point may no longer have that flux. Refuse the whole step
            // (including its products and ledger), not individual coefficients.
            for (const auto* field : {&candidate.u, &candidate.xu, &candidate.in_field}) {
                int invalid = 0;
                if (plan) {
#pragma omp simd reduction(min : rejected_min) reduction(| : invalid)
                    for (std::size_t i = 0; i < field->size(); ++i) {
                        const auto& v = (*field)[i];
                        for (int ch = 0; ch < 3; ++ch) {
                            invalid |= !std::isfinite(v[ch]);
                            if (v[ch] < rejected_min)
                                rejected_min = v[ch];
                        }
                    }
                } else {
#pragma omp parallel for if (fast) reduction(min : rejected_min) reduction(| : invalid) schedule(static)
                    for (std::size_t i = 0; i < field->size(); ++i) {
                        const auto& v = (*field)[i];
                        for (int ch = 0; ch < 3; ++ch) {
                            invalid |= !std::isfinite(v[ch]);
                            if (v[ch] < 0 && v[ch] < rejected_min)
                                rejected_min = v[ch];
                        }
                    }
                }
                if (invalid)
                    throw std::runtime_error("nonfinite corrected field");
            }
            timing.charge(timing.validate, mark);
            if (rejected_min < 0) {
                break;
            }
#ifdef BOLT_CUDA_DEPOSIT
            if (device_trial && !check) {
                trial_slopes.resize(scene.faces.entry_count());
                deposit::download(*plan, trial_slopes.data());
            }
#endif
            if (fast && !check && !trial_slopes.empty()) {
                boundary = correction_boundary(scene.faces, scene.table, trial_slopes);
                timing.charge(timing.boundary, mark);
            }
            const auto rgb = [](const std::array<CompensatedSum, 3>& v) {
                return Colour{v[0].value(), v[1].value(), v[2].value()};
            };
            candidate.ledger.vacuum_deposit = vacuum;
            candidate.ledger.sink_moment = rgb(boundary.sink);
            candidate.ledger.lost_moment = rgb(boundary.lost);
            // These are the derivatives that supplied this candidate, not derivatives
            // reconstructed from it. A rejected trial must leave the prior pair intact.
            if (accepted_slopes)
                *accepted_slopes = std::move(trial_slopes);
            solution = std::move(candidate);
            ++accepted;
        }
        cost->name = "correction";
        cost->when = When::AFTER_LOOP;
        cost->entries = scene.numbering.entry_count;
        cost->rounds = rounds;
        cost->seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        cost->stored = {{"correction sources (private unknowns and out-entries)", values}};
        char note[200];
        std::snprintf(note, sizeof note,
                      "%d/%d corrections accepted, %ld rounds including trials; rejected min %.5g; "
                      "omitted exit moments L1 RGB %.4g %.4g %.4g",
                      accepted, order, static_cast<long>(rounds), static_cast<double>(rejected_min),
                      static_cast<double>(omitted_abs[0].value()), static_cast<double>(omitted_abs[1].value()),
                      static_cast<double>(omitted_abs[2].value()));
        cost->note = note;
        std::snprintf(note, sizeof note,
                      "; omitted first-ray moments (attempts) RGB %.5g %.5g %.5g, IN L1 %.5g %.5g %.5g",
                      static_cast<double>(first_signed[0].value()), static_cast<double>(first_signed[1].value()),
                      static_cast<double>(first_signed[2].value()), static_cast<double>(first_abs[0].value()),
                      static_cast<double>(first_abs[1].value()), static_cast<double>(first_abs[2].value()));
        cost->note += note;
        {
            char sums[320];
            std::snprintf(sums, sizeof sums,
                          "; attempted corrections, including rejected: target sum %.3e (absolute %.3e)",
                          static_cast<double>(laid_sum), static_cast<double>(laid_abs));
            cost->note += sums;
        }
        return solution;
    }

}  // namespace bolt
