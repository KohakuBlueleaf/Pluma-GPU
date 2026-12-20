// BOLT_HAND_CHECK: the post made by the card's arrays against the host's own post, from the same field, product by
// product. Single precision throughout: the sums are made block by block (blocks of 4096 values, then the blocks).
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "bolt/backend/solve/differences.hpp"
#include "hand_post.hpp"

namespace bolt::hand {

    namespace {

        struct Diff {
            std::size_t n = 0, differ = 0;
            float largest = 0, l2_num = 0, l2_den = 0;
            bool size_differs = false;
        };

        // The sum of squares or of magnitudes of a vector, blockwise.
        template <class F> float block_sum(std::size_t count, F value) {
            float total = 0;
            for (std::size_t first = 0; first < count; first += 4096) {
                float part = 0;
                for (std::size_t i = first; i < std::min(count, first + 4096); ++i) {
                    part += value(i);
                }
                total += part;
            }
            return total;
        }

        // |a - b| / max(|b|, 1e-3 mean |b|) over the values (the scale the solve's own comparisons use), and the
        // relative L2.
        Diff diff_colours(const std::vector<Colour>& a, const std::vector<Colour>& b) {
            Diff d;
            if (a.size() != b.size()) {
                d.size_differs = true;
                return d;
            }
            d.n = a.size();
            const float mean =
                block_sum(b.size(),
                          [&](std::size_t i) { return std::fabs(b[i].x) + std::fabs(b[i].y) + std::fabs(b[i].z); }) /
                float(std::max<std::size_t>(1, 3 * b.size()));
            const float floor = std::max(1e-3f * mean, 1e-30f);
            d.l2_num = block_sum(a.size(), [&](std::size_t i) {
                const Colour e = a[i] - b[i];
                return e.x * e.x + e.y * e.y + e.z * e.z;
            });
            d.l2_den =
                block_sum(b.size(), [&](std::size_t i) { return b[i].x * b[i].x + b[i].y * b[i].y + b[i].z * b[i].z; });
            for (std::size_t i = 0; i < a.size(); ++i) {
                for (int ch = 0; ch < 3; ++ch) {
                    const float x = a[i][ch], y = b[i][ch];
                    if (x != y) {
                        ++d.differ;
                        d.largest = std::max(d.largest, std::fabs(x - y) / std::max(std::fabs(y), floor));
                    }
                }
            }
            return d;
        }

        void line(const char* what, const char* name, const Diff& d) {
            if (d.size_differs) {
                std::printf("HAND_CHECK %s %-22s SIZE DIFFERS\n", what, name);
                return;
            }
            std::printf("HAND_CHECK %s %-22s n=%zu values_differ=%zu largest_rel=%.3g rel_L2=%.3g\n", what, name, d.n,
                        d.differ, d.largest, d.l2_den > 0 ? std::sqrt(d.l2_num / d.l2_den) : 0.0f);
        }

        bool same_bytes(const std::vector<char>& a, const std::vector<char>& b) {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
        }

        // A scalar of the ledger: the difference as a share of the larger of the two and of the sum put in (S).
        void scalar(const char* what, const char* name, const Colour& a, const Colour& b, const Colour& S) {
            float worst = 0, worst_s = 0;
            for (int ch = 0; ch < 3; ++ch) {
                const float e = std::fabs(a[ch] - b[ch]);
                worst = std::max(worst, e / std::max(std::fabs(b[ch]), 1e-30f));
                worst_s = std::max(worst_s, e / std::max(std::fabs(S[ch]), 1e-30f));
            }
            std::printf("HAND_CHECK %s ledger.%-17s hand=(%.7g %.7g %.7g) host=(%.7g %.7g %.7g) rel=%.3g of_S=%.3g\n",
                        what, name, a.x, a.y, a.z, b.x, b.y, b.z, worst, worst_s);
        }

    }  // namespace

    bool compare(const FieldSolution& h, const FieldSolution& r, const char* what) {
        bool decisions = true;
        line(what, "u", diff_colours(h.u, r.u));
        line(what, "xu", diff_colours(h.xu, r.xu));
        line(what, "in_field", diff_colours(h.in_field, r.in_field));
        line(what, "relation_landed", diff_colours(h.relation_landed, r.relation_landed));
        line(what, "relation_incident", diff_colours(h.relation_incident, r.relation_incident));
        line(what, "incident", diff_colours(h.incident, r.incident));
        line(what, "after_first", diff_colours(h.after_first, r.after_first));
        line(what, "first_z", diff_colours(h.first_z, r.first_z));
        line(what, "first_in", diff_colours(h.first_in, r.first_in));
        line(what, "first_out", diff_colours(h.first_out, r.first_out));
        line(what, "first_rel", diff_colours(h.first_rel, r.first_rel));
        line(what, "first_relation_input", diff_colours(h.first_relation_input, r.first_relation_input));
        const bool dark = same_bytes(h.dark, r.dark) && h.dark_edges == r.dark_edges &&
                          h.dark_entries == r.dark_entries && h.dark_private == r.dark_private;
        const bool local = same_bytes(h.flight_local, r.flight_local);
        std::printf("HAND_CHECK %s dark %s (entries %ld / %ld, private %ld / %ld, edges %ld / %ld)  flight_local %s\n",
                    what, dark ? "EQUAL" : "DIFFERS", h.dark_entries, r.dark_entries, h.dark_private, r.dark_private,
                    long(h.dark_edges), long(r.dark_edges), local ? "EQUAL" : "DIFFERS");
        decisions = decisions && dark && local;
        const Colour& S = r.ledger.S;
#define LEDGER(m) scalar(what, #m, h.ledger.m, r.ledger.m, S)
        LEDGER(S);
        LEDGER(laid_in);
        LEDGER(correction);
        LEDGER(absorbed);
        LEDGER(cut);
        LEDGER(lost_in_cell);
        LEDGER(unresolved);
        LEDGER(taken);
        LEDGER(sink);
        LEDGER(lost_in_transport);
        LEDGER(to_lines);
        LEDGER(lost_by_lines);
        LEDGER(residual);
        LEDGER(builder_gap);
        LEDGER(relation_in);
#undef LEDGER
        const auto real_line = [&](const char* name, Real a, Real b) {
            std::printf("HAND_CHECK %s %-22s hand=%.7g host=%.7g rel=%.3g\n", what, name, a, b,
                        std::fabs(a - b) / std::max(std::fabs(b), 1e-30f));
        };
        real_line("block_ff", h.block_ff, r.block_ff);
        real_line("block_fr", h.block_fr, r.block_fr);
        real_line("block_rf", h.block_rf, r.block_rf);
        real_line("block_rr", h.block_rr, r.block_rr);
        const bool counts =
            h.relation_landed_count == r.relation_landed_count && h.callback_rhs_calls == r.callback_rhs_calls;
        std::printf("HAND_CHECK %s counts %s (landed values %ld / %ld, callback rhs %ld / %ld)\n", what,
                    counts ? "EQUAL" : "DIFFERS", long(h.relation_landed_count), long(r.relation_landed_count),
                    long(h.callback_rhs_calls), long(r.callback_rhs_calls));
        decisions = decisions && counts;
        // The cells' products by name.
        std::size_t products = 0, missing = 0, differing = 0;
        float largest = 0;
        if (h.products.size() != r.products.size()) {
            std::printf("HAND_CHECK %s products: the cells differ in number\n", what);
            decisions = false;
        } else {
            for (std::size_t c = 0; c < h.products.size(); ++c) {
                for (const auto& [name, v] : r.products[c]) {
                    ++products;
                    const auto it = h.products[c].find(name);
                    if (it == h.products[c].end() || it->second.size() != v.size()) {
                        ++missing;
                        continue;
                    }
                    const Diff d = diff_colours(it->second, v);
                    differing += d.differ != 0 ? 1 : 0;
                    largest = std::max(largest, d.largest);
                }
                if (h.products[c].size() != r.products[c].size()) {
                    ++missing;
                }
            }
            std::printf("HAND_CHECK %s products: %zu vectors, missing or of another size %zu, not bit-equal %zu, "
                        "largest_rel=%.3g\n",
                        what, products, missing, differing, largest);
            decisions = decisions && missing == 0;
        }
        std::printf("HAND_CHECK %s decisions %s\n", what, decisions ? "EQUAL" : "DIFFER");
        return decisions;
    }

    void compare_differences(const AssembledScene& scene, const Operators& ops, const EntryRelation* relation,
                             const FieldSolution& hand, const FieldSolution& host) {
        FieldSolution a = hand, b = host, a1 = hand;
        DifferenceReport ra, rb, r1;
        make_differences(scene, ops, a, &ra, relation);
        make_differences(scene, ops, b, &rb, relation);
        // The same solution on one thread: the loops of the stage run in parallel and must give what one thread gives.
        const int threads = omp_get_max_threads();
        omp_set_num_threads(1);
        make_differences(scene, ops, a1, &r1, relation);
        omp_set_num_threads(threads);
        line("differences", "d_pos (threads / one)", diff_colours(a.d_pos, a1.d_pos));
        line("differences", "d_dir (threads / one)", diff_colours(a.d_dir, a1.d_dir));
        std::printf("HAND_CHECK differences counts threads / one thread %s\n",
                    (ra.laid_unplaced == r1.laid_unplaced && ra.overfilled == r1.overfilled &&
                     ra.beyond_noise == r1.beyond_noise && ra.unreadable == r1.unreadable &&
                     ra.first_differences == r1.first_differences && ra.kept_values == r1.kept_values &&
                     ra.transport_values == r1.transport_values && ra.worst_overfill == r1.worst_overfill)
                        ? "EQUAL"
                        : "DIFFER");
        line("differences", "d_pos", diff_colours(a.d_pos, b.d_pos));
        line("differences", "d_dir", diff_colours(a.d_dir, b.d_dir));
        std::printf(
            "HAND_CHECK differences counts %s (laid_unplaced %ld / %ld, overfilled %ld / %ld, beyond_noise %ld / %ld, "
            "unreadable %ld / %ld, first_differences %ld / %ld, kept_values %ld / %ld, transport_values %ld / %ld)\n",
            (ra.laid_unplaced == rb.laid_unplaced && ra.overfilled == rb.overfilled &&
             ra.beyond_noise == rb.beyond_noise && ra.unreadable == rb.unreadable &&
             ra.first_differences == rb.first_differences && ra.kept_values == rb.kept_values &&
             ra.transport_values == rb.transport_values)
                ? "EQUAL"
                : "DIFFER",
            ra.laid_unplaced, rb.laid_unplaced, ra.overfilled, rb.overfilled, ra.beyond_noise, rb.beyond_noise,
            ra.unreadable, rb.unreadable, ra.first_differences, rb.first_differences, ra.kept_values, rb.kept_values,
            ra.transport_values, rb.transport_values);
    }

}  // namespace bolt::hand
